"""Fit a supplemental BioVision classifier using a frozen BioCLIP 2 encoder."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random

from PIL import Image
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

import animal_broad

ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
HEADS = (("linear", 31, 0.15), ("linear", 73, 0.30), ("mlp", 11, 0.15), ("mlp", 47, 0.30))
SUBSETS = ((0,), (1,), (2,), (3,), (0, 1), (2, 3), (0, 1, 2), (0, 1, 2, 3))
THRESHOLDS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def read_splits(root):
    """Keep the rejection class last, as expected by predict_extra_batch."""

    def folders(split):
        return {p.name for p in (root / split).iterdir() if p.is_dir()}

    classes = folders("train")
    names = sorted(classes - {"_other"})
    if not names or "_other" not in classes:
        raise ValueError("Need at least one species and an _other folder")
    seen = set()
    splits = {}
    for split in SPLITS:
        if folders(split) != classes:
            raise ValueError(f"Class folders differ in {split}")
        files, labels = [], []
        for label, name in enumerate([*names, "_other"]):
            folder = root / split / name
            photos = sorted(
                p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in FORMATS
            )
            if not photos:
                raise ValueError(f"No images in {folder}")
            for path in photos:
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").digest()
                if digest in seen:
                    raise ValueError(f"Duplicate image bytes at {path}")
                seen.add(digest)
            files.extend(photos)
            labels.extend([label] * len(photos))
        splits[split] = files, torch.tensor(labels)
    return names, splits


def extract(files, batch_size):
    chunks = []
    for start in range(0, len(files), batch_size):
        photos = []
        for path in files[start : start + batch_size]:
            with Image.open(path) as im:
                photos.append(im.copy())
        chunks.append(animal_broad.encode(photos, batch_size))
    return torch.cat(chunks)


class Head(nn.Module):
    """Match the layer names, widths and scale used by animal_broad._extra."""

    def __init__(self, kind, x, y, classes):
        super().__init__()
        if kind == "linear":
            self.fc = nn.Linear(768, classes + 1)
            with torch.no_grad():
                for i in range(classes + 1):
                    self.fc.weight[i].copy_(F.normalize(x[y == i].mean(0), dim=0))
                self.fc.bias.zero_()
        else:
            self.net = nn.Sequential(
                nn.Linear(768, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(512, classes + 1),
            )

    def forward(self, x):
        return 10 * self.fc(x) if hasattr(self, "fc") else self.net(x)


def evaluate(probs, y, threshold=0.0):
    negative = probs.shape[1] - 1
    confidence, pred = probs.max(dim=1)
    pred[confidence < threshold] = negative
    new = y != negative
    correct = pred == y
    n, old = int(new.sum()), int((~new).sum())
    hits, rejects = int(correct[new].sum()), int(correct[~new].sum())
    return dict(
        new_n=n,
        new_correct=hits,
        new_acc=hits / n,
        old_n=old,
        old_reject_correct=rejects,
        old_reject_acc=rejects / old,
        overall=(hits + rejects) / (n + old),
    )


def fit(train, validation, classes, epochs, kind, seed, negative_scale):
    torch.manual_seed(seed)
    x, y = train
    vx, vy = validation
    model = Head(kind, x, y, classes)
    weights = torch.bincount(y).float().reciprocal()
    weights[-1] *= classes * negative_scale
    weights /= weights.mean()
    lr = 0.0018 if kind == "linear" else 0.001
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    best = (-1.0, -1.0)
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(y)).split(192):
            optimizer.zero_grad()
            batch, labels = x[ids], y[ids]
            if epoch % 3 == 0:
                mix = 0.85 + 0.15 * random.Random(seed + epoch + int(ids[0])).random()
                perm = torch.randperm(len(ids))
                logits = model(F.normalize(mix * batch + (1 - mix) * batch[perm], dim=-1))
                loss = mix * F.cross_entropy(logits, labels, weight=weights)
                loss += (1 - mix) * F.cross_entropy(logits, labels[perm], weight=weights)
            else:
                loss = F.cross_entropy(model(batch), labels, weight=weights, label_smoothing=0.015)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            metrics = evaluate(model(vx).softmax(1), vy)
        score = 0.65 * metrics["new_acc"] + 0.35 * metrics["old_reject_acc"]
        rank = (score, metrics["new_acc"])
        if rank > best:
            best = rank
            saved = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
    model.load_state_dict(saved)
    return model, dict(type=kind, seed=seed, negative_scale=negative_scale, best_epoch=best_epoch)


@torch.no_grad()
def select(models, validation):
    x, y = validation
    predictions = [model(x).softmax(1) for model in models]
    options = []
    for indices in SUBSETS:
        probs = torch.stack([predictions[j] for j in indices]).mean(0)
        for threshold in THRESHOLDS:
            metrics = evaluate(probs, y, threshold)
            hit, reject = metrics["new_acc"], metrics["old_reject_acc"]
            rank = (reject >= 0.95, 0.7 * hit + 0.3 * reject, hit, reject, -threshold, indices)
            options.append((rank, indices, threshold, metrics))
    _, indices, threshold, metrics = max(options, key=lambda item: item[0])
    return indices, threshold, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Root with train, validation and test subfolders")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4, help="Encoder batch size")
    parser.add_argument("--output", type=Path, default=ROOT / "species_broad")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epoch count and encoder batch size must be positive")
    weights = args.output / "extra_ensemble.safetensors"
    metadata = args.output / "extra_ensemble.json"
    if weights.exists() or metadata.exists():
        parser.error("Output already exists. Use --output with a new directory.")

    names, splits = read_splits(args.data)
    torch.set_num_threads(4)
    data = {}
    for split, (files, labels) in splits.items():
        print(f"Encoding {len(files)} images for {split}", flush=True)
        data[split] = extract(files, args.batch_size), labels
    animal_broad.release()

    models, configs = [], []
    for config in HEADS:
        model, info = fit(data["train"], data["validation"], len(names), args.epochs, *config)
        models.append(model)
        configs.append(info)
        print(info, flush=True)
    indices, threshold, val = select(models, data["validation"])
    x, y = data["test"]
    with torch.no_grad():
        test = evaluate(
            torch.stack([models[j](x).softmax(1) for j in indices]).mean(0), y, threshold
        )
    meta = dict(
        names=names,
        common=names,
        heads=configs,
        selected_heads=indices,
        threshold=threshold,
        val=val,
        test=test,
        train_count=len(data["train"][1]),
    )
    state = {
        f"head{j}.{key}": tensor.contiguous()
        for j in indices
        for key, tensor in models[j].state_dict().items()
    }
    args.output.mkdir(exist_ok=True, parents=True)
    save_file(state, str(weights))
    metadata.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Selected heads", indices, "threshold", threshold)
    print("Held-out results", test)


if __name__ == "__main__":
    main()
