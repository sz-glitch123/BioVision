"""Train the hand-drawn animal model. Uses limited HTTP range reads of Quick Draw.
Official source: https://github.com/googlecreativelab/quickdraw-dataset
Data attribution: Google Quick, Draw! Dataset (CC BY 4.0).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import time
import urllib.request
import urllib.parse
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from animal_sketch import CLASSES, SketchNet, MODEL_PATH, prepare_image

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "animal_sketch_data"
BASE = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
NTRAIN, NVAL, NTEST = 7000, 500, 1000
COUNT = NTRAIN + NVAL + NTEST


def get_data(name):
    path = CACHE / (name + "_subset.npy")
    if path.exists():
        a = np.load(path, allow_pickle=False)
        if a.shape == (COUNT, 28, 28) and a.dtype == np.uint8:
            print("cached", name, flush=True)
            return a
    # The official NPY has a header; fetch enough extra bytes to cover it.
    url = BASE + urllib.parse.quote(name) + ".npy"
    wanted = 1024 + COUNT * 784
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes=0-{wanted - 1}"})
            with urllib.request.urlopen(req, timeout=45) as response:
                data = response.read(wanted)
            f = io.BytesIO(data)
            version = np.lib.format.read_magic(f)
            shape, order, dtype = (
                np.lib.format.read_array_header_1_0(f)
                if version == (1, 0)
                else np.lib.format.read_array_header_2_0(f)
            )
            if dtype != np.uint8 or order or shape[1] != 784 or shape[0] < COUNT:
                raise ValueError(f"Unexpected dataset header: {shape, order, dtype}")
            a = np.frombuffer(f.read(COUNT * 784), dtype=np.uint8).reshape(COUNT, 28, 28)
            # Apply identical centering to training and interactive canvas.
            out = np.empty_like(a)
            for i, row in enumerate(a):
                try:
                    out[i] = np.array(prepare_image(Image.fromarray(row)))
                except ValueError:
                    out[i] = row
            np.save(path, out, allow_pickle=False)
            print("downloaded", name, len(out), flush=True)
            return out
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def make_split():
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        sets = list(pool.map(get_data, CLASSES))
    seeds = np.random.default_rng(20261228)
    sections = [[], [], []]
    labels = [[], [], []]
    for cl, a in enumerate(sets):
        idx = seeds.permutation(len(a))
        boundaries = [0, NTRAIN, NTRAIN + NVAL, COUNT]
        for j in range(3):
            subset = a[idx[boundaries[j] : boundaries[j + 1]]]
            sections[j].append(subset)
            labels[j].append(np.full(len(subset), cl, dtype=np.int64))
    return [
        (torch.from_numpy(np.concatenate(x)).unsqueeze(1), torch.from_numpy(np.concatenate(y)))
        for x, y in zip(sections, labels)
    ]


def augment(x):
    b = x.shape[0]
    dev = x.device
    # Tiny shifts, anisotropic scales, rotations and horizontal mirroring.
    r = (torch.rand(b, device=dev) - 0.5) * 0.32
    sx = 0.88 + 0.24 * torch.rand(b, device=dev)
    sy = 0.88 + 0.24 * torch.rand(b, device=dev)
    sx = sx * torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    tx = (torch.rand(b, device=dev) - 0.5) * 0.18
    ty = (torch.rand(b, device=dev) - 0.5) * 0.18
    matrix = torch.stack(
        [sx * r.cos(), -sy * r.sin(), tx, sx * r.sin(), sy * r.cos(), ty], dim=1
    ).reshape(b, 2, 3)
    x = F.grid_sample(x, F.affine_grid(matrix, x.shape, align_corners=False), align_corners=False)
    if torch.rand(()) < 0.25:
        x = F.max_pool2d(x, 3, stride=1, padding=1)
    return x


def metric(model, x, y, batch=512):
    model.eval()
    ok = 0
    by_class = torch.zeros(len(CLASSES), dtype=torch.long, device=x.device)
    total = torch.bincount(y, minlength=len(CLASSES))
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            true = y[i : i + batch]
            pred = model(x[i : i + batch].float().div_(255)).argmax(1)
            valid = pred == true
            ok += int(valid.sum())
            by_class += torch.bincount(true[valid], minlength=len(CLASSES))
    return ok / len(x), (by_class / total).cpu().tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    output = args.output
    torch.manual_seed(20261228)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    else:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    print("device", device, flush=True)
    (tr, va, te) = make_split()
    (x, y), (vx, vy), (tx, ty) = [(a.to(device), b.to(device)) for a, b in (tr, va, te)]
    print("train", len(x), "validation", len(vx), "test", len(tx), flush=True)
    model = SketchNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=0.00025)
    best = -1.0
    for epoch in range(args.epochs):
        stamp = time.monotonic()
        model.train()
        for idx in torch.randperm(len(x), device=device).split(256):
            inp = augment(x[idx].float() / 255.0)
            loss = F.cross_entropy(model(inp), y[idx], label_smoothing=0.025)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scheduler.step()
        val, _ = metric(model, vx, vy)
        if val > best:
            best = val
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "classes": list(CLASSES),
                    "validation_accuracy": best,
                    "dataset": "Google Quick, Draw! CC BY 4.0",
                },
                output,
            )
        print(
            f"epoch {epoch + 1}: val={val:.4f}, best={best:.4f}, seconds={time.monotonic() - stamp:.1f}",
            flush=True,
        )
    ckpt = torch.load(output, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    test, per_class = metric(model, tx, ty)
    ckpt["test_accuracy"] = test
    ckpt["test_per_class"] = per_class
    torch.save(ckpt, output)
    print("held-out test", test, dict(zip(CLASSES, per_class)), flush=True)


if __name__ == "__main__":
    main()
