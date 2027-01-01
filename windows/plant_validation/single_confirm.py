"""Audit an existing private iNat21 sample and replay the desktop predictor offline."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time


CHECKPOINT = "94eda60d0f0fdb5b8d497bd897c1927a3d5fb80a783c77726414926d330656be"
# Pinned upstream bytes and the equivalent local serialization used in the evaluation.
CONFIGS = {
    "e07af5d9f95e742a6674b803d21526ebfbd428f99312d691617aa657c0781f09",
    "514cee9bdb425756a5f6504d517bb94ce494db5cd6580d8de03d29827335a1cd",
}
SHARDS = [
    "b20dca9e5d5150b78f5562f5d455e742f9c15a231799d268a0d2457252761da8",
    "553255646e9ecd305363a6f9c69df6ecbe553dc0c83960a7b9b3ee38c4da3a55",
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(windows, sample):
    config = windows / "species_eva02" / "config.json"
    require(digest(config) in CONFIGS, "Unexpected EVA-02 config")
    require(digest(config.with_name("model.safetensors")) == CHECKPOINT, "Wrong weights")
    cfg = load(config)
    names = cfg["label_names"]
    plants = {
        i for i, name in enumerate(names)
        if cfg["label_descriptions"][name].rsplit(", ", 1)[-1] == "Plant"
    }
    require(len(names) == 10000 and len(plants) == 4271, "Unexpected class mapping")
    seen = {k: set() for k in ("class_id", "scientific", "source_id", "sha256")}
    for i, folder in enumerate((sample, sample / "confirm")):
        doc = load(folder / "manifest.json")
        require(doc["source_sha256"] == SHARDS[i], "Wrong source shard")
        require(doc["seed"] == 20270101 + i, "Wrong seed")
        rows = doc["images"]
        expected = {"dev": 64, "test": 256} if i == 0 else {"test": 512}
        require(Counter(r["split"] for r in rows) == expected, "Unexpected split")
        for row in rows:
            idx = row["class_id"]
            require(idx in plants and names[idx] == row["scientific"], "Label mismatch")
            for key, values in seen.items():
                require(row[key] not in values, "Repeated " + key)
                values.add(row[key])
            photo = (folder / row["file"]).resolve()
            require(photo.is_relative_to((folder / "images").resolve()), "Invalid path")
            require(digest(photo) == row["sha256"], "Image checksum mismatch")
    print("Verified 832 distinct species and image hashes, including 512 confirmation cases.")
    return rows


def summarize(rows):
    return dict(n=len(rows), top1=sum(r[1] for r in rows), top5=sum(r[2] for r in rows),
                accepted=sum(r[3] for r in rows), strict=sum(r[1] and r[3] for r in rows))


def replay(root, rows):
    import torch
    from PIL import Image
    from animal_species import classify_plant
    from plant_views import predict_plants

    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.50)
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    results = []
    for row in rows:
        with Image.open(root / row["file"]) as image:
            probabilities = predict_plants([image.convert("RGB")])[0]
        _, confidence = classify_plant(probabilities)
        indices = probabilities.topk(5).indices.tolist()
        target = row["class_id"]
        results.append((row["group"], indices[0] == target, target in indices,
                        confidence >= 0.35))
    out = summarize(results)
    out["by_class"] = {g: summarize([r for r in results if r[0] == g])
                       for g in sorted({r[0] for r in results})}
    out["seconds"] = time.monotonic() - started
    if torch.cuda.is_available():
        out["gpu_peak"] = torch.cuda.max_memory_allocated()
        out["gpu_reserved"] = torch.cuda.max_memory_reserved()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    windows = args.windows.resolve()
    sample = args.sample.resolve()
    sys.path.insert(0, str(windows))
    from BioVision import offline_only

    sys.addaudithook(offline_only)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    rows = audit(windows, sample)
    if not args.audit_only:
        print(json.dumps(replay(sample / "confirm", rows), indent=2))


if __name__ == "__main__":
    main()
