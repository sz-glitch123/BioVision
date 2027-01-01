"""Compute top-1 counts from locally prepared resources, independent of UI confidence."""

import argparse
import json
from pathlib import Path

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent


def report(task, hits, total):
    print(
        json.dumps({"task": task, "correct": int(hits), "total": total, "top1": int(hits) / total}),
        flush=True,
    )


def sketches():
    from animal_sketch import load_sketch_model
    from train_animals_sketch import CACHE, CLASSES, make_split, metric

    if not all((CACHE / (name + "_subset.npy")).is_file() for name in CLASSES):
        raise FileNotFoundError("Run train_animals_sketch.py first.")
    x, y = make_split()[2]
    accuracy, _ = metric(load_sketch_model(), x, y)
    report("quickdraw", round(accuracy * len(y)), len(y))


def species(folder):
    from animal_species import predict_batch_variants

    pairs = [
        tuple(map(int, line.split())) for line in (ROOT / "inat-split.txt").read_text().splitlines()
    ]
    if len(pairs) != 160 or len({cl for _, cl in pairs}) != 160:
        raise ValueError("Reference split must cover 160 distinct model indices")
    hits = mirrored = 0
    for i in range(0, len(pairs), 4):
        batch = pairs[i : i + 4]
        images = []
        for row, index in batch:
            with Image.open(folder / f"{row}_{index}.jpg") as image:
                images.append(image.convert("RGB"))
        original, combined = predict_batch_variants(images)
        expected = torch.tensor([index for _, index in batch])
        hits += int((original.argmax(1) == expected).sum())
        mirrored += int((combined.argmax(1) == expected).sum())
    report("eva-original", hits, len(pairs))
    report("eva-original-and-mirror", mirrored, len(pairs))


def animal_app(folder):
    """Exercise the installed animal decision rule with the optional heads."""
    from PIL import ImageOps
    from animal_species import categories, predict_species, ANIMAL_GROUPS

    pairs = [
        tuple(map(int, line.split())) for line in (ROOT / "inat-split.txt").read_text().splitlines()
    ]
    if len(pairs) != 160 or len({index for _, index in pairs}) != 160:
        raise ValueError("Expected 160 reference classes")
    hits = accepted = strict = 0
    for row, index in pairs:
        entry = categories()[index]
        if entry["group"] not in ANIMAL_GROUPS:
            raise ValueError("Non-animal target in reference split")
        with Image.open(folder / f"{row}_{index}.jpg") as source:
            label, confidence = predict_species(ImageOps.exif_transpose(source).convert("RGB"))
        name = entry["scientific"]
        correct = label == name or label.endswith(f"（{name}）")
        clear = confidence >= 0.35 and not label.startswith(("暂未", "尚未"))
        hits += int(correct)
        accepted += int(clear)
        strict += int(clear and correct)
    print(json.dumps(dict(task="animal-app", correct=hits, total=len(pairs),
                          top1=hits / len(pairs), accepted=accepted, strict=strict)))


def counts():
    import animal_broad
    import animal_sketch
    import animal_species

    result = {
        "animal_base": animal_species.original_animal_count(),
        "head_labels": len(animal_broad.extra_names()),
        "animal_fine": animal_species.animal_count(),
        "plant_fine": animal_species.plant_count(),
        "sketch": len(animal_sketch.LABELS),
    }
    for kind in ("animal", "plant"):
        labels = animal_broad.labels(kind)
        matrix = animal_broad._index(kind)
        if len({row[0] for row in labels}) != len(labels) or matrix.shape != (len(labels), 768):
            raise ValueError(f"{kind} index is not aligned with the species list")
        result[kind + "_broad"] = len(labels)
    print(json.dumps(result))


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=["sketches", "species", "animal-app", "counts"])
    parser.add_argument(
        "--validation", type=Path, default=ROOT / "species_eva02" / "validation_sample"
    )
    args = parser.parse_args()
    for task in args.tasks:
        {
            "sketches": sketches,
            "species": lambda: species(args.validation),
            "counts": counts,
            "animal-app": lambda: animal_app(args.validation),
        }[task]()
