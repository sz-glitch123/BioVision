"""Build the offline plant-only BioCLIP 2 candidate index from pinned official text vectors.
Run on the CPU. No photos, local credentials or network access are needed for inference.
"""
import argparse
import csv
import hashlib
import json
import time
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent
REVISION = "41f7bd67aec3de20f89b99390212dfdbce9501a6"
UPSTREAM = f"https://huggingface.co/datasets/imageomics/TreeOfLife-200M/resolve/{REVISION}/embeddings/"
INPUTS = {
    "txt_emb_species.json": (91586174, "4648928b006f85d83d28e5a27074ca9363465d82e778d708b369c5eaf54b8ef5"),
    "txt_emb_species.npy": (2664821888, "c72442de7b0cb7fcb55ab7ca08099d0f42fbd6769efe16ca64c1daa7a8b87db2"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(cache, filename):
    size, checksum = INPUTS[filename]
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / filename
    if path.exists():
        if path.stat().st_size != size or digest(path) != checksum:
            raise ValueError(f"Unexpected cached file {path.name}, move it aside to retry")
        return path
    part = cache / (filename + ".part")
    for attempt in range(6):
        start = part.stat().st_size if part.exists() else 0
        print("Fetch", filename, start, "/", size, flush=True)
        if start >= size:
            break
        try:
            headers = {"Range": f"bytes={start}-"} if start else {}
            with requests.get(UPSTREAM + filename, headers=headers, stream=True, timeout=(25, 90)) as resp:
                resp.raise_for_status()
                resume = resp.status_code == 206
                if resume and not resp.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                    raise ValueError("Unexpected data range")
                with part.open("ab" if resume else "wb") as target:
                    t = last = time.monotonic()
                    was = target.tell()
                    for block in resp.iter_content(1024 * 1024):
                        target.write(block)
                        if time.monotonic() - last >= 15:
                            last = time.monotonic()
                            print(filename, target.tell(), f"{(target.tell()-was)/(last-t)/1e6:.2f} MB/s", flush=True)
            if part.stat().st_size == size:
                break
        except requests.RequestException as err:
            print("Retry", attempt + 1, type(err).__name__, flush=True)
            time.sleep(3 + attempt * 3)
    if part.stat().st_size != size or digest(part) != checksum:
        raise ValueError(f"Size or SHA-256 mismatch for {filename}")
    part.replace(path)
    print("Verified", filename, checksum, flush=True)
    return path


def plant_rows(taxonomy):
    """Select each valid Plant binomial at its first position in the source."""
    seen = set()
    excluded = {"sp", "spp", "cf", "aff", "unknown", "unidentified", "null", "none"}
    for i, (tax, common) in enumerate(taxonomy):
        if len(tax) != 7 or tax[0] != "Plantae":
            continue
        genus, species = tax[-2:]
        if not genus or not species or not genus[0].isupper():
            continue
        if not species.replace("-", "").isalpha() or not species[0].islower():
            continue
        if species.casefold() in excluded:
            continue
        name = genus + " " + species
        key = unicodedata.normalize("NFKC", name).casefold()
        if key not in seen:
            seen.add(key)
            yield i, [name, common or "", *tax[1:5]]


def taxonomy_index(path):
    taxonomy = json.loads(path.read_text("utf-8"))
    if len(taxonomy) != 867455:
        raise ValueError("Unexpected source taxonomy length")
    ids, labels = zip(*plant_rows(taxonomy))
    print("Unique plant candidate names", len(labels), flush=True)
    return np.asarray(ids, dtype=np.int64), labels


def write_labels(folder, labels):
    output = folder / "plant_taxonomy.json"
    output.write_text(json.dumps(labels, ensure_ascii=False, separators=(",", ":")), "utf-8")
    with (folder / "plant_taxonomy.csv").open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(["scientific", "common", "phylum", "class", "order", "family"])
        writer.writerows(labels)

EXPECTED_ROWS = 333494
EXPECTED_LABELS_SHA256 = "06d1b99d3a37cb97bd09a2ddab037f38c5751044794d5d22365b68bbe9645239"


def compact(source, ids, output):
    """Read selected taxonomy columns and write normalized, row-major FP16 vectors."""
    original = np.load(source, mmap_mode="r", allow_pickle=False)
    if original.shape != (768, 867455) or original.dtype != np.float32:
        raise ValueError("Unexpected BioCLIP 2 embedding dimensions or dtype")
    if ids.ndim != 1 or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("Plant labels must follow the original taxonomy order")
    target = np.lib.format.open_memmap(
        output, mode="w+", dtype=np.float16, shape=(len(ids), 768)
    )
    worst = 0.0
    try:
        for start in range(0, len(ids), 4096):
            rows = ids[start : start + 4096]
            block = original[:, rows].T
            lengths = np.linalg.norm(block, axis=1, keepdims=True)
            if not np.isfinite(lengths).all() or np.any(lengths <= 1e-8):
                raise ValueError(f"Invalid source vector in block starting at {start}")
            block /= lengths
            segment = target[start : start + len(rows)]
            segment[:] = block
            norms = np.linalg.norm(segment.astype(np.float32), axis=1)
            worst = max(worst, float(np.max(np.abs(norms - 1.0))))
            if not np.isfinite(norms).all() or worst > 0.001:
                raise ValueError(f"FP16 vector validation failed near row {start}")
            del segment
        target.flush()
    finally:
        del target
    print(f"Largest FP16 norm error: {worst:.8f}", flush=True)


def build(cache, output, offline=False):
    if offline and not all((cache / name).is_file() for name in INPUTS):
        raise FileNotFoundError("Offline mode requires both pinned source files in --cache")
    names, matrix = (fetch(cache, name) for name in INPUTS)
    ids, labels = taxonomy_index(names)
    # Some published columns (14,310 plant names in this revision) are
    # all-zero placeholders. Remove corresponding labels and rows in lockstep.
    source = np.load(matrix, mmap_mode="r", allow_pickle=False)
    if source.shape != (768, 867455) or source.dtype != np.float32:
        raise ValueError("Unexpected source shape")
    keep = np.zeros(len(ids), dtype=bool)
    for j in range(0, len(ids), 4096):
        block = source[:, ids[j : j + 4096]].T
        norms = np.linalg.norm(block, axis=1)
        keep[j : j + len(norms)] = np.isfinite(norms) & (norms > 1e-8)
    labels = [x for x, ok in zip(labels, keep, strict=True) if ok]
    ids = ids[keep]
    del source
    print("Searchable plant candidates", len(labels), "excluded", int((~keep).sum()), flush=True)
    if len(labels) != EXPECTED_ROWS:
        raise ValueError("The number of plant candidates does not match the reference")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as work:
        tmp = Path(work)
        write_labels(tmp, labels)
        del labels
        if digest(tmp / "plant_taxonomy.json") != EXPECTED_LABELS_SHA256:
            raise ValueError("Unexpected plant taxonomy content or order")
        compact(matrix, ids, tmp / "plant_embeddings.npy")
        for name in ("plant_taxonomy.csv", "plant_taxonomy.json", "plant_embeddings.npy"):
            part = tmp / name
            checksum = digest(part)
            print(name, part.stat().st_size, checksum, flush=True)
            final = output / name
            if final.exists() and digest(final) == checksum:
                continue
            part.replace(final)
    return len(ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".downloads")
    parser.add_argument("--output", type=Path, default=ROOT / "species_broad")
    parser.add_argument("--offline", action="store_true", help="Use previously verified local inputs only")
    args = parser.parse_args()
    build(args.cache, args.output, args.offline)
