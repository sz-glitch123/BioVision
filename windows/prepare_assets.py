"""Download only the requested resources from their upstream hosts.

See THIRD_PARTY.md for licensing. This script runs separately from the offline UI.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent
BROAD = ROOT / "species_broad"
CACHE = ROOT / ".downloads"
EVA = ROOT / "species_eva02"
EVA_URL = (
    "https://huggingface.co/timm/eva02_large_patch14_clip_336.merged2b_ft_inat21/"
    "resolve/e3840d8ba7d93092d9c23dfb02b5df5d30917f79/"
)
BIO_URL = (
    "https://huggingface.co/imageomics/bioclip-2/resolve/2957b322090f9cb17ae72c71981c7218a28d81e0/"
)
TREE_URL = (
    "https://huggingface.co/datasets/imageomics/TreeOfLife-200M/"
    "resolve/41f7bd67aec3de20f89b99390212dfdbce9501a6/embeddings/"
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, dest, digest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if sha256(dest) != digest:
            raise ValueError(f"Unexpected local file: {dest}. Move it aside and retry.")
        print("Verified", dest.name)
        return dest
    print("Fetching", dest.name, flush=True)
    part = dest.with_name(dest.name + ".part")
    start = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
        if response.status_code == 416 and start:
            if sha256(part) == digest:
                part.replace(dest)
                return dest
            part.unlink()
            raise ValueError(f"Stale partial file for {dest.name}. Retry.")
        response.raise_for_status()
        resume = response.status_code == 206
        if resume and not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
            raise ValueError("Unexpected range from upstream")
        with part.open("ab" if resume else "wb") as out:
            for chunk in response.iter_content(4 * 1024 * 1024):
                out.write(chunk)
    if sha256(part) != digest:
        part.unlink()
        raise ValueError(f"SHA-256 mismatch: {dest.name}. Check the upstream version.")
    part.replace(dest)
    return dest


def eva():
    print("EVA-02 weights are CC BY-NC 4.0. See THIRD_PARTY.md.")
    fetch(
        EVA_URL + "config.json",
        EVA / "config.json",
        "e07af5d9f95e742a6674b803d21526ebfbd428f99312d691617aa657c0781f09",
    )
    fetch(
        EVA_URL + "model.safetensors",
        EVA / "model.safetensors",
        "94eda60d0f0fdb5b8d497bd897c1927a3d5fb80a783c77726414926d330656be",
    )


def encoder():
    from safetensors import safe_open
    from safetensors.torch import save_file

    full = fetch(
        BIO_URL + "open_clip_model.safetensors",
        CACHE / "open_clip_model.safetensors",
        "b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef",
    )
    BROAD.mkdir(exist_ok=True)
    with safe_open(full, framework="pt", device="cpu") as model:
        visual = {
            key[7:]: model.get_tensor(key).half().contiguous()
            for key in model.keys()
            if key.startswith("visual.")
        }
    if len(visual) != 296:
        raise ValueError("Unexpected BioCLIP 2 architecture")
    temp = BROAD / "visual.safetensors.part"
    save_file(
        visual, str(temp), metadata={"source": "imageomics/bioclip-2 official visual encoder, fp16"}
    )
    temp.replace(BROAD / "visual.safetensors")


def animal_rows(taxonomy):
    """Preserve input order and retain the first instance of each binomial."""
    seen = set()
    for i, (tax, common) in enumerate(taxonomy):
        if len(tax) != 7 or tax[0] != "Animalia":
            continue
        genus, species = tax[-2:]
        if not genus or not species or not genus[0].isupper():
            continue
        if not species.replace("-", "").isalpha() or not species[0].islower():
            continue
        if species.lower() in {"sp", "spp", "cf", "aff", "unknown", "unidentified", "null", "none"}:
            continue
        name = genus + " " + species
        if name not in seen:
            seen.add(name)
            yield i, [name, common or "", *tax[1:5]]


def broad():
    encoder()
    names = fetch(
        TREE_URL + "txt_emb_species.json",
        CACHE / "txt_emb_species.json",
        "4648928b006f85d83d28e5a27074ca9363465d82e778d708b369c5eaf54b8ef5",
    )
    source = fetch(
        TREE_URL + "txt_emb_species.npy",
        CACHE / "txt_emb_species.npy",
        "c72442de7b0cb7fcb55ab7ca08099d0f42fbd6769efe16ca64c1daa7a8b87db2",
    )
    tax = json.loads(names.read_text("utf-8"))
    matrix = np.load(source, mmap_mode="r", allow_pickle=False)
    if matrix.shape[0] == 768:
        matrix = matrix.T
    if matrix.shape != (len(tax), 768):
        raise ValueError("Taxonomy and embedding rows disagree")
    ids, labels = zip(*animal_rows(tax))
    del tax
    if len(ids) != 438540:
        raise ValueError(f"Unexpected animal index size: {len(ids)}")
    with TemporaryDirectory(dir=BROAD) as folder:
        tmp = Path(folder)
        label_file = tmp / "animal_taxonomy.json"
        label_file.write_text(
            json.dumps(labels, ensure_ascii=False, separators=(",", ":")), "utf-8"
        )
        if sha256(label_file) != "5c093744392a3a535bcb58e88c805adc384b1571726ecd99423231d47dcdd479":
            raise ValueError("Animal taxonomy differs from the reference build")
        with (tmp / "animal_taxonomy.csv").open("w", newline="", encoding="utf-8-sig") as out:
            writer = csv.writer(out)
            writer.writerow(["scientific", "common", "phylum", "class", "order", "family"])
            writer.writerows(labels)
        dest = np.lib.format.open_memmap(
            tmp / "animal_embeddings.npy", mode="w+", dtype=np.float16, shape=(len(ids), 768)
        )
        for j in range(0, len(ids), 4096):
            vectors = np.array(matrix[list(ids[j : j + 4096])], dtype=np.float32)
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
            dest[j : j + len(vectors)] = vectors
        dest.flush()
        del dest
        for path in tmp.iterdir():
            path.replace(BROAD / path.name)
    print("Broad candidates", len(labels))


def catalog():
    import animal_broad
    import animal_species
    from species_catalog import build_database

    # Rebuild CSV inputs from the actual models instead of shipping label dumps.
    with TemporaryDirectory(dir=ROOT) as folder:
        tmp = Path(folder)
        with (tmp / "animal_species_labels.csv").open("w", newline="", encoding="utf-8-sig") as out:
            writer = csv.writer(out)
            writer.writerow(["index", "scientific", "common", "chinese", "group"])
            for item in animal_species.categories():
                if item["group"] in animal_species.ANIMAL_GROUPS:
                    writer.writerow(
                        [
                            item["index"],
                            item["scientific"],
                            item["common"],
                            item["chinese"],
                            animal_species.ANIMAL_GROUPS[item["group"]],
                        ]
                    )
            if animal_broad.has_extension():
                meta = json.loads((BROAD / "extra_ensemble.json").read_text("utf-8"))
                for i, (name, common) in enumerate(zip(meta["names"], meta["common"], strict=True)):
                    writer.writerow([f"extra-{i}", name, common, "", "扩展物种"])
        with (tmp / "plant_species_labels.csv").open("w", newline="", encoding="utf-8-sig") as out:
            writer = csv.writer(out)
            writer.writerow(["index", "scientific", "common", "chinese", "group"])
            for item in animal_species.plant_categories():
                writer.writerow([item[k] for k in ("index", "scientific", "common", "chinese", "group")])
        db = tmp / "species_catalog.sqlite"
        counts = build_database(tmp, db, taxonomy=BROAD / "animal_taxonomy.csv")
        for path in tmp.iterdir():
            path.replace(ROOT / path.name)
        print(counts)


def plants():
    from prepare_plant_index import build

    build(CACHE, BROAD, False)


JOBS = {
    "eva": eva,
    "encoder": encoder,
    "broad": broad,
    "plants": plants,
    "catalog": catalog,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", choices=JOBS)
    for job in parser.parse_args().jobs:
        JOBS[job]()


if __name__ == "__main__":
    main()
