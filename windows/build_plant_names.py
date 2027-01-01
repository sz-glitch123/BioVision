"""Build local Chinese plant name indexes from a user-downloaded iNaturalist DwC-A."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

ARCHIVE_SHA256 = "e7901520bc36329dc3f8f24fb9175b729b832252576e8e619ce4cd28271b2961"
# Individually verified against iPlant, including older scientific combinations.
# Source URLs, attribution and scope are recorded in PLANT_NAMES.md.
VERIFIED = {
    "Cinnamomum camphora": ("樟", "香樟", "樟树"),
    "Hibiscus rosa-sinensis": ("朱槿", "扶桑", "佛桑"),
    "Eschscholzia californica": ("花菱草",),
}
# Only select names actually present in the simplified-Chinese source rows.
PREFERRED = {
    "Solanum tuberosum": "马铃薯",
    "Magnolia grandiflora": "广玉兰",
    "Ficus microcarpa": "榕树",
    "Coffea arabica": "小粒咖啡",
    "Nelumbo nucifera": "莲",
    "Solanum lycopersicum": "番茄",
}


def table(z, name, expected):
    with io.TextIOWrapper(z.open(name), encoding="utf-8-sig", newline="") as inp:
        rows = csv.reader(inp)
        header = next(rows)
        indices = [header.index(field) for field in expected]
        for row in rows:
            yield tuple(row[i] for i in indices)


def valid_chinese(text):
    return bool(re.fullmatch(r"[\u3400-\u9fff]{1,16}", text)) and not text.endswith(
        ("属", "科", "亚种", "品种")
    )


def build(config, archive, out, accept_new_snapshot=False):
    cfg = json.loads(config.read_text("utf-8-sig"))
    plants = {
        n for n in cfg["label_names"]
        if cfg["label_descriptions"][n].rsplit(", ", 1)[-1] == "Plant"
    }
    if len(plants) != 4271 or len(cfg["label_names"]) != 10000:
        raise ValueError("Unexpected iNat21 model label set")
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256 and not accept_new_snapshot:
        raise ValueError("Different snapshot. Review provenance before using --accept-new-snapshot.")

    with ZipFile(archive) as z:
        by_id = {}
        counts = Counter()
        fields = ["id", "kingdom", "taxonRank", "scientificName"]
        for tid, kingdom, rank, sci in table(z, "taxa.csv", fields):
            if kingdom == "Plantae" and rank == "species" and len(sci.split()) == 2:
                by_id[tid] = sci
                counts[sci] += 1
        rows = defaultdict(list)
        fields = ["id", "vernacularName", "language", "locality", "countryCode", "created"]
        for priority, variant in enumerate(("simplified", "traditional")):
            source = f"VernacularNames-chinese-{variant}.csv"
            for tid, text, lang, locality, country, date in table(z, source, fields):
                text = text.strip()
                if lang not in ("zh-CN", "zh", "zh-TW", "zh-HK", "zh-Hant"):
                    continue
                if tid not in by_id or not valid_chinese(text):
                    continue
                sci = by_id[tid]
                if counts[sci] != 1:
                    continue
                rank = (priority, text != PREFERRED.get(sci), bool(locality),
                        country not in ("CN", ""), date, text)
                rows[sci].append((rank, text, tid, variant))

    primary = {}
    aliases = {}
    trace = {}
    for sci in sorted(rows.keys() | VERIFIED.keys()):
        if sci in VERIFIED:
            values = list(VERIFIED[sci])
            trace_info = {"source": "iPlant"}
        else:
            options = sorted(rows[sci])
            best = options[0]
            values = list(dict.fromkeys(v for _, v, _, variant in options if variant == best[3]))
            trace_info = {"source": best[3], "taxon_id": int(best[2])}
        primary[sci] = values[0]
        if sci in plants:
            trace[sci] = trace_info
            if len(values) > 1:
                aliases[sci] = values[1:]

    fine = {n: v for n, v in primary.items() if n in plants}
    if not all(fine.get(n) == v for n, v in {
        "Helianthus annuus": "向日葵", "Nelumbo nucifera": "莲",
        "Monstera deliciosa": "龟背竹", "Solanum lycopersicum": "番茄",
    }.items()):
        raise ValueError("Unexpected results for known species")
    if "荷花" not in aliases["Nelumbo nucifera"] or "西红柿" not in aliases["Solanum lycopersicum"]:
        raise ValueError("Missing expected aliases")
    out.mkdir(exist_ok=True, parents=True)
    for filename, data in [("plant_names.json", fine), ("plant_aliases.json", aliases),
                           ("broad_plant_names.json", primary),
                           ("plant_name_sources.json", {"archive_sha256": digest, "labels": trace})]:
        temp = out / (filename + ".part")
        temp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                        encoding="utf-8")
        temp.replace(out / filename)
    print("Source archive", digest)
    print("Matched names", len(fine), "out of", len(plants), Counter(x["source"] for x in trace.values()))
    print("Fine classes with aliases", len(aliases), "additional names", sum(map(len, aliases.values())))
    print("Unfiltered lookup table for broad labels", len(primary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("species_eva02/config.json"))
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("species_eva02"))
    p.add_argument("--accept-new-snapshot", action="store_true")
    args = p.parse_args()
    build(args.config, args.archive, args.out, args.accept_new_snapshot)
