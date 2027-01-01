"""Exact scientific-name matches. Never generate a name for an unknown species."""
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=3)
def mappings(name):
    path = Path(__file__).resolve().with_name(name + ".json")
    return json.loads(path.read_text("utf-8-sig")) if path.is_file() else {}


def chinese_name(scientific):
    return (mappings("plant_names").get(scientific)
            or mappings("broad_plant_names").get(scientific, ""))


def aliases(scientific):
    return mappings("plant_aliases").get(scientific, [])
