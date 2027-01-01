"""Bundle only the prepared model files into a local PyInstaller directory."""

from pathlib import Path
import os

import PyInstaller.__main__


ROOT = Path(__file__).resolve().parent
DATA = [
    "animal_sketch.pth",
    "BioVision_logo.png",
    "BioVision.ico",
    "plant_names.json",
    "ambiguous_names.json",
    "plant_aliases.json",
    "broad_plant_names.json",
    "species_broad/plant_taxonomy.json",
    "species_broad/plant_embeddings.npy",
    "species_eva02/config.json",
    "species_eva02/model.safetensors",
    "species_broad/visual.safetensors",
    "species_broad/animal_taxonomy.json",
    "species_broad/animal_embeddings.npy",
    "species_broad/extra_ensemble.json",
    "species_broad/extra_ensemble.safetensors",
    "species_catalog.sqlite",
]


def validate_artwork():
    from PIL import Image

    expected = {(n, n) for n in (16, 24, 32, 48, 64, 128, 256)}
    with Image.open(ROOT / "BioVision_logo.png") as original:
        if original.mode != "RGBA" or original.width != original.height:
            raise ValueError("Expected square RGBA artwork")
    with Image.open(ROOT / "BioVision.ico") as icon:
        if icon.ico.sizes() != expected:
            raise ValueError("Incorrect Windows icon sizes")
        for size in expected:
            frame = icon.ico.getimage(size).convert("RGBA")
            edge = size[0] - 1
            if any(frame.getpixel(pt)[3] for pt in ((0, 0), (0, edge), (edge, 0), (edge, edge))):
                raise ValueError("Icon corners must remain transparent")


def main():
    validate_artwork()
    args = [
        "--name",
        "BioVision",
        "--onedir",
        "--windowed",
        "--noupx",
        "--distpath",
        str(ROOT / "dist"),
        "--workpath",
        str(ROOT / "work"),
        "--specpath",
        str(ROOT / "spec"),
        "--paths",
        str(ROOT),
        "--hidden-import",
        "open_clip.transformer",
        "--collect-submodules",
        "timm.models",
        "--collect-data",
        "timm",
        "--collect-data",
        "open_clip",
    ]
    if (ROOT / "BioVision.ico").is_file():
        args.extend(["--icon", str(ROOT / "BioVision.ico")])
    for filename in DATA:
        path = ROOT / filename
        if path.is_file():
            print("Including", filename)
            args.extend(["--add-data", str(path) + os.pathsep + str(Path(filename).parent)])
    PyInstaller.__main__.run([*args, str(ROOT / "BioVision.py")])


if __name__ == "__main__":
    main()
