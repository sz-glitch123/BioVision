<p align="center">
  <img src="windows/BioVision_logo.png" width="116" height="116" alt="BioVision logo, a green paw with golden leaves">
</p>

# BioVision

**Offline animal and plant identification for Windows.** Drop a photo onto the canvas, sketch an animal, or look up a species by scientific name, common name or an available Chinese name. The interface is in Chinese. Inference and SQLite search run locally.

[Windows setup](windows/README.md) · [简体中文](README.zh-CN.md) · [Evaluation](EVALUATION.md) · [Model and data terms](THIRD_PARTY.md)

BioVision grew out of my handwritten 0 vs. 1 classifier and the Windows version of [AnimalVision](https://github.com/sz-glitch123/AnimalVision). I used AI assistance to develop the interface, offline search, asset preparation and evaluation tools. BioVision uses **pretrained EVA-02 and BioCLIP 2**. The animal sketch network and optional supplemental heads are trained separately.

## Five modes

| Select in the app | Reference coverage | Output |
| --- | ---: | --- |
| 精细植物 · Plant identification | 4,271 | One species, a tentative result or no identification |
| 精细动物 · Animal identification | 5,479 | 5,388 base species plus 91 optional additions |
| 植物候选 · Plant search | 333,494 | Three suggestions ranked by image–text cosine similarity |
| 动物候选 · Animal search | 438,540 | Three suggestions from the animal index |
| 手绘动物 · Sketch recognition | 8 | Animal category and confidence |

The catalog filters by kingdom and mode. A species may occur in both an index and a classifier. Candidate counts overlap with classification counts. A similarity rank cannot confirm a species. Never use BioVision to decide whether a plant is edible or safe for medical use.

## Run the base classifiers

Use 64-bit Python 3.13 with Tk on Windows. Review the [resource terms](THIRD_PARTY.md) first. The EVA-02 checkpoint is licensed for **noncommercial use**. Setup downloads dependencies, a verified configuration and about 1.26 GB of weights. No model files are included in Git.

~~~powershell
git clone https://github.com/sz-glitch123/BioVision.git
Set-Location BioVision\windows
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v test_core
.\.venv\Scripts\python.exe prepare_assets.py eva catalog
.\.venv\Scripts\python.exe BioVision.py
~~~

Choose **精细植物** for a plant photo or **精细动物** for an animal. Press Ctrl+O to open a file and Ctrl+F to search. The base setup provides 4,271 plant classes, 5,388 animal classes and an offline catalog. See the [Windows guide](windows/README.md) to add Chinese names, retrieval, sketches and [supplemental animal classes](windows/SUPPLEMENT.md), or to build and install the app. The reference extension requires separately licensed training images and cannot be reproduced exactly from this repository alone.

## Measured performance

On a [held-out confirmation sample](windows/plant_validation/VALIDATION.md) of 512 iNaturalist validation images from 512 plant species, the desktop predictor achieved **466/512 Top-1 (91.02%)** and **500/512 Top-5 (97.66%)**. It marked 29 images uncertain and declined to identify three. Counting all 32 as misses gives **454/512 (88.67%)**. These results cover one sample of known classes. Performance on unfamiliar species, regions or photo conditions can differ.

## Source and licensing

- [windows/](windows/) contains the Tk application, model preparation, training, inference, catalog and packaging scripts.
- [EVALUATION.md](EVALUATION.md) describes the tests, sample sizes and limits. [Plant validation](windows/plant_validation/) includes sampling and offline replay scripts.
- [MIT](LICENSE) covers original code and documentation the contributors may license. The project logo is excluded. Models, data and dependencies have [separate terms](THIRD_PARTY.md). This repository does not include training photos, checkpoints, derived indexes, installers or mobile code.
