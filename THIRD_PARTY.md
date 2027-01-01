# BioVision resource and license notes

## What the repository includes

The [MIT license](LICENSE) covers the original source and accompanying documentation that the contributors may license. BioVision builds on the Windows code of [AnimalVision](https://github.com/sz-glitch123/AnimalVision). Keep its existing copyright and permission notice with copies or substantial portions of that software.

The BioVision logo PNG and its Windows ICO are included for identification of this project. The code license excludes this artwork. The rights holder reserves rights in the logo to the extent available under applicable law. Obtain separate permission for reuse outside the project.

The repository omits model weights, training images, evaluation photos, raw taxonomy archives, embedding matrices, generated dictionaries, SQLite databases and packaged applications. Review the terms below before preparing local assets. A Windows build containing these resources has additional obligations.

## Models and retrieval

| Resource and pinned source | How BioVision uses it | Terms and attribution |
| --- | --- | --- |
| [EVA-02, timm iNat21 model card](https://huggingface.co/timm/eva02_large_patch14_clip_336.merged2b_ft_inat21/blob/e3840d8ba7d93092d9c23dfb02b5df5d30917f79/README.md) | The upstream model was fine-tuned on [iNaturalist 2021](https://github.com/visipedia/inat_comp/tree/master/2021). BioVision reuses its original 10,000 outputs, including 5,388 animal classes, 4,271 plant classes and 341 fungi. Plant inference may average multiple image views. | **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**. Use the checkpoint only for noncommercial purposes under this license. Retain attribution, source, license and applicable notices, and indicate changes when sharing adapted material. Commercial use requires a separate grant. |
| [Imageomics BioCLIP 2](https://huggingface.co/imageomics/bioclip-2/blob/2957b322090f9cb17ae72c71981c7218a28d81e0/README.md) | Extracts the pretrained visual encoder locally and converts it to FP16 for retrieval and optional animal heads. BioCLIP 2 was trained upstream on TreeOfLife-200M starting from a CLIP model pretrained on LAION-2B. | The pinned model card lists MIT. Preserve the applicable upstream notices with any copies. Review the separate data terms below. |
| [TreeOfLife-200M text embeddings](https://huggingface.co/datasets/imageomics/TreeOfLife-200M/blob/41f7bd67aec3de20f89b99390212dfdbce9501a6/embeddings/README.md) | The paired BioCLIP 2 text vectors and species labels provide separate local animal and plant indexes. The labels use seven taxonomic ranks and common names from the [GBIF Backbone Taxonomy](https://doi.org/10.15468/39omei). Filtering, deduplication and normalization produce 438,540 animal candidates and 333,494 plant candidates. Similarities rank suggestions only. | Gu et al., Imageomics, 2025. The [dataset card](https://huggingface.co/datasets/imageomics/TreeOfLife-200M/blob/41f7bd67aec3de20f89b99390212dfdbce9501a6/README.md#licensing-information) dedicates the **compilation** under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Individual images and text retain source terms. The cited GBIF occurrence snapshot is CC BY-NC 4.0. Check the relevant records and terms before redistributing labels or vectors. |

[Asset preparation](windows/prepare_assets.py) and the [plant index builder](windows/prepare_plant_index.py) pin upstream revisions and verify SHA-256 digests. Use BioCLIP 2 with the matching text pair. A later BioCLIP 2.5 index may differ in dimensions or ordering. These scripts fetch model and embedding files without downloading the TreeOfLife image collection.

## Training, evaluation and names

- **Hand-drawn animals.** Google’s [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset#license) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [sketch trainer](windows/train_animals_sketch.py) selects the first 8,500 bitmap examples per category for eight categories, centers strokes, splits examples and augments training inputs. Credit Google and describe changes when sharing adapted material.
- **Optional animal heads.** The reference installation adds 91 animal species for 5,479 total. Historical training used photographs with mixed terms, including noncommercial restrictions. The original data and learned heads are excluded. Follow the [supplemental recipe](windows/SUPPLEMENT.md) with images you have permission to use, retaining source and license records. A new training run will depend on the supplied classes and images.
- **Validation.** [MVRL’s iNat21 validation mirror](https://huggingface.co/datasets/MVRL/iNat-2021-val/blob/e282d011f111c7101f8c7b272174ba9502a60134/README.md) calls its split `train`. BioVision uses these data for evaluation. Each photograph has its own creator and terms. Check the source record, rights holder and [iNaturalist licensing guidance](https://www.inaturalist.org/pages/help#license). Keep downloaded shards, photos and private manifests out of public commits. The [plant evaluation](windows/plant_validation/VALIDATION.md) describes the fixed selection protocol and results on the local sample.
- **Chinese plant names.** The local name builder matches scientific names against the iNaturalist contributors’ [Darwin Core archive](https://www.inaturalist.org/taxa/inaturalist-taxonomy.dwca.zip). The reference snapshot dated 2026-12-01 discusses the factual nature of taxonomy without granting an explicit Creative Commons license. A separate GBIF listing cannot establish the terms of this snapshot. Three names were checked against iPlant, Institute of Botany, Chinese Academy of Sciences. See [source links and archive checksum](windows/PLANT_NAMES.md). The site’s images and descriptions remain with their respective owners.

## Software dependencies

Install the [runtime dependencies](windows/requirements.txt) and [build tools](windows/requirements-build.txt) separately. The reference environment uses the following upstream projects.

| Packages | Terms in the reference environment |
| --- | --- |
| [PyTorch](https://github.com/pytorch/pytorch), [TorchVision](https://github.com/pytorch/vision) | BSD-3-Clause and BSD respectively, plus bundled notices. Check accelerator libraries separately. |
| [NumPy](https://github.com/numpy/numpy), [Pillow](https://github.com/python-pillow/Pillow) | NumPy includes BSD-3-Clause, 0BSD, MIT, Zlib and CC0-1.0 components. Pillow lists MIT-CMU. |
| [timm](https://github.com/huggingface/pytorch-image-models), [safetensors](https://github.com/huggingface/safetensors), [Requests](https://github.com/psf/requests), optional [PyArrow](https://arrow.apache.org/) for sampling | Apache-2.0 with applicable license and notice files. |
| [OpenCLIP](https://github.com/mlfoundations/open_clip) | MIT. The Python implementation and individual checkpoints have separate terms. |
| [PyInstaller](https://pyinstaller.org/en/stable/license.html) | GPL-2.0-or-later with a special exception for building and distributing packaged programs. Review the exception and the licenses of everything included in a build. |

Before shipping a binary, inspect the actual dependency tree and preserve all required notices for Python, Tcl/Tk, native libraries, GPU runtimes, models and data. The project’s code license alone cannot authorize commercial use of a package containing the EVA-02 checkpoint.
