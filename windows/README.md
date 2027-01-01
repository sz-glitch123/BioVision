# BioVision for Windows

[Overview](../README.md) · [Evaluation](../EVALUATION.md) · [Licenses](../THIRD_PARTY.md)

## Environment

Use 64-bit Python 3.13 with Tk. The commands below run in PowerShell from this directory. Keep the virtual environment and private data outside the source tree when practical. The source UI can start without weights. Choose a mode after preparing its assets.

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m unittest -v test_core
& $py BioVision.py --smoke-test
~~~

For acceleration, use a compatible [PyTorch and TorchVision pair](https://pytorch.org/get-started/locally/) matching the pinned versions and your NVIDIA driver. CPU inference is available. Review [upstream terms](../THIRD_PARTY.md) before downloading or training. The app reads trusted local files and blocks Python socket connections during inference. The separate setup and training tools need network access for uncached inputs.

## Prepare the base models

~~~powershell
& $py prepare_assets.py eva catalog
& $py BioVision.py
~~~

This fetches and verifies the pinned EVA-02 configuration and checkpoint. One model compares all 10,000 classes. It preserves 341 fungal classes in the competition. The fine plant path rejects a non-plant winner. Below 0.90 on the standard view, it averages three full distributions, adding a resized whole image and an 85% center crop. Scores below 0.35 are flagged uncertain. See [the protocol](plant_validation/VALIDATION.md).

Drag a photo onto the canvas or use Ctrl+O. Photos retain their original dimensions before model preprocessing. Ctrl+Enter repeats inference, Ctrl+L clears the canvas and Ctrl+F searches the read-only catalog. Search by kingdom and mode together. The catalog includes the eight sketch category names even before the optional sketch checkpoint is installed. Scientific and common names are available without a Chinese dictionary.

## Add optional assets

Run only the steps needed for your chosen features.

1. **Both retrieval indexes.** Run `& $py prepare_assets.py broad plants`. The `broad` job prepares the shared BioCLIP 2 encoder and animal index. The `plants` job reuses the same downloaded text pair and makes a distinct plant index. For plant retrieval alone use `& $py prepare_assets.py encoder plants`. To regenerate the plant index from a verified cache offline, run `& $py prepare_plant_index.py --offline`. Keep several GB available for the download cache, working files and output. The plant filter excludes 14,310 zero vectors. Search scores are cosine similarities.
2. **Sketches.** Run `& $py train_animals_sketch.py` to obtain the Quick, Draw! subsets and train `animal_sketch.pth`. Save any existing checkpoint before retraining. Training results vary.
3. **Optional animal classes.** Run `& $py prepare_assets.py encoder` if the encoder is absent. Follow the [supplemental training recipe](SUPPLEMENT.md) with your own permitted samples. The separate reference extension added 91 species. Its training data and weights are unavailable in the repository.
4. **Chinese plant names.** Follow [the name-source guide](PLANT_NAMES.md) to obtain the separate iNaturalist taxonomy archive. Run `& $py build_plant_names.py --archive inaturalist-taxonomy.dwca.zip --config species_eva02/config.json --out .`. A different snapshot requires manual verification and may yield different counts. The reference installation matched 3,344 of 4,271 fine plant species. Missing translations fall back to common or scientific names.
5. **Rebuild lookup.** Run `& $py prepare_assets.py catalog` after changes to names, indexes or heads. It rebuilds the catalog from the actual installed labels with separate kingdom flags. Restart the app after preparation.

## Check and package

With both indexes available, run `& $py evaluate.py counts`. The full UI test below assumes both indexes, the sketch model and the reference Chinese names. Supply local animal and plant photo paths. Omit `--catalog` without the reference names. The test exercises actual Tk controls and the Windows file-drop callback. Add `--report result.json` to save a fresh UTF-8 report.

~~~powershell
& $py BioVision.py --smoke-test --sketch --catalog --species animal.jpg --plant plant.jpg --drop plant.jpg --broad animal.jpg --plant-broad plant.jpg
& $py -m pip install -r requirements-build.txt
& $py build_windows.py
.\dist\BioVision\BioVision.exe
~~~

The PyInstaller build includes only available assets in the explicit list in `build_windows.py`. Keep the entire output directory together. For a new per-user installation, close the test instance and run the following from the same directory.

~~~powershell
.\install_windows.ps1 -CheckOnly
.\install_windows.ps1
~~~

The installer checks the executable, icon, paths and 10 GB limit. It refuses an existing BioVision directory or shortcut. It creates `%LOCALAPPDATA%\Programs\BioVision` and `BioVision.lnk` on the desktop. An existing AnimalVision installation remains separate. A packaged app includes additional third-party components whose terms must be reviewed before distribution.

The project ships a seven-size Windows icon. To reproduce it with Windows System.Drawing, specify a fresh output path, for example `.\create_icon.ps1 -Png .\BioVision_logo.png -Ico .\check.ico`. The 32-pixel frame appears first for Tk compatibility. Other sizes are 16, 24, 48, 64, 128 and 256. The logo is excluded from the code license.
