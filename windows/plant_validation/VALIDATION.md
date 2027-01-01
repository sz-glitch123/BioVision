# Fine plant recognition on iNaturalist 2021

On a held-out set of **512 species with one photograph each**, the Windows predictor returned the correct first choice for **466/512 (91.02%)**. The correct species appeared in its five highest scores on **500/512 (97.66%)**. The app flags uncertain results. Counting every flagged result as an error gives **454/512 (88.67%)**. Of the 480 unflagged results, 454 were correct (94.58%).

## How the scores were counted

Rank all 10,000 original EVA-02 outputs, including animals and fungi. Preserve the original class IDs and softmax probabilities. Flag a result if the winner is outside the 4,271 plants or if its probability is below 0.35. Strict accuracy counts only correct, unflagged winners in the numerator and keeps all images in the denominator. Top-5 is an evaluation statistic. The separate broad search displays similarity-ranked suggestions and has no accuracy estimate here.

| Study and inference policy | Images | Top-1 hits | Top-5 hits | Unflagged | Correct and unflagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial test, original view | 256 | 230 | 249 | 246 | 227 |
| Confirmation, original view, batches of four | 512 | 465 | 500 | 478 | 452 |
| Confirmation, additional views, batches of four | 512 | 466 | 500 | 481 | 455 |
| Confirmation, additional views, one image at a time | 512 | 466 | 500 | 480 | 454 |

The three confirmation rows use the **same 512 photos**. The one-image run follows the desktop predictor and is the primary result. Batch size can affect floating-point values near decision thresholds. A second one-image run through the Windows UI image loader confirmed the counts. The only change in acceptance was Sambucus ebulus (original class 7674). Its score was 0.350869 in a batch and 0.348627 alone, on opposite sides of the 0.35 threshold. Of the 32 uncertain or declined results, three had a non-plant winner and 29 had a plant winner below threshold. The measured one-image run took 63.61 seconds on an RTX 4060 Laptop GPU with PyTorch 2.11.0+cu130. Peak PyTorch allocation was 1,296,559,104 bytes and peak reservation was 1,409,286,144 bytes. These measurements cover the plant predictor alone.

## Confirmation breakdown, one image at a time

| Taxonomic class | Images | Top-1 hits | Top-5 hits | Unflagged | Correct and unflagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bryopsida | 5 | 4 | 5 | 4 | 4 |
| Florideophyceae | 1 | 1 | 1 | 1 | 1 |
| Liliopsida | 78 | 73 | 78 | 76 | 72 |
| Lycopodiopsida | 2 | 2 | 2 | 2 | 2 |
| Magnoliopsida | 393 | 353 | 381 | 366 | 344 |
| Marchantiopsida | 1 | 1 | 1 | 1 | 1 |
| Pinopsida | 14 | 14 | 14 | 12 | 12 |
| Polypodiopsida | 17 | 17 | 17 | 17 | 17 |
| Polytrichopsida | 1 | 1 | 1 | 1 | 1 |

The sample represents two shards of an existing validation set. It does not establish accuracy across all species, locations, seasons or user photographs. Several strata contain only one or two observations. The 512 species were withheld from local view selection. The upstream pretrained model already covers these classes. Neither upstream pretraining overlap nor near-duplicate observations can be ruled out. The one-image gain over the original view on this sample is too small to establish a general improvement.

## Source and selection

The [MVRL iNat21 validation mirror](https://huggingface.co/datasets/MVRL/iNat-2021-val/tree/e282d011f111c7101f8c7b272174ba9502a60134/data) uses the split name `train` for the mirrored validation data. The sampling scripts pin the revision and SHA-256 values of shards 0 and 1. The labels are checked against folder kingdom, class ID and scientific name. The cultivated apple path omits the hybrid symbol and has a single explicit correction. Both phases use Hamilton allocation proportional to available unique species in each taxonomic class.

1. Shard 0 contained 1,730 eligible species. Seed 20270101 selected 64 development and 256 test species. Both the original and the mirrored probability mean scored 60/64 on development, so the original won the predefined tie. It scored 89.84% Top-1 and 97.27% Top-5 on the first test.
2. For the second study, the same 64 development examples selected a policy before confirmation. When the native view scores below 0.90, average its full probability vector with a resized whole image and an 85% center crop. This policy and the whole-image option each scored 61/64 Top-1 and 63/64 Top-5. Lower mean negative log-likelihood selected both extra views. See [protocol.txt](protocol.txt).
3. Shard 1 contained 1,681 eligible species after excluding all 320 earlier species. Seed 20270102 selected 512. The original strategy file documents a correction to the zero-development-count assertion in the sampling script. It retained the same selected views and thresholds. All 832 class IDs, scientific names, source image IDs and file hashes are distinct. The audit rechecks every JPEG hash, the config, the weights and the label mapping.

## Offline replay

Use Python 3.11 or newer with the Windows dependencies. Prepare the Windows source directory with its local EVA-02 model and config. Keep all photographs, attribution records, Parquet files, manifests and per-image results outside the repository. Respect the original image licenses and the model's CC BY-NC 4.0 terms.

From the Windows source directory, set `$sample` to the private sample directory containing `manifest.json`, `images/`, `confirm/manifest.json` and `confirm/images/`. No network is needed. The first command after setup verifies the sample without loading PyTorch. The last runs the predictor and prints aggregate counts.

~~~powershell
$windows = (Get-Location).Path
$replay = Join-Path $windows "plant_validation/single_confirm.py"
python $replay --windows $windows --sample $sample --audit-only
python $replay --windows $windows --sample $sample
~~~

### Rebuild the sample from local source shards

Install PyArrow for sampling. Copy this directory's scripts and protocol, preserving the `confirm/` subdirectory, to a new private working directory. Place the original shard 0 and 1 files there as `source.parquet` and `confirm/source.parquet` respectively. The preparation scripts only fetch the pinned public shards if explicitly called with `--download` and a shard is missing. That optional step requires Requests. The commands below use local files. Keep Python assertions enabled for the research scripts.

~~~powershell
Set-Location $sample
python prepare_plants.py --model-dir "$windows/species_eva02"
python evaluate_plants.py --windows $windows
python multiscale.py --windows $windows
Push-Location confirm
python prepare_confirm.py --model-dir "$windows/species_eva02"
Pop-Location
python multiscale.py --windows $windows --confirm
python $replay --windows $windows --sample $sample
~~~

The research scripts store selection records in `metrics/` and batch results in `confirm/metrics.json`. Use a fresh directory for a new selection. The offline replay accepts the original sample directory without changing any files.
