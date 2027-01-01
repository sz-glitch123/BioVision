# Evaluation and limitations

These are measurements from the Windows reference pipeline. The public checkout starts without model files and cannot recreate the private animal extension from source alone.

| Path | Evaluation set | First-choice hits | Top-1 |
| --- | --- | ---: | ---: |
| Plant, original view | 256 distinct iNat21 validation species | 230/256 | 89.84% |
| Plant, selected multi-view rule, single-image inference | 512 other iNat21 validation species | 466/512 | 91.02% |
| Animal, including the optional extension gate | 160 base animal species, one photo each | 147/160 | 91.88% |
| Sketch CNN | Eight Quick, Draw! classes, 1,000 held-out examples each | 6,931/8,000 | 86.64% |

## Plant confirmation

The 512 confirmation cases were separate from 64 development and 256 initial test images by scientific name, class ID, source image ID and SHA-256. The 512 photos cover a subset of classes already known to the upstream model. The selected rule scored **500/512 Top-5 (97.66%)**. Its ordinary Top-1 count includes predictions marked uncertain.

- 29 predictions had low confidence. Three non-plant winners were declined.
- Counting all uncertain and declined results as misses gives **454/512 (88.67%)**.
- Among the remaining 480 predictions, 454 were correct (94.58%). This conditional figure excludes 32 inputs.
- The sample comes from one confirmation shard and is uneven across taxonomic groups. It cannot establish performance across all 4,271 species, in other regions or on unknown classes.

See [validation and replay](windows/plant_validation/VALIDATION.md) for the exact sampling method, class breakdown, pinned source and difference between single and batch inference.

## Other modes

The animal test includes the optional decision gate but targets only the 160 base species in [the reference split](windows/inat-split.txt). It yielded 145/160 clear, correct identifications, including 145 correct among 150 unflagged images. It does not estimate performance on the 91 added species.

The split lists zero-based dataset row and category ID pairs from the [MVRL iNat21 validation mirror](https://huggingface.co/datasets/MVRL/iNat-2021-val). The mirror labels this split `train`. Use permitted images only. Verify the category IDs and retain each original JPEG as `{row}_{category_id}.jpg` in a private directory. From `windows/`, point `--validation` to that directory.

~~~powershell
python evaluate.py animal-app --validation path\to\validation_sample
python evaluate.py species --validation path\to\validation_sample
python evaluate.py sketches
~~~

The `species` task compares the base model with its mirrored variant. The sketch evaluation needs the prepared local subsets and trained checkpoint. These inputs are excluded from Git.

The two broad searches have no measured overall species accuracy here. Their three candidates are ordered by cosine similarity. Candidate counts describe index rows, and classification counts describe model labels. The sets overlap.

## Windows verification

The reference app was tested on an RTX 4060 Laptop GPU. Across five modes the measured PyTorch peak allocation was 1,925,903,360 bytes and peak reservation was 2,082,471,936 bytes. These measurements depend on the environment. The interface test checks an imported photo, its original dimensions, the Win32 drop callback, animal and plant inference, candidate display, sketch prediction, and a filtered SQLite search. It sends a Windows drop message programmatically. It does not measure generalization.
