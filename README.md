# Leakage-Aware Fake News Detection on LIAR

Code and stored outputs for the MSc dissertation *Leakage-Aware Fake News Detection on the LIAR Benchmark: Fine-Tuned Transformers versus Classical Text Classifiers* (Gisma University of Applied Sciences).

Every table in the dissertation can be recomputed from the stored run files without retraining.

## Repository layout

| Path | Contents |
| --- | --- |
| `liar_benchmark_v4.ipynb` | The executed Kaggle notebook (with outputs) that produced every result in the dissertation |
| `liar_outputs/predictions/*.npz` | 112 stored runs: validation and test logits, labels, selected epoch, training history, retry flag |
| `liar_outputs/*.csv` | Result tables: all runs, seed means, ensembles, paired bootstrap tests, calibration, leakage audit, history reconstructions, speaker controls, evidence results, LIAR-PLUS replication, run audit |
| `liar_outputs/revision_results.json` | All revision analyses in one file |
| `liar_outputs/figures/*.png` | All figures |
| `requirements.txt` | Package versions |

## Data

The notebook downloads LIAR-PLUS at run time:

* v2 TSV files (statements, metadata, credit-history counts): `https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/master/dataset/tsv/{train2,val2,test2}.tsv`
* v1 TSV files of commit `42d9791` and `forbidden_words.txt`, used to realign the justifications

The justification column of `train2.tsv` and `test2.tsv` is misaligned with the statements (Section 3.5 of the dissertation; check in notebook Section 3.1). The evidence experiment therefore takes each justification from v1 by statement id and applies the v2 forbidden-word rule.

Known limitation: reading the v2 TSV files with the default pandas quote handling merges 8 rows with their neighbours, so 45 of the 12,836 statements are missing from the experiments (Section 3.2).

## Reproducing the results

1. Open `liar_benchmark_v4.ipynb` on Kaggle with a T4 GPU and internet enabled.
2. To avoid retraining, attach the `liar_outputs` folder of this repository (or the output of a committed Kaggle version) as an input. The restore cell copies every stored run whose labels match the current split, and the training cells skip finished runs; the notebook then finishes in about one hour.
3. A full run from scratch takes about 8 to 9 hours on a T4.

Seeds: 13, 42 and 2026 for transformers; 42 for the speaker-disjoint split (1 to 4 for its repetitions); 0 for bootstrap resampling and cross-validation.
