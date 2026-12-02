# Predicting bird breeding outcomes with TabPFN-v2

Can a pretrained tabular model improve nest-level predictions when the test nests come from a site withheld from training? I compared TabPFN-v2 with regularized regression and random forests on 84 observed nests from two breeding seasons.

## Design

- **Spatial validation:** ten leave-one-group-out folds. Nests at the same named study site were kept together across years. Five nests on separate hills formed singleton groups. Group labels defined the test folds and were not model inputs.
- **Two prediction targets:** the probability that at least one young fledges (84 nests), and the expected fledgling count conditional on success (63 nests). Their product gives the expected count per observed breeding attempt.
- **Inputs:** year, first-egg date, four vegetation/productivity indicators (FVC, LAI, NDVI, NPP), nest type, habitat type, and concealment scored on the first nest check. The same held-out folds were used for all models. Preprocessing was fit within each training fold; model settings were fixed. The retrospective analysis did not verify prospective feature availability nest by nest.
- **Model:** TabPFN-v2 ran locally on CPU (package version 2.2.1), with four ensemble members for each task. The regularized models were logistic and ridge regression.

## Held-out results

These are pooled out-of-fold scores with the full feature set. Lower is better.

| Model | Nest success Brier score | Successful-nest count MAE | All-nest count MAE |
| --- | ---: | ---: | ---: |
| Regularized regression | 0.043 | 0.578 | 0.676 |
| Random forest | **0.015** | 0.485 | **0.465** |
| TabPFN-v2 | 0.019 | **0.470** | 0.476 |

The random forest had the lowest Brier score and all-nest count error. TabPFN-v2 had the lowest pooled successful-nest count error; with equal weight per spatial group, the forest had lower error on that target (0.384 versus 0.431 fledglings). In the TabPFN feature comparison, Brier scores were 0.191 with timing and remote-sensing inputs, 0.019 with the full set, and 0.013 with concealment alone. These scores measure prediction under spatial holdout; the feature comparison is observational.

## Files and local example

- `aggregate_metrics.csv`: saved study results for all model and feature configurations; no nest-level results.
- `run_analysis.py`: benchmark code adapted to accept a curated CSV with anonymous IDs and group labels instead of the original workbook.
- `synthetic_example.csv`: fabricated inputs for a workflow check, not study data.
- `checkpoint-sources.json`: original TabPFN checkpoint sources and SHA-256 hashes; no model weights are bundled.

For Python 3.12:

```sh
python -m pip install -r requirements.txt
python run_analysis.py --input synthetic_example.csv --out demo_baselines --models baseline regularized forest
```

To run TabPFN locally, install [PyTorch 2.7.1 for CPU](https://pytorch.org/get-started/previous-versions/) and `requirements-tabpfn.txt`. Obtain both checkpoints from their official sources separately, verify their hashes, then pass them via `--classifier-model` and `--regressor-model` with `--models tabpfn`. The analysis process disables network connections. It produces detailed predictions locally; keep real inputs and outputs out of Git.

TabPFN reference: [Hollmann et al., Nature (2025)](https://doi.org/10.1038/s41586-024-08328-6).
