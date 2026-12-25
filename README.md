# Predicting bird breeding outcomes with TabPFN-v2

**Research software and spatial holdout benchmark · Nuoyan Xu · v1.0.0**

**Archived release DOI:** [10.5281/zenodo.25619082](https://doi.org/10.5281/zenodo.25619082) · [GitHub release v1.0.0](https://github.com/AstraProfunda/tabpfn-breeding-outcomes/releases/tag/v1.0.0)

## Abstract

Small ecological datasets often contain observations from spatially clustered sites. This benchmark asks whether a pretrained tabular foundation model generalizes to nests at sites withheld from training. Using 84 observed nests across two breeding seasons and ten leave-one-spatial-group-out folds, I compared TabPFN-v2 with regularized logistic and ridge regression and random forests. A two-part prediction model estimates nest success (at least one fledgling) and fledgling count conditional on success; their product gives expected fledgling count per breeding attempt. On the full feature set, random forests had the lowest pooled Brier score (0.015) and all-nest count mean absolute error (0.465 fledglings). TabPFN-v2 had the lowest pooled count error for successful nests (0.470 fledglings), but random forests performed better when each spatial group received equal weight (0.384 versus 0.431). For TabPFN-v2, the concealment-only feature set had the lowest success-prediction Brier score but higher conditional count error than the full feature set. The benchmark illustrates why a tabular foundation model should be tested against strong conventional baselines and evaluated at the spatial group level rather than by randomly splitting individual observations.

**Keywords:** tabular foundation models · TabPFN · computational ecology · spatial cross-validation · small-sample prediction · breeding outcomes

## Design

- **Spatial validation:** ten leave-one-group-out folds. Nests at the same named study site were kept together across years. Five nests on separate hills formed singleton groups. Group labels defined the test folds and were not model inputs.
- **Two prediction targets:** the probability that at least one young fledges (84 nests), and the expected fledgling count conditional on success (63 nests). Their product gives the expected count per observed breeding attempt.
- **Inputs:** year, first-egg date, four vegetation/productivity indicators (FVC, LAI, NDVI, NPP), nest type, habitat type, and concealment scored on the first nest check. The same held-out folds were used for all models. Preprocessing was fit within each training fold; model settings were fixed.
- **Models:** TabPFN-v2 ran locally on CPU (package version 2.2.1), with four ensemble members per task. The regularized models were logistic and ridge regression; random forests used 500 trees and a minimum leaf size of three.
- **Evaluation:** Brier score measures probability prediction error. Count mean absolute error (MAE) is measured in fledglings. Pooled scores weight nests equally; group-weighted conditional MAE gives equal weight to groups containing at least one successful nest. The retrospective analysis did not verify prospective predictor availability nest by nest. Feature comparisons are observational.

## Held-out results

![Four panels comparing regularized regression, random forest and TabPFN-v2 on pooled and group-weighted prediction errors](figures/spatial-holdout.svg)

| Model | Nest success Brier score | Successful-nest count MAE | All-nest count MAE | Group-weighted successful-nest MAE |
| --- | ---: | ---: | ---: | ---: |
| Regularized regression | 0.043 | 0.578 | 0.676 | 0.480 |
| Random forest | **0.015** | 0.485 | **0.465** | **0.384** |
| TabPFN-v2 | 0.019 | **0.470** | 0.476 | 0.431 |

The model ranking depends on the target and weighting scheme. In particular, TabPFN's small pooled advantage for count prediction among successful nests did not persist under equal spatial-group weighting.

![TabPFN-v2 Brier scores and conditional count errors across four feature sets](figures/tabpfn-feature-comparison.svg)

For TabPFN-v2, success-prediction Brier scores were 0.191 with the environmental and timing inputs, 0.019 with the full feature set, and 0.013 with concealment alone. The concealment-only model, however, had a larger conditional count MAE than the full model (0.783 versus 0.470 fledglings). These are distinct prediction targets.

## Reproducible workflow

| File | Purpose |
| --- | --- |
| [aggregate_metrics.csv](aggregate_metrics.csv) | Saved, aggregated study results across model and feature configurations |
| [run_analysis.py](run_analysis.py) | Spatial holdout benchmark adapted to accept a curated local CSV with anonymous IDs and group labels |
| [synthetic_example.csv](synthetic_example.csv) | Fabricated data for a workflow check |
| [checkpoint-sources.json](checkpoint-sources.json) | Official TabPFN checkpoint sources and SHA-256 reference values |
| [plot_results.py](plot_results.py) | Rebuild the figures from the aggregate CSV |
| [CITATION.cff](CITATION.cff) | Machine-readable citation metadata |

For Python 3.12:

```sh
python -m pip install -r requirements.txt
python run_analysis.py --input synthetic_example.csv --out demo_baselines --models baseline regularized forest
```

Rebuild the documentation figures from the public aggregate table:

```sh
python -m pip install -r requirements-figures.txt
python plot_results.py
```

To run TabPFN locally, install [PyTorch 2.7.1 for CPU](https://pytorch.org/get-started/previous-versions/) and `requirements-tabpfn.txt`. Obtain both checkpoints from their official sources separately, verify their hashes against the manifest, then pass them via `--classifier-model` and `--regressor-model` with `--models tabpfn`. No model weights are bundled; the analysis process disables network connections.

## Data availability

The public repository contains analysis scripts, saved aggregate metrics and a fabricated example dataset. Original nest-level observations, site names and coordinates are not included. The synthetic example checks the workflow; it does not reproduce the empirical scores. Keep real inputs and detailed predictions out of Git. The figures show descriptive point estimates from the saved aggregate table.

## Citation and reuse

If you use this research software or benchmark, please cite it using the [citation metadata](CITATION.cff) and specify the version used.

Xu, N. (2026). *Spatial holdout benchmark for predicting bird breeding outcomes with TabPFN-v2* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25619082

The code is released under the [MIT License](LICENSE). Documentation, figures and published aggregate tables are licensed under [CC BY 4.0](LICENSE-DOCS.md). No license is granted for unpublished observations or third-party model weights.

TabPFN reference: [Hollmann et al., Nature (2025)](https://doi.org/10.1038/s41586-024-08328-6).
