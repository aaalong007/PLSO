# PLSO | Forest aboveground biomass estimation

This repository provides a portable implementation of the main modeling workflow for *Forest Aboveground Biomass Estimation with LLM-Guided Sample Optimization*. It includes the six regional modeling groups, matched sampling controls, the PROSAIL lookup table generator and the dynamic LLM prompts. Feature selection is external to this release. For real data, groups A1, B and C require split-specific predictor lists.

**Data availability.** Field measurements, plot locations, identifiers, derived plot tables and original run logs are restricted and are excluded. The offline example generates synthetic observations. Its scores do not represent the paper's results. Reproducing numerical estimates requires authorized inputs in the original row order, the corresponding software and hardware configuration, and the original selection decisions. Live LLM responses can vary. This release does not include separate TabM/TabPFN benchmarks, transfer experiments or manuscript figure production.

## Run the offline example

Use Python 3.12 in a fresh virtual environment. From the repository root, on Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_pipeline.py
.\.venv\Scripts\python.exe run.py --demo --controls --out local/demo
.\.venv\Scripts\python.exe test_pipeline.py --check local/demo
```

On Linux, create a virtual environment with `python3.12 -m venv .venv`, activate it with `source .venv/bin/activate` and use `python` for the commands above and below. On Windows, use `.\.venv\Scripts\python.exe` for `python` below. Each run needs a new output directory.

After installation the demo requires no network, GPU, field data or API key. For A1, B and C, the demo uses fixed synthetic B1–B7 columns plus the water proxy to exercise the workflow. It uses 210 synthetic rows, a small simulated LUT, two folds per repeat, smaller forests, shorter searches and a deterministic menu stub. The stub takes the first proposed IDs to exercise the parser. **It does not query a language model.** The audit checks 39 group/model runs including five random sampling seeds, all evaluated on the same 42 synthetic holdout rows. The demo writes two complete synthetic prompt examples.

## Code map

| Component | Files |
| --- | --- |
| Preprocessing, split construction, training and evaluation | [run.py](run.py), [v4_core.py](v4_core.py) |
| PROSAIL simulation, response integration and water proxy | [rtm.py](rtm.py), [PROSAIL settings](config/PROSAIL.json), [response file manifest](config/OLI.json) |
| Policy generation, scoring and confirmation | [policy.py](policy.py), [selection_v14.py](selection_v14.py), [selection context](v13_selector_frozen.py) |
| LLM prompts, request settings and response validation | [PROMPTS.md](PROMPTS.md), [clients.py](clients.py) |
| Matched controls and L-SHADE | [controls.py](controls.py), [optimizer.py](optimizer.py) |
| Offline checks | [test_pipeline.py](test_pipeline.py) |

## Build the full lookup table

```bash
python rtm.py --download --fraction 40 --out local/lut40.npz
python rtm.py --fraction 33.3 --out local/lut33.npz
python rtm.py --fraction 50 --out local/lut50.npz
```

The first command downloads the seven Landsat 8 OLI spectral response curves from NWP SAF, checks their SHA-256 digests and caches them under `local/oli`. For offline use, supply the original files listed in [OLI.json](config/OLI.json) via `--responses PATH` and omit `--download`. The response files are not redistributed.

The default Sobol design uses 16,384 parameter combinations (seed 2021) with paired background settings. All three tables have 32,768 rows. The main 40% table contains 13,107 dark backgrounds. Band scales use 0.02 plus 0.05 times the median simulated reflectance of the original 16,384 rows. The water proxy is a weighted mean of LAI × equivalent water thickness × 10,000 in g/m² over the 32 closest spectra. The bundled [demo LUT](config/demo_lut.json) contains simulated values only and is used exclusively by the demo.

## Use authorized data

Use one UTF-8 CSV per region, one row per plot. Supply a numeric `AGB` column in Mg/ha, numeric predictors and an optional unique `plot_id` column that is discarded. All other columns enter the candidate pool. Remove identifiers, proxies for the target, precomputed water estimates and non-predictive metadata. Do not fit transformations on the full dataset. The enhanced groups require unit reflectance in [0,1] for `B1` through `B7` (aliases `b1_BAND` through `b7_BAND`). Preserve predictor and row order. Inputs must be finite, with sufficient AGB variation and coverage in each fold.

### Predictor lists for A1, B and C

Supply a local JSON file with ordered raw column names. The script appends the water proxy automatically. Baseline, A2 and A3 use the raw predictors directly.

For A1 alone, a file such as `{"outer":["B2","B5","NDVI"]}` is sufficient if these columns exist. For B or C, extend it with an `internal` array. The example below shows only the first of the 30 required entries.

```json
{
  "outer": ["B2", "B5", "NDVI"],
  "internal": [
    {"repeat": 0, "fold": 0, "features": ["B3", "NDVI"]}
  ]
}
```

Generate `outer` on the development rows only. Generate each internal list separately on its training rows using the same CSV row order and splits as `run.py`. Use `train_test_split(np.arange(len(df)), test_size=0.2, random_state=42)` and pass the first returned array to `run.splits(dev, 10)`. Each tuple contains training indices, validation indices, repeat (0–2) and fold (0–9). Never use holdout or validation labels to choose predictors. The script checks column names and split coverage. Correct training-only provenance is the responsibility of the list provider.

### Run the models

Use the default [Hubei environment](config/Hubei.txt) with CPU models. For Hunan, create a separate environment, install `python -m pip install -r config/Hunan.txt` and specify `--region Hunan`. The Hunan profile uses CUDA for XGBoost. `--cpu` overrides that backend and can change results. The study used Python 3.12.3 and 10 workers. The CLI defaults to one worker. Full searches are computationally expensive.

```bash
python run.py --data local/plots.csv --region Hubei --groups Baseline A1 --lut local/lut40.npz --feature-lists local/features.json --jobs 10 --out local/reference
```

The following commands **send aggregate feedback to a provider and can incur charges**. Read [PROMPTS.md](PROMPTS.md) first. Configure a trusted HTTPS endpoint and a secret via the process environment only. The second command is optional and illustrates a new sampling round.

```bash
python run.py --data local/plots.csv --region Hubei --lut local/lut40.npz --feature-lists local/features.json --groups Baseline A1 A2 A3 B C --controls --live --jobs 10 --out local/main
python run.py --data local/plots.csv --region Hubei --groups A2 --controls --live --run-id 2 --jobs 10 --out local/round2
```

Use run IDs 1–5 and distinct output folders for five separate A2 sampling rounds. The default ID is 1. Each invocation starts a new search. The run ID changes the matched random-search seed, not the holdout, learner seed or sampling replicates.

| Group | Inputs | Training sample rule | Model configuration |
| --- | --- | --- | --- |
| Baseline | Raw | All | Default |
| A1 | Supplied predictors + water proxy | All | Default |
| A2 | Raw | LLM-guided | Default |
| A3 | Raw | All | L-SHADE |
| B | Supplied predictors + water proxy | LLM-guided on enhanced inputs | Default |
| C | Same as B | Same as B | L-SHADE |

Run B and C together to share a selection. Enhanced groups read the corresponding column list for each split. Scaling and sample selection use only the training rows in each fold. A single seeded 80/20 split (42) reserves the regional holdout. Selection uses two shuffled 10-fold repetitions (42, 43) and a third for confirmation (44). Validation rows remain unchanged. L-SHADE maximizes mean validation R² across all 30 folds, using 1,530 evaluations per model and group. After development, the script evaluates all fitted models on the same holdout.

The A2 controls match retained counts. Direct random sampling uses seeds 42–46. Distance filtering uses farthest-first coverage. Random search evaluates 69 non-reference candidates, matching five warm starts, 16 coarse choices, 24 single-sample probes and 24 fine choices. Each search also evaluates a full-pool reference and confirms up to five finalists against a reference. Matching counts does not equate wall-clock time or API cost.

## Outputs and interpretation

- `metrics.csv` contains holdout R², RMSE, MAE and relative RMSE (100 × RMSE / mean observed AGB). `random_mean.csv` averages metrics over the five random samples when controls are enabled.
- `predictions.csv`, `split.json`, training selections, validation checkpoints and parameter traces are private run artifacts. They can contain measurements, row numbers or plot-level predictions. Keep them outside the public release.
- The command-line wrapper replaces the study's server-specific cache and job scheduling. Use new output folders and retain all generated files locally. The supplied scripts do not resume interrupted runs through the CLI.

The selection prompt follows the idea of [Optimization by PROmpting](https://arxiv.org/abs/2309.03409). Third-party software, sensor response files and model services retain their respective terms.
