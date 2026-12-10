# Forecasting seasonal influenza HA with graph neural networks

Given the Nextstrain HA phylogeny available on April 1 of year *t*, this code forecasts the HA1+HA2 amino-acid
genotype composition of the next season (*t*+1) for H3N2 and H1N1pdm. Forecasts reweight the genotypes observed in
season *t* and are scored by the Wasserstein (earth mover's) distance to the observed next-season population, with
Hamming distance between sequences, in amino acids (AA).

The model is a regression on per-genotype features plus a residual graph neural network that passes messages over
the mutation tree. The paper describes the model and the evaluation. Working notes with every table, ablation and
caveat are in [`docs/NOTES.md`](docs/NOTES.md).

## Results

Mean test distance over 10 season pairs (both subtypes, targets 2022–2026); lower is better.

| Model | Test (AA) |
|---|---|
| **Regression + GNN (3 layers)** | **7.43** |
| Regression alone | 7.77 |
| Naive (next season = current frequencies) | 8.62 |
| Oracle bound (best possible reweighting) | 3.52 |

## Setup

Requirements: Python ≥ 3.9 with `numpy`, `scipy`, `pandas`, `torch` and `biopython`. No GPU is needed.

```bash
git clone https://github.com/tomale04/GNN_Influenza.git && cd GNN_Influenza
pip install numpy scipy pandas torch biopython
```

## Reproducing the results

**1. Get the data.** The raw Nextstrain trees (about 200 MB) are not in the repository; download them from the public
Nextstrain S3 bucket. The processed mutation trees are already in `data/mutation_trees/`.

```bash
python3 -I scripts/download_trees.py data/nextstrain_trees
```

To rebuild the mutation trees from the raw trees (optional):

```bash
python3 -I scripts/build_mutation_trees.py data/nextstrain_trees data/mutation_trees
```

**2. Baselines** (naive, uniform, oracle bound; seconds):

```bash
python3 scripts/run_baselines.py                 # -> results/baselines.csv
```

**3. Headline model** (regression + 3-layer GNN; roughly 3 hours on 2 CPU cores):

```bash
cd scripts
python3 -m hist.pipeline nodereg 3               # -> results/hist_kval6_w1ce/nodereg_gnn3.csv
```

The committed result, `results/hist_kval6_w1ce/nodereg_gnn34.csv`, comes from `nodereg 3 4`, which runs the 3- and
4-layer GNNs together (about 4 hours).

The command prints one line per test year and then the mean test distance for the regression alone and for
regression + GNN. The CSV has one row per model and test pair; the `_log.json` next to it records what was selected
on validation.

General form: `python3 -m hist.pipeline FAMILY [K ...]`

- `FAMILY` is the regression: `naive`, `lbi`, `mom`, `mlr_mom`, `nodereg` or `full`.
- Each `K` adds a GNN with that many message-passing layers on top (`0` = no message passing). Without `K`, only the regression is run.

## Options

Set these as environment variables in front of the command.

| Variable | Default | Meaning |
|---|---|---|
| `LOSS` | `w1ce` | Training loss: `w1ce` (Wasserstein + cross-entropy), `ce` (cross-entropy only) or `w1` (Wasserstein only). `ce` writes to `results/hist_kval6/`. |
| `SUBTYPES` | both | `h3n2` or `h1n1pdm` to train and test on one subtype. |
| `MSG_DIRECTION` | `both` | `down` (parent→child messages only) or `up` (child→parent only). |
| `NODE_MODE` | `all` | GNN node inputs: `all` 17, `node8`, `base12` or `struct`. |
| `SEED0` | `0` | First seed of the 5-model ensemble. |
| `OUT_DIR` | — | Write results to this folder instead of the default. |

Example, the earlier cross-entropy model with 4 layers (about 10 minutes):

```bash
LOSS=ce python3 -m hist.pipeline nodereg 4       # -> results/hist_kval6/nodereg_gnn4.csv  (7.81 AA)
```

## Ablations and comparisons

These were run with several seed sets per variant; results are in `results/` and discussed in `docs/NOTES.md` §4.2–4.3.

```bash
cd scripts
# Input-feature and linear-layer ablations (cross-entropy model, 4 layers)
python3 -m hist.ablation --workers 16            # all variants; add --only NAME or NAME@s5 for one variant / seed set
python3 -m hist.ablation_report                  # -> results/ablation/summary.csv

# Loss, depth and message direction: one test year per run, then the summary
LOSS=w1ce python3 -m hist.loss_layers run 2026 --Ks 3 4 --workers 10
python3 -m hist.loss_layers report               # -> results/loss_layers/summary.csv
```

Each `hist.loss_layers run` covers one test year (2022–2026) for one loss; run all five before `report`.

## Layout

```
data/mutation_trees/     HA1+HA2 amino-acid mutation trees per subtype and year, references
data/annotations/        epitope and antigenic site lists
data/nextstrain_trees/   raw Nextstrain trees (downloaded in step 1, not in git)
scripts/
  download_trees.py, build_mutation_trees.py   data pipeline
  forecast_framework.py    task definition, Wasserstein distance, training targets
  hist/pipeline.py         regressions + residual GNN: training, selection, test
  hist/views.py            tree views at a forecast date, node and edge features
  models/gnn.py            GNN architecture
  hist/ablation*.py, hist/loss_layers.py       ablation and comparison drivers
  run_*.py, compare_*.py   earlier experiments
results/                   per-pair CSVs and selection logs for every experiment
docs/NOTES.md              detailed notes
v0/                        earlier contents of this repository, kept as-is
```
