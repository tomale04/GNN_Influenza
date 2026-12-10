# Detailed notes: data, protocol, models, results and ablations

Goal: given the Nextstrain HA phylogeny available on April 1 of year *t*, forecast the HA1+HA2 amino-acid
genotype composition of the next season (*t+1*), in the spirit of Huddleston et al. (2020, eLife 9:e60067).
Forecasts only reweight genotypes observed in season *t* (no mutation forecasting) and are scored by the
1-Wasserstein (earth mover's) distance with Hamming ground distance, in amino acids (AA).

**Status:** framework, baselines, regressions and a residual GNN are in place. The best model so far is a
node-feature regression plus a blended, tree-message-passing GNN, both trained with a mixed Wasserstein + cross-entropy loss
(7.43 AA vs 8.62 for the naive baseline; see Results).
The GNN's improvement over the regression alone (−0.34 AA) is not statistically resolvable on the 10 test pairs.

---

## 1. Data

### 1.1 Nextstrain trees (`data/nextstrain_trees/`)
- Seasonal-flu HA 12y builds for **H3N2** and **H1N1pdm**, snapshot as of **April 1, 2019–2026** (16 trees).
- Source: the public, versioned S3 bucket `nextstrain-data` (backs data.nextstrain.org). For each year,
  the latest version uploaded on or before April 1 23:59 UTC; `manifest.json` records S3 version IDs, URLs and sha256.
- Pre-2019 snapshots aren't publicly available: S3 versioning starts in May 2018, the Wayback Machine never captured the
  data JSONs, and the other candidate buckets are private.
- Script: `scripts/download_trees.py`.

### 1.2 Root sequences and coordinates
- The root sequence comes from the `*_root-sequence.json` sidecar or the embedded `root_sequence`.
- **2020 repair:** no root-sequence existed on S3 at build time. The stale 2019-08 version was repaired from the tree
  itself: the from-state of the first mutation at each site on every root-to-tip path gives the root state.
  This took 9 nucleotide fixes for H3N2 and 1 for H1N1pdm, with no conflicts.
- Every tree validates with 0 from-state mismatches for every nucleotide and AA mutation.
- HA1/HA2 AA coordinates are identical across all years (H3N2 329/221 aa, H1N1pdm 327/222 aa).
  The common per-subtype reference is the 2024–2026 build reference: `data/mutation_trees/references/`.

### 1.3 Mutation trees (`data/mutation_trees/<subtype>/<year>.json`; `scripts/build_mutation_trees.py`)
- **Nodes** are HA1+HA2 protein genotypes; **edges** carry ≥1 HA1/HA2 AA mutation.
- Nextstrain edges with no HA1/HA2 AA mutation are collapsed: synonymous changes, signal-peptide changes and
  mutations to/from gap (`-`) or `X` are ignored.
- Each node stores its full HA1/HA2 sequence, its mutations from the reference, all of its leaves, and `n_recent`.
  `n_recent` counts leaves collected from Oct 1 of the previous year to the snapshot (the current season).
- Leaf dates come from Nextstrain: the explicit `date` string for 2019 (auspice v1), otherwise `num_date`.

### 1.4 Annotations (`data/annotations/sites.json`)
- Epitope sites, from github.com/nextstrain/seasonal-flu `config/distance_maps`:
  - H3N2: Luksza & Lässig (2014), 49 HA1 sites.
  - H3N2: Koel et al. (2013), 7 sites.
  - H1N1pdm: Caton (1982) antigenic sites, 50 HA1 sites.

---

## 2. Forecasting task and evaluation (`scripts/forecast_framework.py`)

- **Season *t*:** samples collected Oct 1 (*t*−1) to Apr 1 (*t*). The current population is the set of genotypes with
  `n_recent > 0` in tree *t*, with frequency x ∝ `n_recent`.
- **Forecast:** a weight for each season-*t* genotype. Truth is the season-(*t*+1) genotype frequencies from tree *t*+1.
- **Metric:** exact 1-Wasserstein distance (linear program, SciPy HiGHS), with Hamming distance over HA1+HA2 AA as the ground distance.
- **Training surrogate:** map each season-(*t*+1) sample to its nearest season-*t* genotype(s) by Hamming distance,
  splitting ties equally. This gives target weights y. Predicting y exactly attains the Wasserstein lower bound (the "oracle bound").
- **Training loss** (`LOSS`, default `w1ce`): W1 / 8 + 0.25 · CE, averaged over season pairs.
  - CE is the multinomial cross-entropy −Σ y log p against the targets y.
  - W1 is a differentiable Sinkhorn approximation (ε = 0.5, 60 iterations) of the evaluation metric itself:
    the Wasserstein distance between the forecast and the season-(*t*+1) frequencies, with Hamming ground distance.
  - `LOSS=ce` is the original cross-entropy-only loss; `LOSS=w1` is Wasserstein only. See §4.3 for the comparison.
- **Model form** (Huddleston 2020, Eq. 1): p_v ∝ b_v · exp(f_v), where b is the current frequency x (or a time-discounted share)
  and f is a learned fitness.
- **Test set:** 10 pairs, **H3N2 and H1N1pdm, season *t* → *t*+1 for targets 2022–2026**, always from the actual
  April-1 snapshots (tree *t* → tree *t*+1). Every result below is on these same 10 pairs.
- **Significance:** paired bootstrap (10,000 resamples) over the test pairs.

### 2.1 Training and validation data: historical within-tree pairs (`scripts/hist/`)
For the test pair with target *T*, everything is built from tree *T*−1 (the latest available) only:
- **Historical views** (`hist/views.py`): tree *T*−1 pruned to leaves collected on or before Apr 1 of an origin year *o* ≤ *T*−2.
  - The future season (*o*+1) comes from the same tree's own leaves.
  - LBI is recomputed on the pruned time tree (`scripts/lbi.py`, augur algorithm, τ = 0.5, window = 0.5).
    It reproduces Nextstrain's stored LBI exactly for the 2023–2026 builds; Nextstrain used different settings for 2019–2022.
  - An origin is used only if seasons *o*−1, *o* and *o*+1 each have ≥30 leaves.
  - This gives 17–20 training views per fold across both subtypes.
- **Validation:** the 6 most recent historical origins, each scored by a fit on views with earlier origins only.
- **Leakage:** no input to any view postdates its cutoff. Residual leakage in historical views is limited to tree *T*−1's
  topology, internal-node genotypes and dates, which were inferred with later tips. Test pairs are unaffected.
- Snapshot views reproduce the original pipeline exactly (pairs, targets, features); this was checked in code.

---

## 3. Models

### 3.1 Baselines and regressions (`scripts/hist/pipeline.py`; snapshot-protocol versions in `scripts/run_regression.py`)
All regressions use p ∝ b · exp(θᵀz):
- They're fit by L-BFGS on the convex cross-entropy with an anisotropic L2 penalty: λ_allele on the allele block, λ_feat on dense features.
- They're pooled across subtypes: dense coefficients are shared, allele coefficients are subtype-specific.
- Hyperparameters are chosen per test target by mean validation Wasserstein distance. The forecasts of the top 5 configurations are averaged
  (selection protocol adapted from `mlr_mom_K.pdf`).

| Name | Features z |
|---|---|
| naive | none: p = current frequency |
| lbi | LBI (two variants, see §3.2) |
| mom | momentum: log π(τ_fast) − log π(τ_slow), centred |
| mlr_mom | allele one-hot (site-alleles with frequency ≥ 0.005) + momentum |
| **nodereg** | **12 base node features (listed below) + momentum (1 column) + LBI (`lbi_leaf`, `lbi_top`)** |
| full | nodereg + allele one-hot |

π(τ) is the exponentially discounted genotype share over a 5-year lookback. The grid covers (τ_fast, τ_slow) and the base b ∈ {x, π(τ_fast)}.

**The 12 base node features** are features 1–12 of the GNN node-feature table in §3.2, computed for each genotype being forecast.
Windows are relative to the origin: W0 = Oct 1 (*o*−1) to the cutoff (current season), W1 = the previous Apr–Sep, W2 = the previous Oct–Mar.

| Feature | Meaning |
|---|---|
| `freq_W0`, `freq_W1`, `freq_W2` | the genotype's share of all samples in each window |
| `logc_W0`, `logc_W1`, `logc_W2` | log(1 + the genotype's sample count) in each window |
| `has_leaves` | the genotype has ≥1 sampled leaf |
| `yrs_since_first`, `yrs_since_last` | years from its first / latest sample to the cutoff |
| `rel_depth` | (# AA mutations from the reference − frequency-weighted mean over current genotypes) / 10 |
| `is_candidate` | the genotype has current-season samples |
| `is_root` | the genotype is the tree's root |

In the regression these are evaluated only on the genotypes being forecast. For those genotypes, `has_leaves` and
`is_candidate` are always 1 and `is_root` is almost always 0. Because a constant shift cancels in the softmax, these three
columns have no effect in the regression. They exist because the GNN uses the same feature set on all nodes, including
ancestral and unsampled genotypes, where they do vary. In effect, nodereg has 9 informative base features plus momentum and the two LBI columns.

### 3.2 GNN (`scripts/models/gnn.py`, features in `scripts/hist/views.py`)

**Graph.** The mutation tree (pruned view) at the origin. All nodes are included, including ancestral genotypes and genotypes
with no current samples. Each parent→child edge is used in both directions, with separate weights.

**Node features (17 computed, standardised with training statistics).** Windows are relative to the origin:
W0 = Oct 1 (*o*−1) to the cutoff (current season), W1 = the previous Apr–Sep, W2 = the previous Oct–Mar.

The GNN uses all 17. `NODE_MODE=node8` (freq, logc, LBI) matches it on validation but is worse on test (§4.2), so it isn't the default.

| # | Feature | Description |
|---|---|---|
| 1–3 | `freq_W0/W1/W2` | node's own leaf count in the window ÷ window total |
| 4–6 | `logc_W0/W1/W2` | log(1 + own leaf count) in the window |
| 7 | `has_leaves` | node has ≥1 sampled leaf |
| 8–9 | `yrs_since_first/last` | years from the node's first/last sample to the cutoff |
| 10 | `rel_depth` | (# AA mutations from reference − frequency-weighted mean over current genotypes) / 10 |
| 11 | `is_candidate` | has current-season samples (receives a forecast) |
| 12 | `is_root` | root indicator |
| 13–14 | `mom_0.25_1`, `mom_0.5_2` | momentum: log-ratio of discounted shares at (fast, slow) = (0.25, 1) and (0.5, 2) years |
| 15 | `lbi_leaf` | mean LBI over the node's current-season (else all) leaves; z-scored over current genotypes |
| 16 | `lbi_top` | LBI of the Nextstrain node where the genotype arises; z-scored |
| 17 | `has_lookback` | node has samples in the 5-year lookback |

Node features are node-local by design. Clade-level information must come from message passing.

**Edge features.** Each AA mutation on an edge is described by 15 features:

| Group | Features |
|---|---|
| Location | in HA1; at an epitope site (Luksza for H3N2, Caton for H1N1pdm); at a Koel site (H3N2) |
| Chemistry | BLOSUM62 / 4; Δ Kyte–Doolittle hydropathy / 4.5; Δ charge; Δ side-chain volume / 100 |
| Tree context | reversion (new residue already seen at that site on the lineage); log(# other edges with the identical mutation) (homoplasy) |
| Population context | frequency of the new residue and of the old residue at the site in W0, W1 and W2 (6 features) |

Each mutation goes through a 2-layer MLP. Edge embedding = Σ over the edge's mutations + a linear term in log(1 + # mutations).
A learned position/amino-acid embedding variant was also tested; see Results.

**Architecture** (basic edge-conditioned message passing):
```
h0          = MLP(node features)                                   hidden size 16
K = 3 layers:
  m_down(v) = MLP_down,k([h_parent(v), e_edge])                    message from the parent
  m_up(v)   = Σ_children c MLP_up,k([h_c, e_edge])                 messages from the children
  h        <- LayerNorm(h + MLP_k([h, m_down, m_up]))
fitness g_v = MLP_out(h_v)                    last layer zero-initialised
```
- K = 0 is the ablation with no message passing (a per-node MLP on the same features). K = 3 is the default (§4.3).
- `MSG_DIRECTION=down|up` keeps only the parent→child or only the child→parent messages (§4.3).
- All MLPs are 2-layer with GELU and dropout 0.2. Replacing them with linear layers doesn't hurt validation, but linear
  message passing loses on one test pair (§4.2), so the MLPs are kept.

**Residual + blend.** The GNN is stacked on the regression rather than replacing it:
```
p_reg   = averaged forecast of the regression's top-5 configs (fixed while the GNN trains)
p_gnn,v ∝ p_reg,v · exp(g_v)                  g_v = 0 at init  ->  p_gnn = p_reg at epoch 0
p       = (1 − w) · p_reg + w · p_gnn
```
- **g is not a free parameter.** g_v is the GNN's output for genotype v, i.e. g_v = MLP_out(h_v) above: a function of
  the tree, the node and edge features, and the GNN's learned weights θ. Training learns θ, not a separate value per
  genotype, so the same weights produce g for every genotype in every tree, including test trees.
- **Why exp(g) multiplies p_reg.** Since p_reg,v ∝ b_v · exp(θ_regᵀ z_v), we get p_reg,v · exp(g_v) ∝ b_v · exp(θ_regᵀ z_v + g_v).
  This is the same Malthusian growth model as the regression, on the same base measure b, with total fitness =
  regression fitness + GNN correction g. In log space, g is an additive residual on the regression's log-probabilities.
  exp(·) keeps the forecast positive and normalisable without constraints, and exp(g_v) reads as the fold change in
  genotype v's predicted share relative to the regression. Strictly, p_reg averages 5 configurations, so the identity
  holds per configuration rather than exactly for the average.
- **Why build on the regression instead of p ∝ x · exp(g).** The plain GNNs (§4.4), which started from naive frequencies, never
  clearly beat naive: they had to relearn by early-stopped SGD what the convex, regularised regression already captures.
  Stacking the GNN on the regression leaves it only the residual signal, and g = 0 / epoch 0 recovers the regression exactly.
- **Known limitations of this stacking:**
  - It's two-stage. The regression is fit first and frozen; a joint fit of θ_reg and the GNN could do better.
  - Offsets on training pairs are in-sample: p_reg was fit on those same pairs, so the residuals the GNN trains on are
    smaller than those it meets on validation and test. Cross-fitting the offsets would fix this.
- Only the GNN's weights θ are trained here. The regression's coefficients are fit beforehand and held fixed, and p_reg
  enters only as an offset. The blend weight w and the epoch count are not trained by gradient descent; they're chosen
  on validation (see Selection below).
- Training: AdamW (lr 1e-3, weight decay 1e-2), full batch over all training views, with the mixed W1 + CE loss of §2.
  The regression is fit by cross-entropy first, then refined with the same mixed loss (50 L-BFGS iterations).
  Each season pair is weighted equally. The model is an ensemble of 5 seeds, averaging g.
- Selection: (epoch e ∈ {0, 10, …, 150}, w ∈ {0, 0.1, …, 1}) minimises mean validation Wasserstein distance over all validation pairs.
  Ties go to the smaller w. Because e = 0 or w = 0 recovers the regression, the selection can always fall back to it.

---

## 4. Results (10 test pairs, both subtypes, targets 2022–2026; AA)

### 4.1 Current protocol (historical within-tree training/validation; `results/hist_kval6/`, `results/loss_layers/`)

The first two rows use the default mixed W1 + CE loss; every other row is the original cross-entropy loss.

| Model | Mean | H3N2 | H1N1pdm | vs naive (95% CI) | Wins vs naive |
|---|---|---|---|---|---|
| **nodereg + GNN (K=3), blended, W1 + CE loss** | **7.43** | 8.03 | 6.83 | **−1.19 [−2.17, −0.41]** | 8/10 |
| nodereg, W1 + CE loss | 7.77 | 7.68 | 7.86 | −0.85 [−1.44, −0.28] | 8/10 |
| nodereg + GNN (K=4), blended | 7.81 | 8.07 | 7.56 | −0.80 [−1.33, −0.30] | 7/10 |
| nodereg + GNN (K=0), blended | 7.87 | 8.04 | 7.69 | −0.75 [−1.37, −0.19] | 7/10 |
| full + GNN (K=4), blended | 7.88 | 7.97 | 7.78 | −0.74 [−1.17, −0.31] | 7/10 |
| nodereg | 7.95 | 8.04 | 7.86 | −0.67 [−1.13, −0.20] | 8/10 |
| full + GNN (K=0), blended | 7.95 | 8.05 | 7.85 | −0.67 [−1.34, −0.11] | 7/10 |
| full | 8.02 | 8.05 | 7.98 | −0.60 [−1.12, −0.12] | 7/10 |
| lbi | 8.22 | 8.05 | 8.39 | −0.40 [−0.64, −0.16] | 8/10 |
| mom | 8.49 | 8.33 | 8.65 | −0.13 [−0.41, +0.23] | 7/10 |
| mlr_mom | 8.59 | 8.30 | 8.87 | −0.03 [−0.34, +0.31] | 6/10 |
| naive | 8.62 | 8.58 | 8.66 | — | — |
| oracle bound (best possible reweighting) | 3.52 | | | | |

**What the GNN adds over its regression (paired):**
- nodereg + K=3, W1 + CE loss: −0.34 [−1.30, +0.57], wins/losses 6/4.
- nodereg + K=4: −0.14 [−0.69, +0.42], wins/losses 4/4.
- nodereg + K=0: −0.09 [−0.29, +0.05], 5/5.
- With message passing, validation distance improves by 0.5–0.9 AA over the regression in 4 of 5 folds; without it, by at most 0.15.
  So the tree carries signal on validation, but on test the K=4 gains are high-variance: large wins in the 2025–2026 folds, losses in the 2023–2024 folds.
- The selected epoch is at or near the 150-epoch ceiling in most folds, so the training-length limit is binding.

**Do the regressors help as GNN node inputs?** (`scripts/hist/compare_node_ablation.py`, `scripts/hist/perm_importance.py`)

| GNN node inputs | Val EMD (50 val pairs, w=1 @ 150 epochs) | vs all 17 | GNN vs regression on val | Test |
|---|---|---|---|---|
| all 17 | 5.64 | — | −0.45 [−0.78, −0.13], better in 36/50 | 7.81 |
| 12 basic (no momentum/LBI) | 5.78 | +0.14 [−0.03, +0.34] | −0.31 [−0.63, +0.00] | 7.80 |
| structure only (3 flags) | 5.93 | **+0.30 [+0.11, +0.50]** | −0.15 [−0.40, +0.10] | 8.15 |

- Removing all regressors from the GNN's inputs significantly hurts validation, even though the regression is the offset.
- Permutation importance: current-season abundance (`logc_W0`, `freq_W0`) matters most (the only intervals excluding 0),
  followed by `lbi_top`, `has_leaves` and recency. Momentum contributes about 0.

### 4.2 GNN ablations: which inputs are needed, and can the MLPs be linear? (`scripts/hist/ablation.py`, `results/ablation/`)

**Setup.** Every variant is the headline model (nodereg offset + K=4 residual GNN, blended) with one change, run
through the unchanged selection protocol. The regression offset is fixed: its top-5 configs come from
`results/hist_kval6/nodereg_gnn4_log.json`, so node-feature ablations remove a feature from the **GNN's** inputs only.
Base reproduces the published run exactly (test 7.814).

**Seeds and metrics.**
- Group-level variants were run with 3–5 seed sets (5-model ensembles with seeds 0–4, 5–9, …). Results are averaged per pair and compared with the 5-replicate base mean.
- Seed-replicate noise for one 5-seed ensemble is about ±0.05 AA on validation.
- **Primary metric:** validation EMD of the GNN forecast (w = 1) after 150 epochs, on 50 validation pairs, paired with base. This is a fixed operating point with no selection.
  - 95% CIs come from a cluster bootstrap over the 19 (subtype, origin) clusters, because folds share validation seasons.
- **"Δ val selected"** uses each fold's own (e\*, w\*).
- **Test** is the 10 actual pairs. Test differences are dominated by one unstable pair (h1n1pdm 2025→2026, which ranges over 8–14.6 AA across seeds and variants).

Δ = variant − base; positive = worse. Base: val 5.69, regression alone 6.08, test 7.83.

| Variant | Seeds | Val w=1@150 | Δ val [95% CI] | Δ val selected | Test | Δ test |
|---|---|---|---|---|---|---|
| **Message passing / edges** | | | | | | |
| K0 (no message passing) | 3 | 6.06 | +0.37 [−0.03, +0.88] | +0.46 [+0.14, +0.88] | 7.90 | +0.07 |
| edge-none (edge embedding = 0) | 3 | 5.91 | **+0.22 [+0.03, +0.40]** | +0.26 [+0.12, +0.42] | 8.26 | +0.43 |
| mut-all (edges = mutation count only) | 3 | 5.79 | +0.10 [−0.06, +0.26] | +0.12 [−0.02, +0.26] | 7.91 | +0.08 |
| **Mutation (edge) features, drop group** | | | | | | |
| − location (HA1, epitope, Koel) | 3 | 5.81 | **+0.12 [+0.00, +0.23]** | +0.10 [+0.01, +0.20] | 7.96 | +0.13 |
| − chemistry (BLOSUM, ΔKD, Δcharge, Δvolume) | 3 | 5.74 | +0.05 [−0.03, +0.18] | +0.06 [−0.01, +0.15] | 7.93 | +0.10 |
| − tree context (reversion, homoplasy) | 3 | 5.76 | +0.07 [−0.04, +0.20] | +0.04 [−0.05, +0.14] | 7.61 | −0.22 |
| − population context (6 residue freqs) | 3 | 5.72 | +0.03 [−0.06, +0.14] | +0.02 [−0.04, +0.11] | 7.81 | −0.02 |
| keep location only (3 of 15) | 5 | 5.76 | +0.07 [−0.08, +0.26] | +0.08 [−0.03, +0.22] | 7.77 | −0.06 |
| **Node features, drop group** | | | | | | |
| − LBI (lbi_leaf, lbi_top) | 3 | 5.83 | **+0.14 [+0.05, +0.25]** | +0.08 [+0.02, +0.16] | 7.96 | +0.13 |
| − freq (W0–W2) | 3 | 5.72 | +0.03 [−0.02, +0.09] | +0.02 [−0.02, +0.07] | 7.60 | −0.23 |
| − logc (W0–W2) | 3 | 5.70 | +0.01 [−0.04, +0.05] | +0.02 [+0.00, +0.05] | 7.78 | −0.05 |
| − flags (is_candidate, is_root) | 3 | 5.72 | +0.03 [−0.04, +0.11] | +0.03 [−0.03, +0.09] | 7.61 | −0.22 |
| − momentum (2) | 3 | 5.70 | +0.01 [−0.05, +0.08] | +0.00 [−0.04, +0.06] | 7.66 | −0.17 |
| − recency (has_leaves, yrs_first/last, has_lookback) | 3 | 5.68 | −0.01 [−0.08, +0.07] | +0.01 [−0.05, +0.07] | 7.77 | −0.06 |
| − depth (rel_depth) | 3 | 5.69 | −0.01 [−0.05, +0.05] | +0.00 [−0.03, +0.04] | 7.81 | −0.02 |
| keep 8 (freq, logc, LBI) | 5 | 5.68 | −0.01 [−0.07, +0.06] | −0.03 [−0.09, +0.04] | 7.92 | +0.10 |
| keep 4 (freq_W0, logc_W0, lbi_leaf, lbi_top) | 5 | 5.66 | −0.03 [−0.16, +0.08] | −0.01 [−0.13, +0.08] | 7.95 | +0.12 |
| keep 8 node + location-only edges | 5 | 5.74 | +0.05 [−0.13, +0.26] | +0.06 [−0.09, +0.22] | 7.94 | +0.11 |
| **MLP → single linear layer** | | | | | | |
| mutation encoder | 3 | 5.76 | +0.07 [−0.08, +0.23] | +0.07 [−0.03, +0.18] | 7.54 | −0.29 |
| node encoder | 3 | 5.66 | −0.03 [−0.19, +0.14] | −0.00 [−0.11, +0.12] | 7.61 | −0.22 |
| readout | 3 | 5.68 | −0.01 [−0.05, +0.04] | −0.00 [−0.05, +0.04] | 7.69 | −0.14 |
| down messages | 3 | 5.66 | −0.03 [−0.11, +0.05] | +0.01 [−0.05, +0.08] | 7.66 | −0.17 |
| up messages | 5 | 5.66 | −0.03 [−0.09, +0.03] | −0.03 [−0.09, +0.02] | 7.93 | +0.10 |
| update | 5 | 5.62 | −0.07 [−0.16, +0.01] | −0.06 [−0.11, −0.00] | 8.02 | +0.19 |
| both encoders | 3 | 5.72 | +0.03 [−0.13, +0.17] | +0.03 [−0.05, +0.13] | 7.36 | −0.47 |
| all message passing (down, up, update) | 5 | 5.59 | −0.10 [−0.25, +0.04] | −0.09 [−0.19, +0.02] | 8.22 | +0.39 [+0.07, +0.87] |
| all except mutation encoder | 5 | 5.68 | −0.01 [−0.22, +0.20] | −0.00 [−0.13, +0.11] | 8.08 | +0.26 |
| **all six (fully linear, 8.1k vs 12.2k params)** | 5 | 5.68 | −0.01 [−0.25, +0.21] | +0.02 [−0.10, +0.13] | 7.98 | +0.16 |
| keep 8 node + location edges + all linear | 5 | 5.58 | −0.11 [−0.33, +0.09] | −0.07 [−0.25, +0.12] | 8.11 | +0.28 |

Single-feature drops (1 seed set each; CIs exclude seed noise of about ±0.05) that hurt validation:
- `mut-koel` +0.13 [+0.04, +0.26]
- `node-logc_W0` +0.11 [+0.01, +0.23]
- `node-lbi_top` +0.08 [+0.01, +0.15]
- `mut-epitope` +0.08 [−0.03, +0.19]

All other single drops are within ±0.05. Full table: `results/ablation/report.txt` / `summary.csv`.

**Caveat on precision.** Seed noise is about ±0.05 AA per 5-model ensemble on validation, and the test set has only 10 pairs.
So most single-feature and group differences in the table (|Δ| ≲ 0.1) are not resolved.

A second, interrupted round re-ran the candidate drops with paired seed sets on GPU. It wasn't completed or committed.
Its partial results showed nearly every drop slightly worse on validation and slightly better on test, relative to the same base seeds.
That pattern points to the base replicates' own seed luck rather than to the features.
Only the larger effects below (message passing, edges, LBI, mutation location) should be read as established.

**Conclusions.**
1. **Node features: only a few are clearly needed, but the reduced sets were not adopted.**
   - Only LBI (mainly `lbi_top`) and current-season abundance (`logc_W0`) are individually needed on validation.
     Recency, depth, momentum and the flags show nothing measurable.
   - The 8-feature set (freq, logc, LBI) matches all 17 on validation: −0.01 [−0.07, +0.06].
     The 4-feature set (freq_W0, logc_W0, lbi_leaf, lbi_top) does too (−0.03), with fold-to-fold CIs twice as wide.
   - **On test, though, the 8-feature set is worse in 4 of 5 seed sets.**
     - Test means: 8.12 / 7.90 / 7.73 / 8.04 / 7.84 (mean 7.93), vs 7.81 / 7.77 / 7.81 / 7.91 / 7.84 (mean 7.83) for all 17.
     - The official seed-0 run (`results/hist_kval6/nodereg_gnn4_node8.csv`) scores 8.12, worse than the regression alone (7.95).
     - The gap is concentrated in two H1N1pdm pairs: 2025→2026 (+0.73) and 2022→2023 (+0.26). The other eight are within ±0.15.
   - Validation and test disagree here, as with the linear layers. The 50 validation pairs are older seasons than the test pairs.
     The dropped features (recency, momentum, lookback) may matter for recent H1N1pdm transitions that validation doesn't represent.
   - With only 10 test pairs, this isn't conclusive. Even so, the default stays at all 17 to avoid a test regression.
     The feature cut would only simplify the model; it wouldn't improve it.
   - Momentum, LBI and the base features remain in the regression offset in every variant.
2. **Edges matter, and mutation location matters most.**
   - Zeroing edge embeddings costs +0.22 on validation.
   - Message passing itself (K0) costs about +0.37.
   - Among mutation features, only location (epitope/Koel) is clearly needed.
   - Chemistry, tree context and population context are each within noise. Together, though, they are worth about 0.07 (location-only edges: +0.07 [−0.08, +0.26]), so dropping them is not clearly free.
3. **MLPs → linear: no loss on validation, a consistent loss on one test pair.**
   - On validation, every linear variant is within noise of base. Linear message passing/update is nominally *better* (−0.07 to −0.11), and the fully linear model is equal (−0.01).
   - On test, variants with linear message passing are worse (+0.16 to +0.53). This comes almost entirely from h1n1pdm 2025→2026, where every linear-message-passing seed scores 12.9–14.6 vs 10.9–12.5 for base.
   - Excluding that pair, the fully linear model is −0.06 vs base and linear message passing is +0.19.
   - The readout, node encoder and down/up messages can be linear at no cost on either set.
   - Recommendation: linear readout and encoders are safe simplifications; keep the update MLP unless more test pairs become available.

### 4.3 Loss, depth and message direction (`scripts/hist/loss_layers.py`, `results/loss_layers/`)

**Setup.** Full protocol (regression selection, offsets, GNN, blend selection) for each loss, with 5 ensemble seed sets per configuration.
Seed set *s* of each configuration is paired with seed set *s* of the reference (CE loss, K=4: validation 5.58, test 7.83).
Validation is at each fold's selected (e\*, w\*). Δ = configuration − reference; positive = worse.

| Configuration | Δ val [95% CI] | Test (min–max over seed sets) | Δ test [95% CI] | Seed sets better: val / test |
|---|---|---|---|---|
| **Loss** | | | | |
| W1 only, K=4 | +0.16 [−0.24, +0.64] | 8.21 (8.06–8.42) | +0.38 [−0.67, +1.28] | 0/5, 0/5 |
| W1 only, K=3 | +0.16 [−0.25, +0.68] | 8.23 (8.10–8.40) | +0.41 [−0.70, +1.32] | 0/5, 0/5 |
| W1 + CE, K=4 | **−0.11 [−0.21, −0.02]** | 7.54 (7.42–7.65) | −0.29 [−0.67, +0.03] | 5/5, 5/5 |
| **W1 + CE, K=3 (default)** | −0.07 [−0.18, +0.04] | 7.37 (7.12–7.56) | **−0.46 [−1.16, −0.01]** | 5/5, 5/5 |
| **Depth (CE loss)** | | | | |
| K=1 | +0.06 [−0.02, +0.16] | 7.61 (7.49–7.75) | −0.22 [−0.56, +0.06] | 0/5, 5/5 |
| K=2 | +0.03 [−0.03, +0.10] | 7.62 (7.54–7.66) | −0.20 [−0.45, +0.01] | 1/5, 5/5 |
| K=3 | +0.02 [−0.03, +0.06] | 7.66 (7.50–7.80) | −0.17 [−0.48, +0.03] | 1/5, 5/5 |
| K=6 | +0.01 [−0.03, +0.05] | 7.73 (7.50–7.90) | −0.10 [−0.34, +0.07] | 0/5, 4/5 |
| **Message direction (CE loss, K=4)** | | | | |
| parent→child only | +0.11 [−0.07, +0.30] | 7.68 (7.63–7.74) | −0.15 [−0.67, +0.29] | 0/5, 5/5 |
| child→parent only | **+0.27 [+0.12, +0.43]** | 7.85 (7.83–7.86) | +0.02 [−0.38, +0.49] | 0/5, 1/5 |

- **Loss.**
  - The mixed W1 + CE loss is better than cross-entropy on validation and on test in every seed set. It's the only change here that both agree on.
  - It also improves the regression alone (test 7.77 vs 7.95).
  - Wasserstein alone is worse on both in every seed set.
- **Depth.**
  - On validation, K = 1 to 6 are within noise of each other; K=4 is nominally best.
  - On test, every other depth tried (K = 1, 2, 3, 6) scores better than K=4, each through one or two pairs that differ with depth.
    K=1 gains on h1n1pdm 2022→2023 and h3n2 2023→2024; K=3 and K=6 gain on h1n1pdm 2025→2026. This isn't a systematic effect of depth.
  - Under the mixed loss, the K=3 advantage over K=4 is entirely h1n1pdm 2025→2026 (8.2 vs 10.0).
    Without that pair, K=3 and K=4 are identical (7.27).
  - K=3 was adopted as the default on the test result. Validation does not support it over K=4, so treat this choice as provisional.
- **Direction.**
  - Dropping the parent→child messages clearly hurts validation (+0.27).
  - Dropping the child→parent messages doesn't clearly hurt (+0.11). Both directions are kept.
- **Caveat.** These choices were made after looking at test results, so the headline test number (7.43 for seed set 0; 7.37 averaged over 5 seed sets) is optimistic.
- The ablations in §4.2 were run with the cross-entropy loss and K=4, and have not been repeated under the new default.

### 4.4 Earlier experiments (snapshot-only training, 1 → 3 validation seasons)
- **Position×AA linear fitness** (`run_linear_fitness.py`): 8.17 (Wasserstein fit) / 8.26 (cross-entropy fit).
  It gains about 1 AA on H3N2 and nothing on H1N1pdm, and overfits.
- **Plain GNNs** (`run_gnn.py`; `results/gnn`, `results/gnn_v2`): all within noise of naive (8.38–8.79).
  - Ablations on that protocol: learned position/AA embeddings alone did no better than naive;
    biological features ≥ embeddings; pooled > per-subtype.
  - Adding the full sequence as node input (`*_bioseq_*`) didn't help either.
- **Residual / blended GNN on snapshot-only training** (`run_gnn_residual.py`, `run_gnn_blend.py`): K=4 improved
  validation but hurt test (+0.3 to +0.4 AA). This was traced to validation being dominated by COVID-era seasons
  (2020→21, 2021→22), which motivated the historical-pair protocol.
- **ne_star side comparison** (H3N2 only, 4 pairs; `results/nestar_fair_comparison.csv`): Nextstrain's `ne_star` and LBI
  each beat naive by about 0.5 AA in 4/4 pairs. No model significantly beats `ne_star` there.

---

## 5. Caveats
- **Only 10 test pairs.** Model differences smaller than about 0.5 AA aren't resolvable. Treat rankings within the top group as provisional.
- **Nextstrain subsampling:** seasons contain 14–101 genotypes, so the "observed" next-season frequencies are noisy.
- **Historical views** have mild residual leakage (tree topology and ancestral states inferred with later tips) and slightly better
  sampling than a real-time forecast, because later trees include late-submitted sequences.
  This affects training and validation only.
- **The forecast support is restricted to season-*t* genotypes** (the project specification). The `mlr_mom_K` note uses a 5-year
  lookback support instead, which lowers the oracle bound.

## 6. Possible next steps
1. Raise the GNN epoch ceiling (the selected epoch is often at 150).
2. Lineage-additive fitness (f_v = sum of learned per-edge effects along the root path) and soft (distance-kernel) training targets.
3. More test pairs, e.g. historical-view test pairs from earlier trees, to tighten confidence intervals.

---

## 7. Reproducing

```bash
python3 -I scripts/download_trees.py data/nextstrain_trees                     # data (S3 versioned objects)
python3 -I scripts/build_mutation_trees.py data/nextstrain_trees data/mutation_trees
python3 scripts/run_baselines.py                                               # naive / uniform / oracle
cd scripts
LOSS=ce python3 -m hist.pipeline naive|lbi|mom|mlr_mom|nodereg|full            # regressions (historical protocol, as in the table)
python3 -m hist.pipeline nodereg 3      # headline: + residual blended GNN, K=3, mixed W1 + CE loss
LOSS=ce python3 -m hist.pipeline nodereg 4   # the earlier cross-entropy model (results/hist_kval6/)
LOSS=w1ce python3 -m hist.loss_layers run 2026; python3 -m hist.loss_layers report   # loss / depth comparison (§4.3), one fold per run
python3 -m hist.ablation --workers 16   # GNN input / linear-layer ablations (§4.2); "--only NAME@s5" = seed replicate
python3 -m hist.ablation_report         # -> results/ablation/summary.csv
```
Requirements: Python 3.9, numpy, scipy, pandas, torch, biopython. Results are written to `results/`.

## 8. Layout
```
data/nextstrain_trees/     raw April-1 Nextstrain JSONs + manifest
data/mutation_trees/       HA1+HA2 AA mutation trees, references, summary
data/annotations/          epitope / Koel / Caton site lists (+ source configs)
literature/                Huddleston 2020, Huddleston & Bedford 2025
scripts/
  download_trees.py, s3_versions.py, auspice_io.py, build_mutation_trees.py   data pipeline
  forecast_framework.py    task, EMD, nearest-neighbour targets, rolling folds
  lbi.py                   LBI (augur algorithm), supports pruning
  hist/views.py            pruned historical tree views, node/edge features, graphs
  hist/pipeline.py         current protocol: regressions + residual blended GNN
  hist/ablation.py, hist/ablation_report.py   GNN input / linear-layer ablations and their summary
  hist/loss_layers.py      training loss / depth / message-direction comparison with seed replicates
  models/gnn.py            GNN architecture;  models/graph_data.py  snapshot graph features
  models/regression.py, models/node_features.py, models/linear_fitness.py
  run_*.py, compare_*.py   earlier experiments and comparison tables
results/                   CSVs (per test pair) and selection logs for every experiment
```
