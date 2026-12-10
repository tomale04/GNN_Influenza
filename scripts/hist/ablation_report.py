"""Summarize results/ablation/*: each variant vs the base model (nodereg + K=4 blended GNN, all inputs, MLPs).

Validation metrics are pooled over every fold's validation pairs (5 folds x 6 origins x 2 subtypes, minus invalid
origins) and compared paired with base. Folds share validation seasons (the same subtype/origin appears in several
folds, scored by trees of different years), so CIs come from a cluster bootstrap over (subtype, origin).
  val_w1@150  p_gnn (w=1) after 150 epochs: a fixed operating point, no selection
  val_w1_best p_gnn (w=1) at the epoch with the best mean val EMD (selection over 15 checkpoints, same for all)
  val_sel     each fold's selected (e*, w*) (the actual protocol; selection-biased equally for all variants)
  test        10 test pairs at the selected (e*, w*)
Seed replicates (<v>@s5, <v>@s10; base_s5, base_s10) are averaged per pair before comparison; the base is the mean
of all base replicates.  Usage: python3 -m hist.ablation_report [single]   (single: no averaging, vs seed-0 base)
"""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np, pandas as pd
import forecast_framework as ff

D = os.path.join(ff.ROOT, "results", "ablation")
rng = np.random.default_rng(0)
NB = 10000


def load(name):
    logs = json.load(open(os.path.join(D, f"{name}_log.json")))
    df = pd.read_csv(os.path.join(D, f"{name}.csv"))
    rows = []
    for L in logs:
        keys = [tuple(k) for k in L["val_keys"]]
        eps = sorted(int(e) for e in L["val_pairs_w1"])
        for i, k in enumerate(keys):
            r = dict(T=L["T"], subtype=k[0], origin=k[2], reg=L["val_pairs_reg"][i], sel=L["val_pairs_best"][i])
            for e in eps: r[f"w1_{e}"] = L["val_pairs_w1"][str(e)][i]
            rows.append(r)
    v = pd.DataFrame(rows).set_index(["T", "subtype", "origin"]).sort_index()
    t = df[df.model == "gnnblend"].set_index("pair").emd.sort_index()
    sel = df[df.model == "gnnblend"][["t", "subtype", "e_star", "w_star"]]
    return v, t, sel


def cluster_boot(d, clusters):
    """Mean of d with 95% CI from bootstrap over clusters."""
    cl = pd.Series(d).groupby(clusters)
    s, n = cl.sum().values, cl.size().values
    idx = rng.integers(0, len(s), (NB, len(s)))
    b = s[idx].sum(1) / n[idx].sum(1)
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def pair_boot(d):
    b = rng.choice(d, (NB, len(d))).mean(1)
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def fmt(m, lo, hi): return f"{m:+.3f} [{lo:+.3f},{hi:+.3f}]"


def group_of(n):
    """Seed replicates are averaged: '<v>@s5', '<v>@s10' -> '<v>'; base_s5/base_s10 -> base."""
    return "base" if n.startswith("base") else n.split("@")[0]


def main(bases):
    files = sorted(os.path.basename(f)[:-9] for f in glob.glob(os.path.join(D, "*_log.json")))
    if bases == ["single"]:   # no replicate averaging; compare with seed-0 base
        groups = {n: [n] for n in files}; bases = ["base"]
    else:
        groups = {}
        for n in files: groups.setdefault(group_of(n), []).append(n)
        bases = groups["base"]
    raw = {n: load(n) for n in files}
    data = {}
    for g, ms in groups.items():
        vs = [raw[m][0] for m in ms]; ts = [raw[m][1] for m in ms]
        data[g] = (sum(vs) / len(vs), sum(ts) / len(ts), pd.concat([raw[m][2] for m in ms]), len(ms))
    names = list(groups)
    bv = sum(raw[b][0] for b in bases) / len(bases); bt = sum(raw[b][1] for b in bases) / len(bases)
    ep_cols = [c for c in bv.columns if c.startswith("w1_")]
    clusters = np.array([f"{s}@{o}" for _, s, o in bv.index])
    rows = []
    for n in names:
        v, t, sel, nrep = data[n]
        v = v.loc[bv.index]
        curve = v[ep_cols].mean()
        best_ep = curve.idxmin() if len(ep_cols) else None
        d150 = (v["w1_150"] - bv["w1_150"]).values
        dbest = (v[best_ep] - bv[bv[ep_cols].mean().idxmin()]).values
        dsel = (v["sel"] - bv["sel"]).values
        dt = (t - bt).values
        m150, lo150, hi150 = cluster_boot(d150, clusters)
        rows.append(dict(variant=n, reps=nrep, val_w1_150=v["w1_150"].mean(), d_val_w1_150=m150, lo=lo150, hi=hi150,
                         gnn_vs_reg_150=fmt(*cluster_boot((v["w1_150"] - v["reg"]).values, clusters)),
                         val_w1_best=curve.min(), best_ep=int(best_ep[3:]), d_val_w1_best=fmt(*cluster_boot(dbest, clusters)),
                         val_sel=v["sel"].mean(), d_val_sel=fmt(*cluster_boot(dsel, clusters)),
                         test=t.mean(), d_test=fmt(*pair_boot(dt)), e_star=" ".join(f"{e:.0f}" for e in sel.groupby("t").e_star.mean()),
                         w_star=" ".join(f"{w:.2g}" for w in sel.groupby("t").w_star.mean())))
    S = pd.DataFrame(rows)
    S["ci_val_w1_150"] = [fmt(m, l, h) for m, l, h in zip(S.d_val_w1_150, S.lo, S.hi)]
    S = S.sort_values("d_val_w1_150")
    S.to_csv(os.path.join(D, "summary.csv"), index=False)
    pd.set_option("display.width", 320); pd.set_option("display.max_rows", 200); pd.set_option("display.max_colwidth", 40)
    print(f"base = {bases}; n val pairs = {len(bv)} in {len(set(clusters))} (subtype, origin) clusters; "
          f"base val_w1@150 = {bv['w1_150'].mean():.3f}, regression = {bv['reg'].mean():.3f}, base test = {bt.mean():.3f}\n")
    print(S[["variant", "reps", "val_w1_150", "ci_val_w1_150", "gnn_vs_reg_150", "val_w1_best", "best_ep", "d_val_w1_best",
             "val_sel", "d_val_sel", "test", "d_test", "e_star", "w_star"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ["avg"])
