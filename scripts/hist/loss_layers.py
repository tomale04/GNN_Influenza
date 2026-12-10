"""Compare training losses (LOSS = ce | w1 | w1ce) and message-passing depth K for nodereg + residual blended GNN.

Runs the unchanged hist.pipeline protocol (regression selection, offsets, gnn_blend) for one loss, with several
ensemble seed sets per K, so that loss / depth effects can be told apart from seed noise.
  run:     LOSS=w1 python3 -m hist.loss_layers run T [--Ks 3 4] [--seeds 0 5 10 15 20] [--workers 10]
           -> results/loss_layers/<loss>/T<T>.json   (one fold; the regression is selected once and shared by all seeds)
  report:  python3 -m hist.loss_layers report
Each configuration = (loss, K); seed set s of every configuration is compared with seed set s of the reference (ce, K=4).
val = mean EMD over the fold's validation pairs at the selected (e*, w*); test = the 10 actual test pairs.
"""
import os, sys, json, glob, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import multiprocessing as mp
import numpy as np, pandas as pd, torch
import forecast_framework as ff
from hist import pipeline as P

OUT = os.path.join(ff.ROOT, "results", "loss_layers")
LABEL = P.LOSS + ("" if P.DIRECTION == "both" else f"_{P.DIRECTION}only") + os.environ.get("TAG", "")   # one results folder per label
ST = {}


def _score_cfg(cfg):
    torch.set_num_threads(1)
    F = ST["F"]
    return float(np.mean([P.emd_of(P.Regression(cfg).fit(tr).predict(k), k) for _, tr, vk in F["val"] for k in vk])), cfg


def _offsets(fit_keys_pred):
    torch.set_num_threads(1)
    fit_keys, pred = fit_keys_pred
    return tuple(fit_keys), P.reg_ensemble(ST["cfgs"], list(fit_keys), list(pred))


def _gnn(job):
    K, seed = job
    torch.set_num_threads(1)
    P.SEED0 = seed
    F = ST["F"]
    preds, info = P.gnn_blend(K, ST["cfgs"], F)
    return dict(K=K, seed=seed, test={f"{k[0]} {k[1]}->{k[1] + 1}": P.emd_of(preds[k], k) for k in F["test"]},
                **{a: info[a] for a in ("e_star", "w_star", "val_reg", "val_best", "val_pairs_reg", "val_pairs_best", "val_w1_by_epoch")})


def run(T, Ks, seeds, workers):
    out = os.path.join(OUT, LABEL); os.makedirs(out, exist_ok=True)
    F = ST["F"] = P.fold(T, P.SUBS)
    for k in F["train"] + F["test"]: P.gnn_graph(k)        # fill the view caches before forking
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:                        # same selection as pipeline.select_regression, in parallel
        scored = sorted(pool.map(_score_cfg, P.grid(P.FAMILIES["nodereg"]), chunksize=1), key=lambda x: x[0])
    cfgs = ST["cfgs"] = [c for _, c in scored[:P.TOP]]
    fits = [(tuple(tr), tuple(tr + vk)) for _, tr, vk in F["val"]] + [(tuple(F["train"]), tuple(F["train"] + F["test"]))]
    with ctx.Pool(workers) as pool:
        cache = dict(pool.map(_offsets, fits, chunksize=1))
    P.reg_ensemble = lambda cfgs_, fit_keys, pred_keys: {k: cache[tuple(fit_keys)][k] for k in pred_keys}
    reg = {f"{k[0]} {k[1]}->{k[1] + 1}": P.emd_of(cache[tuple(F["train"])][k], k) for k in F["test"]}
    with ctx.Pool(workers) as pool:
        runs = pool.map(_gnn, [(K, s) for K in Ks for s in seeds], chunksize=1)
    json.dump(dict(T=T, loss=LABEL, reg_val=scored[0][0], reg_test=reg, top=[{a: b for a, b in c.items() if a != "blocks"} for c in cfgs],
                   runs=runs), open(os.path.join(out, f"T{T}.json"), "w"), indent=1)
    for r in runs:
        print(f"{P.LOSS} T={T} K={r['K']} seed={r['seed']} e*={r['e_star']} w*={r['w_star']} val={r['val_best']:.3f} "
              f"test={np.mean(list(r['test'].values())):.3f}", flush=True)


def report():
    rows, vrows, reg = [], [], []
    for f in sorted(glob.glob(os.path.join(OUT, "*", "T*.json"))):
        L = json.load(open(f))
        for pair, e in L["reg_test"].items(): reg.append(dict(loss=L["loss"], pair=pair, emd=e))
        for r in L["runs"]:
            for pair, e in r["test"].items(): rows.append(dict(loss=L["loss"], K=r["K"], seed=r["seed"], pair=pair, emd=e))
            for i, e in enumerate(r["val_pairs_best"]): vrows.append(dict(loss=L["loss"], K=r["K"], seed=r["seed"], pair=f"T{L['T']}#{i}", emd=e))
    T, V, R = pd.DataFrame(rows), pd.DataFrame(vrows), pd.DataFrame(reg)
    rng = np.random.default_rng(0)

    def boot(d):
        b = rng.choice(d, (10000, len(d))).mean(1)
        return f"{d.mean():+.3f} [{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}]"
    print("regression alone, test:", R.groupby("loss").emd.mean().round(3).to_dict())
    ref_t = T[(T.loss == "ce") & (T.K == 4)].set_index(["seed", "pair"]).emd
    ref_v = V[(V.loss == "ce") & (V.K == 4)].set_index(["seed", "pair"]).emd
    out = []
    for (loss, K), d in T.groupby(["loss", "K"]):
        t = d.set_index(["seed", "pair"]).emd; v = V[(V.loss == loss) & (V.K == K)].set_index(["seed", "pair"]).emd
        per_seed = t.groupby("seed").mean(); dt = (t - ref_t).dropna(); dv = (v - ref_v).dropna()
        seeds_t = dt.groupby("seed").mean()
        out.append(dict(loss=loss, K=K, n_seeds=len(per_seed), val=v.groupby("seed").mean().mean(), d_val=boot(dv.groupby("pair").mean().values),
                        test=per_seed.mean(), test_min=per_seed.min(), test_max=per_seed.max(), d_test=boot(dt.groupby("pair").mean().values),
                        test_better=f"{(seeds_t < -1e-9).sum()}/{len(seeds_t)}", val_better=f"{(dv.groupby('seed').mean() < -1e-9).sum()}/{len(seeds_t)}"))
    S = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(index=False))
    S.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print("\nper-pair test EMD (mean over seed sets):")
    print(T.groupby(["pair", "loss", "K"]).emd.mean().unstack(["loss", "K"]).round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"]); ap.add_argument("T", nargs="?", type=int)
    ap.add_argument("--Ks", nargs="*", type=int, default=[3, 4]); ap.add_argument("--seeds", nargs="*", type=int, default=[0, 5, 10, 15, 20])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    run(a.T, a.Ks, a.seeds, a.workers) if a.cmd == "run" else report()
