"""GNN ablations for the headline model (nodereg offset + residual blended GNN, K=4), historical protocol.

Two families of ablations, each run through the unchanged selection protocol of hist.pipeline.gnn_blend:
  1. inputs:  drop GNN node-feature groups / single features, mutation(edge)-feature groups / single features,
              all mutation features (edge = mutation count only), or the whole edge embedding;
  2. linear:  replace the 2-layer GELU MLPs (mutation encoder, node encoder, down/up messages, update, readout)
              by single linear layers, part by part and all at once.
The regression offset (nodereg top-5 ensemble) is the same for every variant: its configs are read from
results/hist_kval6/nodereg_gnn4_log.json and its forecasts are computed once and cached. Node-feature ablations
therefore remove a feature from the GNN's inputs only, not from the regression.
Every variant also records the validation EMD of the w=1 forecast at every checkpoint (val_pairs_w1), which is
what analysis compares (paired over validation pairs); test numbers are reported but are 10 pairs only.

Usage:  python3 -m hist.ablation [--workers 16] [--only NAME ...] [--phase 1]
Output: results/ablation/<variant>.csv, <variant>_log.json
"""
import os, sys, json, time, argparse, pickle
os.environ.setdefault("LOSS", "ce")   # this analysis is of the cross-entropy model (results/hist_kval6/)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import multiprocessing as mp
import numpy as np, pandas as pd, torch
import forecast_framework as ff
from hist import pipeline as P
from hist.views import view_graph, EXTRA_FEATS
from models.graph_data import NODE_FEATS, MUT_FEATS

OUT = os.path.join(ff.ROOT, "results", "ablation")
NODE_ALL = NODE_FEATS + EXTRA_FEATS                       # 17 GNN node inputs
NODE_GROUPS = {"freq": ["freq_W0", "freq_W1", "freq_W2"], "logc": ["logc_W0", "logc_W1", "logc_W2"],
               "recency": ["has_leaves", "yrs_since_first", "yrs_since_last", "has_lookback"], "depth": ["rel_depth"],
               "flags": ["is_candidate", "is_root"], "mom": ["mom_0.25_1", "mom_0.5_2"], "lbi": ["lbi_leaf", "lbi_top"]}
MUT_GROUPS = {"location": ["is_HA1", "epitope", "koel"], "chem": ["blosum", "d_hydro", "d_charge", "d_volume"],
              "treectx": ["reversion", "log_homoplasy"], "popctx": ["to_W0", "to_W1", "to_W2", "from_W0", "from_W1", "from_W2"]}
LIN_SETS = {"mut": ["mut"], "node": ["node"], "down": ["down"], "up": ["up"], "upd": ["upd"], "readout": ["readout"],
            "msg": ["down", "up", "upd"], "enc": ["mut", "node"], "all": ["mut", "node", "down", "up", "upd", "readout"]}


def V(K=4, node_drop=(), mut_drop=(), mut_none=False, edge_mode="full", linear=(), seed0=0):
    return dict(K=K, node_drop=list(node_drop), mut_drop=list(mut_drop), mut_none=mut_none, edge_mode=edge_mode,
                linear=list(linear), seed0=seed0)


def variants():
    v = {"base": V(), "base_s5": V(seed0=5), "base_s10": V(seed0=10), "K0": V(K=0)}
    for g, fs in NODE_GROUPS.items(): v[f"node-{g}"] = V(node_drop=fs)
    for f in NODE_ALL: v[f"node-{f}"] = V(node_drop=[f])
    for g, fs in MUT_GROUPS.items(): v[f"mut-{g}"] = V(mut_drop=fs)
    for f in MUT_FEATS: v[f"mut-{f}"] = V(mut_drop=[f])
    v["mut-all"] = V(mut_none=True)            # edge embedding = f(#mutations) only
    v["edge-none"] = V(edge_mode="none")       # edge embedding = 0 (topology only)
    for n, parts in LIN_SETS.items(): v[f"lin-{n}"] = V(linear=parts)
    # phase 2: reduced models built from the phase-1 results (keep only inputs whose removal hurt validation)
    drop = lambda keep, allf: [f for f in allf if f not in keep]
    N8 = drop(NODE_GROUPS["freq"] + NODE_GROUPS["logc"] + NODE_GROUPS["lbi"], NODE_ALL)
    N4 = drop(["freq_W0", "logc_W0", "lbi_leaf", "lbi_top"], NODE_ALL)
    LOC = drop(MUT_GROUPS["location"], MUT_FEATS)
    LIN_NOMUT = ["node", "down", "up", "upd", "readout"]
    v["red-node8"] = V(node_drop=N8)
    v["red-node4"] = V(node_drop=N4)
    v["red-mutloc"] = V(mut_drop=LOC)
    v["lin-nomut"] = V(linear=LIN_NOMUT)
    v["red-n8-loc"] = V(node_drop=N8, mut_drop=LOC)
    v["red-n8-loc-lin"] = V(node_drop=N8, mut_drop=LOC, linear=LIN_NOMUT)
    v["red-n8-loc-linall"] = V(node_drop=N8, mut_drop=LOC, linear=LIN_SETS["all"])
    v["red-n4-loc-lin"] = V(node_drop=N4, mut_drop=LOC, linear=LIN_NOMUT)
    return v


def apply(spec):
    P.NODE_COLS = [i for i, f in enumerate(NODE_ALL) if f not in spec["node_drop"]]
    P.MUT_COLS = [] if spec["mut_none"] else (None if not spec["mut_drop"] else
                                              [i for i, f in enumerate(MUT_FEATS) if f not in spec["mut_drop"]])
    P.LINEAR, P.EDGE_MODE, P.SEED0 = tuple(spec["linear"]), spec["edge_mode"], spec["seed0"]


# ------------------------------------------------------------------ shared state (built in parent, inherited by fork)
TARGETS = list(range(ff.FIRST_TEST_TARGET, ff.YEARS[-1] + 1))
FOLDS, CFGS, OFFSETS = {}, {}, {}


def _offsets_for_T(T):
    F, cfgs = FOLDS[T], CFGS[T]
    out = {}
    for o, tr, vk in F["val"]:
        out[tuple(tr)] = P.reg_ensemble(cfgs, tr, tr + vk)
    out[tuple(F["train"])] = P.reg_ensemble(cfgs, F["train"], F["train"] + F["test"])
    return T, out


def cached_reg_ensemble(cfgs, fit_keys, pred_keys):
    d = OFFSETS[tuple(fit_keys)]
    return {k: d[k] for k in pred_keys}


def prepare(workers):
    torch.set_num_threads(1)
    log = {L["T"]: L for L in json.load(open(os.path.join(ff.ROOT, "results", "hist_kval6", "nodereg_gnn4_log.json")))}
    for T in TARGETS:
        FOLDS[T] = P.fold(T, list(ff.SUBTYPES))
        CFGS[T] = [dict(c, blocks=P.FAMILIES["nodereg"], tau=tuple(c["tau"])) for c in log[T]["top"]]
    keys = sorted({k for F in FOLDS.values() for k in F["train"] + F["test"]})
    t0 = time.time()
    for k in keys: view_graph(k)          # fills the lru caches of hist.views; forked workers inherit them
    print(f"built {len(keys)} views in {time.time() - t0:.0f}s", flush=True)
    cache = os.path.join(OUT, "cache_offsets.pkl")
    if os.path.exists(cache):
        OFFSETS.update(pickle.load(open(cache, "rb")))
    else:
        t0 = time.time()
        with mp.get_context("fork").Pool(min(workers, len(TARGETS))) as pool:
            for T, d in pool.map(_offsets_for_T, TARGETS): OFFSETS.update(d)
        pickle.dump(dict(OFFSETS), open(cache, "wb"))
        print(f"regression offsets in {time.time() - t0:.0f}s", flush=True)
    P.reg_ensemble = cached_reg_ensemble


# ------------------------------------------------------------------ jobs
def run_job(job):
    name, spec, T = job
    torch.set_num_threads(1)
    apply(spec)
    t0 = time.time()
    F = FOLDS[T]
    reg = P.reg_ensemble(CFGS[T], F["train"], F["test"])
    preds, info = P.gnn_blend(spec["K"], CFGS[T], F)
    rows = []
    for k in F["test"]:
        pair = f"{k[0]} {k[1]}->{k[1] + 1}"
        rows.append(dict(variant=name, model="nodereg", pair=pair, subtype=k[0], t=k[1], emd=P.emd_of(reg[k], k)))
        rows.append(dict(variant=name, model="gnnblend", pair=pair, subtype=k[0], t=k[1], emd=P.emd_of(preds[k], k),
                         e_star=info["e_star"], w_star=info["w_star"]))
    info["val_keys"] = [list(k) for _, _, vk in F["val"] for k in vk]
    return name, T, rows, info, time.time() - t0


def claim(n):
    """Atomically claim a variant (lock file), so concurrent drivers (local / slurm) never duplicate work."""
    try:
        os.close(os.open(os.path.join(OUT, f"{n}.lock"), os.O_CREAT | os.O_EXCL)); return True
    except FileExistsError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--extra", help="JSON dict name -> spec kwargs for additional variants")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    VS = variants()
    if a.extra: VS.update({n: V(**kw) for n, kw in json.loads(a.extra).items()})
    names = a.only or list(VS)
    for n in names:   # seed replicates: "<variant>@s<N>" = <variant> with ensemble seeds N..N+4
        if n not in VS and "@s" in n:
            b, sd = n.rsplit("@s", 1); VS[n] = dict(VS[b], seed0=int(sd))
    names = [n for n in names if not os.path.exists(os.path.join(OUT, f"{n}.csv")) and claim(n)]
    print(f"{len(names)} variants to run: {names}", flush=True)
    if not names: return
    prepare(a.workers)
    jobs = [(n, VS[n], T) for n in names for T in sorted(TARGETS, key=lambda T: -len(FOLDS[T]["train"]))]
    done = {n: {} for n in names}
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=4) as pool:
        for i, (n, T, rows, info, dt) in enumerate(pool.imap_unordered(run_job, jobs)):
            done[n][T] = (rows, info)
            print(f"[{i + 1}/{len(jobs)} {time.time() - t0:.0f}s] {n} T={T} e*={info['e_star']} w*={info['w_star']} "
                  f"val_reg={info['val_reg']:.3f} val_best={info['val_best']:.3f} ({dt:.0f}s)", flush=True)
            if len(done[n]) == len(TARGETS):
                rr = [r for T_ in TARGETS for r in done[n][T_][0]]
                logs = [dict(T=T_, spec=VS[n], **done[n][T_][1]) for T_ in TARGETS]
                pd.DataFrame(rr).to_csv(os.path.join(OUT, f"{n}.csv"), index=False)
                json.dump(logs, open(os.path.join(OUT, f"{n}_log.json"), "w"), indent=1, default=str)
                df = pd.DataFrame(rr)
                print(f"== {n}: test " + " ".join(f"{m}={df[df.model == m].emd.mean():.3f}" for m in ("nodereg", "gnnblend")), flush=True)


if __name__ == "__main__":
    main()
