"""Inference-only variants of descriptor retrieval, from the descriptors vpr.py --save-feats wrote to
vpr_runs/feats_<model>_<size>.pt:
  top-k / beta      how many matches to average and the softmax scale
  mode              geographic mode seeking (evaluate.predict_xy rule "mode"): average only the matches near the
                    best-supported location, so two far-apart candidate places are not averaged into the middle
  w=<a>             weighted average of the sub-models' similarities (a for the first, 1 - a for the second)
  dba n=<n>         database-side augmentation: every gallery descriptor is replaced by the sim^3-weighted average of
                    itself and its n nearest gallery descriptors (same model)
  geo-dba r=<r>     the same, but averaging the gallery photos taken within r metres of it (any session or device)
  qe n=<n>          alpha query expansion: the query descriptor plus its n best matches (sim^3 weights), queried again
  whiten d=<d> p=<p> PCA whitening learned on the gallery only, d dimensions, eigenvalues raised to the power p
Every variant uses only the gallery of its split and the query itself, so the numbers are comparable with the
packages' rule, which is "top-k 5 beta 30" here.

Usage (inside CIS5190_519_Dataset/retrieval, with the .venv-gpu python):
  python rerank_eval.py megaloc-nolin_224x224+boq_224x224
"""
import argparse
import csv

import torch
import torch.nn.functional as F

from common import FOLDS, HERE, haversine_m, latlon, load_rows, splits, to_latlon, to_xy
from evaluate import predict_xy
from vpr import SAMPLES, SPLITS


def mean_sims(G, Q, weights=None):
    weights = weights or [1 / len(G)] * len(G)
    return sum(w * (q @ g.T) for w, g, q in zip(weights, G, Q))


def plain(G, Q, gxy):
    return mean_sims(G, Q)


def weighted(a):
    return lambda G, Q, gxy: mean_sims(G, Q, [a, 1 - a])


def dba(n, alpha=3.0):
    def fn(G, Q, gxy):
        G2 = []
        for g in G:
            s = g @ g.T
            top = s.topk(n + 1, dim=1)  # the photo itself (similarity 1) and its n nearest neighbours
            W = torch.zeros_like(s).scatter_(1, top.indices, top.values.clamp(min=0) ** alpha)
            G2.append(F.normalize(W @ g, dim=1))
        return mean_sims(G2, Q)
    return fn


def geo_dba(radius, alpha=3.0):
    def fn(G, Q, gxy):
        near = (torch.cdist(gxy, gxy) <= radius).to(G[0].dtype)  # includes the photo itself
        G2 = [F.normalize(((g @ g.T).clamp(min=0) ** alpha * near) @ g, dim=1) for g in G]
        return mean_sims(G2, Q)
    return fn


def qe(n, alpha=3.0):
    def fn(G, Q, gxy):
        s = mean_sims(G, Q)
        top = s.topk(n, dim=1)
        W = torch.zeros_like(s).scatter_(1, top.indices, top.values.clamp(min=0) ** alpha)
        Q2 = [F.normalize(q + W @ g, dim=1) for g, q in zip(G, Q)]
        return mean_sims(G, Q2)
    return fn


def whiten(dim, power):
    def fn(G, Q, gxy):
        G2, Q2 = [], []
        for g, q in zip(G, Q):
            mu = g.mean(0, keepdim=True)
            _, sv, vh = torch.linalg.svd(g - mu, full_matrices=False)
            d = min(dim, vh.shape[0] - 1)
            proj = vh[:d].T / (sv[:d] / (len(g) - 1) ** 0.5).clamp(min=1e-6) ** power
            G2.append(F.normalize((g - mu) @ proj, dim=1))
            Q2.append(F.normalize((q - mu) @ proj, dim=1))
        return mean_sims(G2, Q2)
    return fn


def mean_rule(k, beta):
    return ("mean", k, beta, None)


BASE_RULES = ([mean_rule(k, b) for k in (3, 5, 7, 10) for b in (20, 30, 50)]
              + [("mode", k, 30, s) for k in (5, 10, 20) for s in (5, 10, 20)])
VARIANTS = [("base", plain, BASE_RULES)]
VARIANTS += [(f"w={a:g}", weighted(a), [mean_rule(5, 30)]) for a in (0.3, 0.4, 0.6, 0.7)]
VARIANTS += [(f"dba n={n}", dba(n), [mean_rule(5, 30), mean_rule(5, 50)]) for n in (1, 2, 3, 5)]
VARIANTS += [(f"geo-dba r={r:g}", geo_dba(r), [mean_rule(5, 30), mean_rule(5, 50)]) for r in (1, 3, 6)]
VARIANTS += [(f"qe n={n}", qe(n), [mean_rule(5, 30), mean_rule(5, 50)]) for n in (1, 2, 3, 5)]
VARIANTS += [(f"whiten d={d} p={p:g}", whiten(d, p), [mean_rule(5, b) for b in (10, 30, 100)])
             for d, p in ((256, 1), (512, 1), (1024, 1), (512, 0.5), (4096, 0.5))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("combos", nargs="+", help="descriptor names joined by +")
    p.add_argument("--only", nargs="*", default=None, help="variant names to run (default: all)")
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_rows()
    ll = latlon(rows)
    xy = to_xy(ll).to(dev)
    masks = {s: (g.to(dev), q.to(dev)) for s, (g, q) in splits(rows).items()}
    with open(SAMPLES / "metadata.csv", newline="") as fh:
        samp = list(csv.DictReader(fh))
    sll = torch.tensor([[float(r["Latitude"]), float(r["Longitude"])] for r in samp], dtype=torch.float64)

    for combo in args.combos:
        feats, sfeats = [], []
        for name in combo.split("+"):
            d = torch.load(HERE / "vpr_runs" / f"feats_{name}.pt", weights_only=True)
            feats.append(F.normalize(d["feats"].to(dev, torch.float64), dim=1))
            sfeats.append(F.normalize(d["sample_feats"].to(dev, torch.float64), dim=1))
            del d
        print(f"=== {combo}", flush=True)
        for vname, simfn, rules in VARIANTS:
            if args.only is not None and vname not in args.only:
                continue
            if vname.startswith("w=") and len(feats) != 2:
                continue
            res = {rule: {} for rule in rules}
            for sp in SPLITS + ["samples"]:
                if sp == "samples":
                    G, Q, gxy, truth = feats, sfeats, xy, sll
                else:
                    gm, qm = masks[sp]
                    G, Q, gxy, truth = [f[gm] for f in feats], [f[qm] for f in feats], xy[gm], ll[qm.cpu()]
                s = simfn(G, Q, gxy)
                for rule in rules:
                    pred = to_latlon(predict_xy(s, gxy, *rule).cpu())
                    res[rule][sp] = haversine_m(pred, truth).mean().item()
            for rule, r in res.items():
                kind, k, beta, sigma = rule
                tag = f"{vname:20s} {kind} k={k:<2d} beta={beta:<3g}" + (f" sigma={sigma:g}" if sigma else "")
                print(f"{tag:48s} 5-fold {sum(r[f] for f in FOLDS) / 5:6.2f}  holdouts "
                      f"{(r['no_cloudy'] + r['no_sunny']) / 2:5.2f}  samples {r['samples']:6.2f}   folds "
                      + " ".join(f"{r[f]:6.2f}" for f in FOLDS), flush=True)


if __name__ == "__main__":
    main()
