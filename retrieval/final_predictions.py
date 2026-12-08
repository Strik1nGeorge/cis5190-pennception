"""Per-photo predictions of the final package megaloc_head_224_crops4 (2026-12-08) on every validation split, for the
report's failure analysis (failure_analysis.py). Same rule as the package: MegaLoc without its last linear layer, at 224 x 224, with its aggregation head
fine-tuned on each split's own gallery (ft_runs/mlhead_<split>; the course's 10 samples use ft_runs/mlhead_all, trained
on all 1,696 photos), no BoQ. A gallery photo's similarity is its best cosine similarity over its 5 stored versions (the
photo, c80, c65, l80, r80), with the gallery descriptors stored as int8 as in model.pth; the top 5 photos are averaged
with softmax(30 * similarity) weights.

Usage (inside CIS5190_519_Dataset/retrieval, with the .venv-gpu python):  python final_predictions.py
Writes vpr_runs/predictions_megaloc_head_224_crops4.csv with the columns
  split, file_name, session, device, station, lat, lon, pred_lat, pred_lon, error_m, nearest_gallery_m, top5_files,
  top5_sims
split is fold0..fold4 / no_cloudy / no_sunny for our photos (each photo is a query in every split that holds it out) and
official10 for the course's 10 sample photos (gallery = all 1,696 photos). nearest_gallery_m is the distance from the
photo's true location to the closest gallery photo of that split. top5_files are the matched gallery photos, best
first, separated by ";"; top5_sims are their similarities.
The printed means are the final model's local validation: 5-fold 14.84, holdouts 4.22, official 10 samples 8.24
(the same as "MegaLoc, 4 crops" in partner_eval.py mlhead).
"""
import csv

import torch
from PIL import Image

import vpr
from common import FOLDS, HERE, haversine_m, latlon, load_rows, splits, to_latlon, to_xy
from evaluate import predict_xy
from gallery_aug import VIEWS as VIEW_SPECS
from gallery_aug import int8_roundtrip, make_view

SPLITS = list(FOLDS) + ["no_cloudy", "no_sunny"]
VIEWS = ["c80", "c65", "l80", "r80"]
PREFIX, BETA, TOP_K = "mlhead", 30.0, 5


def main():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    rows = load_rows()
    files = [r["file_name"] for r in rows]
    n = len(rows)
    ll = latlon(rows)
    xy = to_xy(ll).to(dev)
    masks = {s: (g.to(dev), q.to(dev)) for s, (g, q) in splits(rows).items()}
    with open(vpr.SAMPLES / "metadata.csv", newline="") as fh:
        samp = list(csv.DictReader(fh))
    sll = torch.tensor([[float(r["Latitude"]), float(r["Longitude"])] for r in samp], dtype=torch.float64)

    photos = {"plain": vpr.load_photos([r["path"] for r in rows], (224, 224), dev)}
    for v in VIEWS:
        photos[v] = torch.empty(n, 3, 224, 224, dtype=torch.uint8, device=dev)
    for i, r in enumerate(rows):
        im = Image.open(r["path"]).convert("RGB")
        for v in VIEWS:
            photos[v][i] = make_view(im, VIEW_SPECS[v])
    sphotos = vpr.load_photos([vpr.SAMPLES / r["file_name"] for r in samp], (224, 224), dev, opener=vpr.pre.load_image)

    net = vpr.load_vpr("megaloc-nolin", dev).eval()

    def load_run(run):
        net.load_state_dict(torch.load(HERE / "ft_runs" / run / "backbone.pth", map_location=dev, weights_only=True))
        return {v: vpr.descriptors(net, photos[v]).to(dev, torch.float32) for v in ["plain"] + VIEWS}

    def similarity(queries, meg, gm):
        """[queries, gallery photos]: each gallery photo's best cosine similarity over its stored versions (int8)."""
        return torch.stack([queries @ int8_roundtrip(meg[v] if gm is None else meg[v][gm]).T
                            for v in ["plain"] + VIEWS]).amax(0)

    out = HERE / "vpr_runs" / "predictions_megaloc_head_224_crops4.csv"
    means = {}
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "file_name", "session", "device", "station", "lat", "lon", "pred_lat", "pred_lon", "error_m",
                    "nearest_gallery_m", "top5_files", "top5_sims"])

        def write(split, queries, truth, S, gfiles, gxy):
            pred = to_latlon(predict_xy(S.double(), gxy, "mean", TOP_K, BETA, None).cpu())
            err = haversine_m(pred, truth)
            near = torch.cdist(to_xy(truth).to(gxy), gxy).amin(1)
            top = S.topk(TOP_K, dim=1)
            for r, t, pr, e, nd, idx, sim in zip(queries, truth.tolist(), pred.tolist(), err.tolist(), near.tolist(),
                                                top.indices.tolist(), top.values.tolist()):
                w.writerow([split, r["file_name"], r.get("session", ""), r.get("device", ""), r.get("station", ""),
                            f"{t[0]:.7f}", f"{t[1]:.7f}", f"{pr[0]:.7f}", f"{pr[1]:.7f}", f"{e:.2f}", f"{nd:.1f}",
                            ";".join(gfiles[i] for i in idx), ";".join(f"{s:.4f}" for s in sim)])
            means[split] = err.mean().item()
            print(f"{split:10s} {len(queries):4d} photos  mean {means[split]:6.2f} m  median {err.median().item():6.2f} m",
                  flush=True)

        for s in SPLITS:
            meg = load_run(f"{PREFIX}_{s}")
            gm, qm = masks[s]
            queries = [r for r, m in zip(rows, qm.tolist()) if m]
            gfiles = [f for f, m in zip(files, gm.tolist()) if m]
            write(s, queries, ll[qm.cpu()], similarity(meg["plain"][qm], meg, gm), gfiles, xy[gm])
        meg = load_run(f"{PREFIX}_all")
        sq = vpr.descriptors(net, sphotos).to(dev, torch.float32)
        write("official10", samp, sll, similarity(sq, meg, None), files, xy)
    print(f"5-fold {sum(means[f] for f in FOLDS) / len(FOLDS):.2f}  holdouts {(means['no_cloudy'] + means['no_sunny']) / 2:.2f}  "
          f"official10 {means['official10']:.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
