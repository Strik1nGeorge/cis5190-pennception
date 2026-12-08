"""When does the final model fail, and how much does the way the top matches are combined matter? Reproduces the numbers
and Figure 4 of the report's Exploratory Components from the final model's per-photo predictions
(vpr_runs/predictions_megaloc_head_224_crops4.csv, written by final_predictions.py). No GPU, photos or weights needed:
every photo appears as a query in at least one split, so the CSV also gives the coordinates of every gallery photo.

  1. The 5 location folds pooled: every photo's prediction from the fold that holds it out (2,109 predictions).
  2. Error against the distance from the photo's true location to the nearest gallery photo of its fold, and against
     the gallery density around it (gallery photos within 20 m; Figure 4, left).
  3. Error against the model's own confidence: the top-1 similarity, i.e. the score the model ranks by (for each gallery
     photo, the best cosine similarity over its 5 stored versions; Figure 4, right).
  4. The course's 10 sample photos (another year and phone), with all our photos as the gallery.
  5. Ablation of how the top matches are combined, with the same top-5 matches: the single nearest neighbour, plain
     averages, and the softmax(30 * similarity) weights of the final model. The coordinates are averaged in degrees
     here (final_predictions.py averages in metres), which moves each prediction by less than 0.1 m.
Rank correlations are Spearman's rho (Pearson correlation of the ranks).

Usage (inside retrieval/):
  python failure_analysis.py [PREDICTIONS_CSV]
PREDICTIONS_CSV can be any file with the same columns.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "vpr_runs" / "predictions_megaloc_head_224_crops4.csv"
R = 6371000.0  # metres, as in the course's evaluator
BINS, BIN_LABELS = [6, 8, 12, 20, float("inf")], ["6-8 m", "8-12 m", "12-20 m", "20+ m"]


def spearman(a, b):
    return a.rank().corr(b.rank())


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def gallery_density(df, folds, radius=20.0):
    """Gallery photos within `radius` metres of each 5-fold query; the gallery of a fold is every photo it does not hold out."""
    photos = df[df["split"] != "official10"].drop_duplicates("file_name")[["file_name", "lat", "lon"]]
    counts = pd.Series(0, index=folds.index)
    for _, g in folds.groupby("split"):
        gal = photos[~photos.file_name.isin(set(g.file_name))]
        for idx, row in g.iterrows():
            counts[idx] = int((haversine(row.lat, row.lon, gal.lat.values, gal.lon.values) <= radius).sum())
    return counts


def main():
    df = pd.read_csv(CSV)
    sims = np.array(df["top5_sims"].str.split(";").tolist(), dtype=float)
    df["top1"] = sims[:, 0]
    folds = df[df["split"].str.startswith("fold")].copy()
    n = len(folds)
    print(f"5 folds pooled: {n} predictions, mean error {folds.error_m.mean():.2f} m, "
          f"median {folds.error_m.median():.2f} m, over 50 m: {(folds.error_m > 50).sum()} ({(folds.error_m > 50).mean():.1%})")
    per_photo = folds.file_name.value_counts()
    print(f"({len(per_photo)} photos; {(per_photo > 1).sum()} of them are queries in more than one fold, because a held-out "
          f"station takes the stations within 6 m with it)")

    print("\nError by distance to the nearest gallery photo:")
    folds["dist_bin"] = pd.cut(folds.nearest_gallery_m, BINS, right=False, labels=BIN_LABELS)
    t = folds.groupby("dist_bin", observed=True).error_m.agg(photos="size", mean_error="mean", median_error="median")
    print(t.round(1).to_string())
    print(f"(no photo is closer than {folds.nearest_gallery_m.min():.1f} m to a gallery photo of its fold)")
    print(f"Spearman rho, nearest-gallery distance vs error: {spearman(folds.nearest_gallery_m, folds.error_m):.2f}")

    folds["n20"] = gallery_density(df, folds)
    print(f"\nGallery density (gallery photos within 20 m): Spearman rho with error {spearman(folds.n20, folds.error_m):.2f}, "
          f"with nearest-gallery distance {spearman(folds.n20, folds.nearest_gallery_m):.2f}")
    print("Mean error by distance bin, queries at or below vs above the bin's median density (Figure 4, left):")
    for b, g in folds.groupby("dist_bin", observed=True):
        med = g.n20.median()
        lo, hi = g[g.n20 <= med], g[g.n20 > med]
        hi_txt = f"{hi.error_m.mean():5.1f} m (n={len(hi)})" if len(hi) else "   -- (n=0)"
        print(f"  {b:>7s}: median {med:3.0f} photos; at or below {lo.error_m.mean():5.1f} m (n={len(lo)}), above {hi_txt}")

    print("\nError by confidence (top-1 similarity), in fifths of the predictions (Figure 4, right):")
    fifth = pd.qcut(folds.top1, 5, labels=["1 (least confident)", "2", "3", "4", "5 (most confident)"])
    t = folds.groupby(fifth, observed=True).agg(photos=("error_m", "size"), top1_from=("top1", "min"),
                                                mean_error=("error_m", "mean"),
                                                over_25m=("error_m", lambda e: (e > 25).mean()))
    t["over_25m"] = (100 * t["over_25m"]).round(0).astype(int).astype(str) + "%"
    print(t.round({"top1_from": 3, "mean_error": 1}).to_string())
    keep = folds[folds.top1 >= folds.top1.quantile(0.2)]
    print(f"Answering only the 80% most confident: mean error {keep.error_m.mean():.2f} m "
          f"({len(keep)} predictions; all: {folds.error_m.mean():.2f} m)")
    print(f"Spearman rho, top-1 similarity vs error: {spearman(folds.top1, folds.error_m):.2f}")

    print("\nThe course's 10 sample photos:")
    s = df[df["split"] == "official10"].sort_values("error_m", ascending=False)
    print(s[["file_name", "error_m", "nearest_gallery_m", "top1"]].round(2).to_string(index=False))
    off = s[s.error_m > 10]
    print(f"mean error {s.error_m.mean():.2f} m; {len(off)} of {len(s)} are more than 10 m off "
          f"({off.error_m.min():.1f}-{off.error_m.max():.1f} m), although their nearest gallery photo is "
          f"{off.nearest_gallery_m.min():.1f}-{off.nearest_gallery_m.max():.1f} m away")

    print("\nHow the top matches are combined (same top-5 matches; 5-fold = mean of the 5 fold means, holdouts = mean of"
          " cloudy and sunny):")
    photos = df[df["split"] != "official10"].drop_duplicates("file_name").set_index("file_name")
    files = df["top5_files"].str.split(";")
    lat = np.array([[photos.at[f, "lat"] for f in fs] for fs in files])
    lon = np.array([[photos.at[f, "lon"] for f in fs] for fs in files])
    rules = {"top 1 (nearest neighbour)": (1, None), "top 3, plain average": (3, None), "top 3, softmax(30 sim)": (3, 30.0),
             "top 5, plain average": (5, None), "top 5, softmax(30 sim) (final)": (5, 30.0)}
    print(f"  {'rule':32s} {'5-fold':>7s} {'holdouts':>9s} {'10 samples':>11s} {'5-fold >50 m':>13s}")
    for name, (k, beta) in rules.items():
        w = np.ones((len(df), k)) if beta is None else np.exp(beta * (sims[:, :k] - sims[:, :1]))
        w /= w.sum(1, keepdims=True)
        err = pd.Series(haversine(df.lat.values, df.lon.values, (w * lat[:, :k]).sum(1), (w * lon[:, :k]).sum(1)), index=df.index)
        fold_err = err[df.split.str.startswith("fold")]
        five_fold = fold_err.groupby(df.split).mean().mean()
        holdouts = err[df.split.isin(["no_cloudy", "no_sunny"])].groupby(df.split).mean().mean()
        print(f"  {name:32s} {five_fold:7.2f} {holdouts:9.2f} {err[df.split == 'official10'].mean():11.2f} "
              f"{100 * (fold_err > 50).mean():12.1f}%")


if __name__ == "__main__":
    main()
