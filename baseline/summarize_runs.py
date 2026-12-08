"""Summarise the result.json of every run in runs/ as one Markdown table (the run table of section 9 of the guide).

Usage (inside baseline/):
  python summarize_runs.py            # every run in runs/
  python summarize_runs.py aug aug_f1 # only these runs
runs/pre1121/ (old results from before the 11/21 photos were added) is skipped, since it has no result.json of its own.
"""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
names = sys.argv[1:] or sorted(p.name for p in (here / "runs").iterdir() if (p / "result.json").exists())


def split_of(a):
    if a.get("all"):
        return "all photos (no validation)"
    if a.get("holdout"):
        return f"session holdout {a['holdout']}"
    return f"location fold {a.get('fold', 0)}"


def recipe_of(a):
    sched = "cosine" if a.get("cosine") else "StepLR"
    return f"{a['epochs']} epochs, lr {a['lr']:g}, {sched}, " + ("augmented" if a.get("aug") else "no augmentation")


print("| Run | Validation | Recipe | Train/val photos | Val error (m) | Median (m) | Predicting the train mean (m) | Best epoch | "
      "By session/device (m) |")
print("|---|---|---|---|---|---|---|---|---|")
for name in names:
    r = json.load(open(here / "runs" / name / "result.json", encoding="utf-8"))
    a = r["args"]
    if r.get("val_m") is None:
        print(f"| {name} | {split_of(a)} | {recipe_of(a)} | {r['train_photos']}/0 | — | — | — | — | — |")
        continue
    best = min(r["history"], key=lambda h: h["val_m"])
    folders = ", ".join(f"{k} {v:.1f}" for k, v in r["val_m_by_folder"].items())
    print(f"| {name} | {split_of(a)} | {recipe_of(a)} | {r['train_photos']}/{r['val_photos']} | {r['val_m']:.2f} | "
          f"{r['val_median_m']:.2f} | {r['val_m_if_predicting_train_mean']:.1f} | epoch {best['epoch']}: {best['val_m']:.1f} | {folders} |")
