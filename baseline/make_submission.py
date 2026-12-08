"""Package one train_local.py run as the three files the leaderboard needs.

Usage (inside baseline/):
  python make_submission.py aug
Reads   label_stats from runs/<name>/result.json, and runs/<name>/model.pth
Writes  submissions/<name>/model.py      <- the baseline model.py with its two copies of the coordinate means and
                                            standard deviations replaced by this run's
        submissions/<name>/preprocess.py <- copied unchanged
        submissions/<name>/model.pth     <- copied unchanged
The official evaluator never calls Model._load_weights and only uses the statistics written in __init__, so they have
to be written into model.py (project PDF section 2.3.1: "hard code the stats in your model.py").
"""
import json
import re
import shutil
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
name = sys.argv[1]
run = here / "runs" / name
stats = json.load(open(run / "result.json", encoding="utf-8"))["label_stats"]
if not (run / "model.pth").exists():
    raise SystemExit(f"{run / 'model.pth'} not found: only fold 0 and --all runs save weights")

with open(here / "model.py", encoding="utf-8", newline="") as f:  # newline="" keeps the original line endings
    src = f.read()
count = 0
for key in ("lat_mean", "lat_std", "lon_mean", "lon_std"):
    src, n = re.subn(rf"({key}=)-?[0-9.eE+-]+", rf"\g<1>{stats[key]!r}", src)
    count += n
assert count == 8, f"expected 2 places x 4 statistics in model.py, replaced {count}"

out = here / "submissions" / name
out.mkdir(parents=True, exist_ok=True)
with open(out / "model.py", "w", encoding="utf-8", newline="") as f:
    f.write(src)
shutil.copy2(here / "preprocess.py", out / "preprocess.py")
shutil.copy2(run / "model.pth", out / "model.pth")
print(f"wrote {out} with label_stats {stats}")
