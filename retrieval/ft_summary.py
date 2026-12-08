"""Table of training runs (train.py; README steps 3 and 5), one row per prefix given to logs/queue_ft.sh.

Usage (inside CIS5190_519_Dataset/retrieval):  python ft_summary.py d224 mlhead ml2blk ml224 [--curves]
"before" is each run's own measurement before the first update (bf16, so it can differ from wise_eval.py's a = 0 by
~0.1 m);
"after" is retrieval with the fine-tuned backbone (fp32).
--curves adds the 5-fold mean error before each epoch (bf16) and after the last one (fp32): the curves of the
report's Figure 2, left.
"""
import json
import sys

from common import FOLDS, HERE

SPLITS = list(FOLDS) + ["no_cloudy", "no_sunny"]


def main():
    print(f"{'run':16s} {'':10s}" + "".join(f"{s:>8s}" for s in FOLDS) + f"{'5-fold':>9s}{'cloudy':>9s}{'sunny':>8s}{'c+s':>8s}"
          + "   >50 m share per split")
    curves = "--curves" in sys.argv[1:]
    for prefix in (a for a in sys.argv[1:] if not a.startswith("--")):
        res = {}
        for s in SPLITS:
            f = HERE / "ft_runs" / f"{prefix}_{s}" / "result.json"
            if f.exists():
                with open(f, encoding="utf-8") as fh:
                    res[s] = json.load(fh)
        table = [("before", lambda r: r["val_curve_bf16"][0], None), ("after", lambda r: r["val"]["mean"], "val")]
        for label, get, key in table:
            v = {s: get(r) for s, r in res.items()}
            cell = lambda s: f"{v[s]:8.2f}" if s in v else f"{'-':>8s}"
            five = f"{sum(v[s] for s in FOLDS) / 5:9.2f}" if all(s in v for s in FOLDS) else f"{'-':>9s}"
            both = f"{(v['no_cloudy'] + v['no_sunny']) / 2:8.2f}" if "no_cloudy" in v and "no_sunny" in v else f"{'-':>8s}"
            line = f"{prefix:16s} {label:10s}" + "".join(cell(s) for s in FOLDS) + five + cell("no_cloudy") + cell("no_sunny") + both
            if key:
                line += "   " + " ".join(f"{100 * res[s][key]['over_50m']:.1f}%" for s in SPLITS if s in res)
            print(line)
        if curves and all(s in res for s in FOLDS):
            epochs = min(len(res[s]["val_curve_bf16"]) for s in FOLDS)
            curve = [sum(res[s]["val_curve_bf16"][e] for s in FOLDS) / 5 for e in range(epochs)]
            after = sum(res[s]["val"]["mean"] for s in FOLDS) / 5
            print(f"{prefix:16s} 5-fold mean after 0..{epochs} epochs: " + " ".join(f"{c:.2f}" for c in curve) + f" {after:.2f}")


if __name__ == "__main__":
    main()
