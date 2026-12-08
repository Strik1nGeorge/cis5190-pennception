"""The dataset numbers of the report's Data Collection section, recomputed from the public dataset.

Usage (inside this folder, after the photos are in dataset/; see the README's Setup):  python dataset_stats.py
Reads dataset/train/metadata.csv and dataset/val/metadata.csv (file_name, Latitude, Longitude, session, device,
station) and, for the course's 10 sample photos, ../ProjectA/train/metadata.csv. Standard library only.

A station is one stop of one walk, i.e. one (session, device, station): the station names repeat across phones.
Sessions: sunny (Nov 10), cloudy (Nov 13, called overcast in the report) and 1121 (Nov 21, inside the block).
"""
import csv
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT.parent / "ProjectA" / "train" / "metadata.csv"


def haversine(a, b):
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(b[1] - a[1]) / 2) ** 2
    return 2 * 6371000.0 * math.asin(math.sqrt(h))


def load(split):
    with open(ROOT / "dataset" / split / "metadata.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["split"] = split
    return rows


def main():
    rows = load("train") + load("val")
    print(f"photos: {len(rows)}  by split {dict(Counter(r['split'] for r in rows))}  "
          f"by session {dict(Counter(r['session'] for r in rows))}")
    stations = defaultdict(list)
    for r in rows:
        stations[(r["session"], r["device"], r["station"])].append(r)
    loc = {k: (float(v[0]["Latitude"]), float(v[0]["Longitude"])) for k, v in stations.items()}
    split_of = {k: v[0]["split"] for k, v in stations.items()}
    assert all(len({(x["Latitude"], x["Longitude"], x["split"]) for x in v}) == 1 for v in stations.values())
    print(f"stations: {len(stations)}  by split {dict(Counter(split_of.values()))}  "
          f"by session {dict(Counter(k[0] for k in stations))}  (every station has one label and one split)")

    # the same spots on two days: sunny stations with a cloudy station within 6 m
    cloudy = [ll for k, ll in loc.items() if k[0] == "cloudy"]
    near = [min(haversine(ll, c) for c in cloudy) for k, ll in loc.items() if k[0] == "sunny"]
    within = [d for d in near if d <= 6.0]
    print(f"sunny stations with a cloudy station within 6 m: {len(within)} of {len(near)}; "
          f"their labels are a median of {statistics.median(within):.1f} m apart")

    # spacing between consecutive stations of one walk (same session and phone, consecutive station numbers)
    walks = defaultdict(list)
    for (session, device, station), ll in loc.items():
        walks[(session, device)].append((int(re.sub(r"\D", "", station)), ll))
    gaps = []
    for v in walks.values():
        v.sort()
        gaps += [haversine(v[i][1], v[i + 1][1]) for i in range(len(v) - 1) if v[i + 1][0] == v[i][0] + 1]
    print(f"spacing between consecutive stations: median {statistics.median(gaps):.1f} m over {len(gaps)} gaps")

    # the split by place
    val = [ll for k, ll in loc.items() if split_of[k] == "val"]
    train = [ll for k, ll in loc.items() if split_of[k] == "train"]
    print(f"closest training station to a validation station: {min(haversine(a, b) for a in val for b in train):.2f} m")

    # the course's 10 sample photos against our stations, before and after the Nov 21 session
    if not SAMPLES.exists():
        print(f"({SAMPLES} not found: skipping the course's sample photos)")
        return
    with open(SAMPLES, newline="", encoding="utf-8") as f:
        samples = [(r["file_name"], (float(r["Latitude"]), float(r["Longitude"]))) for r in csv.DictReader(f)]
    first = [ll for k, ll in loc.items() if k[0] in ("sunny", "cloudy")]
    before = sorted(min(haversine(s, ll) for ll in first) for _, s in samples)
    after = sorted(min(haversine(s, ll) for ll in loc.values()) for _, s in samples)
    print("course samples, distance to our nearest station (m):")
    print("  with the Nov 10 and Nov 13 stations only:", " ".join(f"{d:.0f}" for d in before))
    print("  with all stations:                       ", " ".join(f"{d:.1f}" for d in after))


if __name__ == "__main__":
    main()
