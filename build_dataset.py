"""Build the training-ready dataset from manifest.csv.

Usage:  uv run --no-project --with pillow python build_dataset.py     (inside 519_Dataset, after build_manifest.py)
Writes  dataset/train/ and dataset/val/: upright JPEGs (short side 448 px, EXIF removed) and a metadata.csv in the
        official format (file_name, Latitude, Longitude) plus session, device, station.

Label:  the station label (lat_station, lon_station), shared by every view of a station.
Split:  by place. The region is cut into 15 m cells and about one cell in five is validation. A station within
        6 m of a validation station (the same spot in another session, just across a cell edge) goes to
        validation too, so no training station is closer than 6 m to a validation station. Validation therefore
        measures filling in between neighbouring stations of the same walks, not a new area or a new day.
        Stations near a cell edge can change side when a label is corrected or a new walk passes close by.
Left out: photos flagged odd_orientation, low_detail or blocked in the manifest.
Raw files are not touched. JPEGs left in dataset/train or dataset/val by an earlier run and no longer wanted
are removed.
"""
import csv
import math
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageOps

SHORT_SIDE = 448
CELL_M = 15
VAL_EVERY = 5  # about one cell in five is validation
SAME_SPOT_M = 6
EXCLUDE = {"odd_orientation", "low_detail", "blocked"}


def convert(job):
    src, dst = job
    im = Image.open(src)
    im.draft("RGB", (SHORT_SIDE, SHORT_SIDE))  # decode at reduced size, still >= SHORT_SIDE on both sides
    im = ImageOps.exif_transpose(im).convert("RGB")
    k = SHORT_SIDE / min(im.size)
    im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS).save(dst, quality=90)


def local_xy(lat, lon):
    """Metres east and north of the middle of the block."""
    return (float(lon) + 75.1915) * 85340, (float(lat) - 39.9517) * 111320


def val_stations(pos, fold=0):
    """Stations (keys of pos, a dict station -> local_xy) held out for validation.
    Fold 0 is the split written to dataset/; folds 1-4 hold out the other cells, for cross-validation."""
    val = {k for k, (x, y) in pos.items() if zlib.crc32(f"{int(x // CELL_M)},{int(y // CELL_M)}".encode()) % VAL_EVERY == fold}
    while True:
        near = {k for k in pos if k not in val and any(math.dist(pos[k], pos[v]) < SAME_SPOT_M for v in val)}
        if not near:
            return val
        val |= near


if __name__ == "__main__":
    rows = list(csv.DictReader(open("manifest.csv")))
    dropped = [r["orig_path"] for r in rows if EXCLUDE & set(r["flags"].split(";"))]
    rows = [r for r in rows if r["orig_path"] not in dropped]
    print(f"left out {len(dropped)} flagged photos: {dropped}")
    key = lambda r: (r["session"], r["device"], r["station"])
    pos = {key(r): local_xy(r["lat_station"], r["lon_station"]) for r in rows}
    val = val_stations(pos)

    out = {s: Path("dataset") / s for s in ("train", "val")}
    meta = {s: [] for s in out}
    jobs = []
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)
    for r in rows:
        split = "val" if key(r) in val else "train"
        jobs.append((r["orig_path"], out[split] / r["new_name"]))
        meta[split].append({"file_name": r["new_name"], "Latitude": r["lat_station"], "Longitude": r["lon_station"],
                            "session": r["session"], "device": r["device"], "station": r["station"]})

    with Pool() as pool:
        pool.map(convert, jobs, chunksize=8)

    for s, d in out.items():
        keep = {m["file_name"] for m in meta[s]}
        stale = [p for p in d.glob("*.jpg") if p.name not in keep]
        for p in stale:
            p.unlink()
        with open(d / "metadata.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(meta[s][0]))
            wr.writeheader()
            wr.writerows(meta[s])
        print(f"{s}: {len(meta[s])} photos, {len({(m['session'], m['device'], m['station']) for m in meta[s]})} stations, "
              f"by session {dict(sorted(Counter(m['session'] + '/' + m['device'] for m in meta[s]).items()))}, removed {len(stale)} stale")
    gap = min(math.dist(pos[v], pos[t]) for v in val for t in pos if t not in val)
    print(f"closest train station to any validation station: {gap:.1f} m")
