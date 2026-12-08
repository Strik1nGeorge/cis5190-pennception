"""Basic checks for a folder of raw iPhone JPEGs: integrity, EXIF/GPS, station grouping.

Usage:  uv run --no-project --with pillow --with numpy --with matplotlib python check_raw.py Sunny/A
Writes  <folder>_check.csv (one row per photo) and <folder>_check.png (GPS map) next to the folder.
"""
import csv
import hashlib
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import ExifTags, Image

BBOX = (39.9498, 39.9535, -75.1932, -75.1893)  # loose box around the red test region
STATION_GAP_S = 8  # a pause this long between shots starts a new station


def dms(v, ref):
    d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return -d if ref in ("S", "W") else d


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(h))


folder = Path(sys.argv[1])
rows = []
for p in sorted(folder.iterdir()):
    if p.suffix.lower() not in (".jpg", ".jpeg"):
        continue
    im = Image.open(p)
    ex = im.getexif()
    E = ex.get_ifd(ExifTags.IFD.Exif)
    G = {ExifTags.GPSTAGS.get(k, k): v for k, v in ex.get_ifd(ExifTags.IFD.GPSInfo).items()}
    w, h = im.size
    im.draft("L", (w // 4, h // 4))  # fast reduced decode; also proves the file decodes
    g = np.asarray(im.convert("L"), dtype=np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    dt = datetime.strptime(E[36867], "%Y:%m:%d %H:%M:%S")  # DateTimeOriginal
    has_gps = "GPSLatitude" in G
    rows.append({
        "file": p.name,
        "sha1": hashlib.sha1(p.read_bytes()).hexdigest(),
        "time": dt.isoformat(sep=" ") + "." + str(E.get(37521, "0")),  # + SubSecTimeOriginal
        "model": ex.get(272),
        "focal35": E.get(41989),
        "zoom": float(E[41988]) if 41988 in E else "",
        "orientation": ex.get(274),
        "width": w,
        "height": h,
        "lat": dms(G["GPSLatitude"], G["GPSLatitudeRef"]) if has_gps else "",
        "lon": dms(G["GPSLongitude"], G["GPSLongitudeRef"]) if has_gps else "",
        "h_err_m": round(float(G["GPSHPositioningError"]), 1) if "GPSHPositioningError" in G else "",
        "heading": round(float(G["GPSImgDirection"]), 1) if "GPSImgDirection" in G else "",
        "speed_kmh": round(float(G["GPSSpeed"]), 2) if "GPSSpeed" in G else "",
        "sharpness": round(float(lap.var()), 1),
        "brightness": round(float(g.mean()), 1),
        "_dt": dt,
    })

rows.sort(key=lambda r: r["time"])

# stations: consecutive shots separated by less than STATION_GAP_S
station = 0
for i, r in enumerate(rows):
    if i and (r["_dt"] - rows[i - 1]["_dt"]).total_seconds() >= STATION_GAP_S:
        station += 1
    r["station"] = station
groups = {}
for r in rows:
    groups.setdefault(r["station"], []).append(r)
for g_rows in groups.values():
    pts = [(r["lat"], r["lon"]) for r in g_rows if r["lat"] != ""]
    mlat, mlon = (float(np.median([a for a, _ in pts])), float(np.median([b for _, b in pts]))) if pts else ("", "")
    for k, r in enumerate(g_rows):
        r["view"] = k
        r["station_lat"], r["station_lon"] = mlat, mlon
        r["off_m"] = round(hav(r["lat"], r["lon"], mlat, mlon), 1) if r["lat"] != "" else ""

out_csv = folder.with_name(folder.name + "_check.csv")
cols = [c for c in rows[0] if c != "_dt"]
with open(out_csv, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    wr.writeheader()
    wr.writerows(rows)

# ---- summary ----
n = len(rows)
gps = [r for r in rows if r["lat"] != ""]
print(f"photos: {n}   time: {rows[0]['time']} -> {rows[-1]['time']}")
print("dates:", dict(Counter(r["time"][:10] for r in rows)))
print("duplicate content:", n - len({r["sha1"] for r in rows}))
print("model:", dict(Counter(r["model"] for r in rows)))
print("focal35 (24 = 1x):", dict(Counter(r["focal35"] for r in rows)), "| digital zoom:", sum(1 for r in rows if r["zoom"] not in ("", 1.0)))
print("orientation (6 = upright portrait):", dict(Counter(r["orientation"] for r in rows)))
print("size:", dict(Counter((r["width"], r["height"]) for r in rows)))
print(f"GPS present: {len(gps)}/{n}   outside loose box: {[r['file'] for r in gps if not (BBOX[0] <= r['lat'] <= BBOX[1] and BBOX[2] <= r['lon'] <= BBOX[3])]}")
herr = np.array([r["h_err_m"] for r in gps if r["h_err_m"] != ""])
print(f"h_err_m: median {np.median(herr):.1f}  p90 {np.percentile(herr, 90):.1f}  max {herr.max():.1f}  (>15 m: {(herr > 15).sum()})")
spd = np.array([r["speed_kmh"] for r in gps if r["speed_kmh"] != ""])
print(f"speed_kmh: median {np.median(spd):.2f}  moving (>1.5): {(spd > 1.5).sum()}")
sizes = Counter(len(v) for v in groups.values())
print(f"stations: {len(groups)}   photos per station: {dict(sorted(sizes.items()))}")
print("stations not of size 8:", [(s, len(v), v[0]["file"], v[-1]["file"]) for s, v in groups.items() if len(v) != 8])
off = np.array([r["off_m"] for r in gps])
print(f"offset from station median: median {np.median(off):.1f} m  p90 {np.percentile(off, 90):.1f}  max {off.max():.1f}")
print("photos >8 m from their station median:", [(r["file"], r["station"], r["off_m"]) for r in gps if r["off_m"] > 8])
step = [hav(groups[s][0]["station_lat"], groups[s][0]["station_lon"], groups[s + 1][0]["station_lat"], groups[s + 1][0]["station_lon"]) for s in range(len(groups) - 1)]
print(f"spacing between consecutive stations: median {np.median(step):.1f} m  min {min(step):.1f}  max {max(step):.1f}")
print("lowest sharpness:", [(r["file"], r["sharpness"]) for r in sorted(rows, key=lambda r: r["sharpness"])[:8]])
print("darkest / brightest:", [(r["file"], r["brightness"]) for r in sorted(rows, key=lambda r: r["brightness"])[:3]],
      [(r["file"], r["brightness"]) for r in sorted(rows, key=lambda r: -r["brightness"])[:3]])

# ---- map ----
fig, ax = plt.subplots(figsize=(8, 9))
ax.scatter([r["lon"] for r in gps], [r["lat"] for r in gps], s=6, c="0.7", label="per-photo GPS")
st = [v[0] for v in groups.values() if v[0]["station_lat"] != ""]
sc = ax.scatter([r["station_lon"] for r in st], [r["station_lat"] for r in st], s=28, c=[r["station"] for r in st], cmap="viridis", label="station median")
for r in st[::5]:
    ax.annotate(str(r["station"]), (r["station_lon"], r["station_lat"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_aspect(1 / math.cos(math.radians(39.9517)))
ax.ticklabel_format(useOffset=False)
ax.set_xlabel("longitude")
ax.set_ylabel("latitude")
ax.set_title(f"{folder}: {n} photos, {len(groups)} stations (colour = walk order)")
ax.legend(loc="best")
fig.colorbar(sc, ax=ax, shrink=0.6, label="station index")
fig.savefig(folder.with_name(folder.name + "_check.png"), dpi=130, bbox_inches="tight")
print("wrote", out_csv, "and", folder.with_name(folder.name + "_check.png"))
