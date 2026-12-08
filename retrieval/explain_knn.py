"""Show how the final model turns a photo into coordinates: the 5 most similar gallery photos, their weights, and the
weighted average of their coordinates. Uses the fold-0 check copy of the final model (gallery = dataset/train only), so
the val photos it is run on are not in its gallery.

Usage (inside retrieval/, once build_vpr_views.py has written checks/megaloc_head_224_crops4_fold0):
  python explain_knn.py PHOTOS_CSV
PHOTOS_CSV lists photos of dataset/val with the columns file_name, Latitude, Longitude (only the file's name is used, a
folder in front of it is ignored), e.g. ../dataset/val/metadata.csv for every fold-0 validation photo. Run it on CPU:
with a GPU build of torch, hide the GPU (CUDA_VISIBLE_DEVICES=-1), because the photo tensors stay on the CPU.
"""
import csv
import importlib.util
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent  # retrieval/
ROOT = HERE.parent  # the folder that holds dataset/
PKG = HERE / "checks" / "megaloc_head_224_crops4_fold0"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def haversine(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371000.0 * math.asin(math.sqrt(h))


pkg = load(PKG / "model.py", "pkg_model")
pre = load(PKG / "preprocess.py", "pkg_pre")
net = pkg.get_model().model.eval()
with open(ROOT / "dataset" / "train" / "metadata.csv", newline="") as f:
    gallery = list(csv.DictReader(f))
assert len(gallery) == pkg.GALLERY_SIZE == net.gallery_latlon.shape[0]
assert all(abs(float(gallery[i]["Latitude"]) - net.gallery_latlon[i, 0].item()) < 1e-9 for i in range(len(gallery)))
print(f"gallery: {len(gallery)} photos x {len(pkg.VIEWS)} versions {pkg.VIEWS}, top {pkg.TOP_K}, beta {pkg.BETA:g}")

tf = pre.get_inference_transform()
with open(sys.argv[1], newline="", encoding="utf-8-sig") as f:
    demo = list(csv.DictReader(f))
for d in demo:
    path = ROOT / "dataset" / "val" / Path(d["file_name"]).name  # rebuilt from the file name
    x = tf(pre.load_image(path)).unsqueeze(0)
    with torch.no_grad():
        q = net.nets[0](x)  # the photo's descriptor
        per_view = torch.stack([(q @ net.gallery_feats0[v].float().T * net.gallery_inv_norm0[v])[0]
                                for v in range(len(pkg.VIEWS))])  # cosine similarity to every stored version
        best, view = per_view.max(0)
        top = best.topk(pkg.TOP_K)
        w = torch.softmax(pkg.BETA * top.values.double(), 0)
        pred = (w.unsqueeze(-1) * net.gallery_latlon[top.indices]).sum(0)
        assert torch.allclose(pred, net(x)[0])  # same as the model's own forward pass
    truth = (float(d["Latitude"]), float(d["Longitude"]))
    print(f"\n{Path(d['file_name']).name}  (true location {truth[0]:.7f}, {truth[1]:.7f})")
    for j in range(pkg.TOP_K):
        i = top.indices[j].item()
        print(f"  {j + 1}. {gallery[i]['file_name']:<24} best version {pkg.VIEWS[view[i]]:<5} "
              f"similarity {top.values[j]:.3f}  weight {w[j]:.3f}  "
              f"{haversine(net.gallery_latlon[i].tolist(), truth):6.1f} m from the true location")
    print(f"  prediction {pred[0]:.7f}, {pred[1]:.7f}  ->  error {haversine(pred.tolist(), truth):.1f} m")
