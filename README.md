# Image2GPS: code of team Pennception

CIS 4190/5190 (Fall 2026), Project A. This repository holds the code of our final model and of the experiments in our report: data checks, training, packaging for the leaderboard, local evaluation, the exploratory components and the video demo. Our photos are public on Hugging Face: https://huggingface.co/datasets/Muggle-ZzzH/penn-image2gps-pennception. Weights are not stored here; see "Weights".

## Final model

`megaloc_head_224_crops4` scores **8.64 m** on the leaderboard (course baseline: 63.41 m). Its `model.py` and `preprocess.py` are in `submission/megaloc_head_224_crops4/`, exactly as submitted.

- **Regression by retrieval.** MegaLoc, a published place-recognition network (a DINOv2 ViT-B/14 backbone with a SALAD aggregation head), turns a 224×224 photo into a 16,640-d descriptor. The test photo is compared with our 1,696 photos by cosine similarity, and the coordinates of the 5 most similar photos are averaged with softmax(30 × similarity) weights. This is a k-nearest-neighbour regression over our labelled photos.
- **Trained on our photos.** MegaLoc's aggregation head and final norm are trained on all 1,696 photos with a soft-label NCA loss (beta 30, tau 25 m; AdamW, learning rate 2e-5, 10 epochs, about 1.3 minutes on one GPU). The transformer blocks stay frozen, so 1.5 M of the 88.1 M parameters are trained.
- **Multi-crop gallery.** Each gallery photo is stored in 5 versions: the photo itself, its central 80% and 65%, and its left and right 80%. A gallery photo scores with its best version. Every version is cut from the stored 448×597 photo and resized down to 224×224. The gallery descriptors are stored as int8.
- **Project rules.** `preprocess.py` resizes every photo to 224×224. Inference runs on CPU at about 0.13 s per photo. All weights are in one `model.pth` (317 MB).

## Results

Mean haversine error in metres; every model takes 224×224 inputs. The 5-fold, holdout and 10-sample columns are our local validation (see "Evaluation protocol"); the leaderboard is the hidden test set.

| Step | Model | Package | 5-fold | Holdouts | 10 samples | Leaderboard |
|---|---|---|---|---|---|---|
| 1 | Direct regression: ResNet-18 as in the course baseline, trained on our photos | `aug` | 38.87 | 53.90 | 38.83 | 58.18 |
| 2 | Retrieval with pretrained DINOv2 ViT-B/14 features | `dinov2_b_224` | 27.84 | 14.30 | 7.67 | 31.91 |
| 3 | DINOv2's last 4 blocks trained on our photos, weights averaged 1:1 with the published ones | `dinov2_b_ft_224` | 20.89 | 7.70 | 8.65 | 19.58 |
| 4 | Retrieval with MegaLoc, pretrained weights | `megaloc_224` | 15.69 | 4.39 | 7.63 | 9.20 |
| 5 | MegaLoc with its aggregation head trained on our photos | `megaloc_head_224` | 15.26 | 4.22 | 8.05 | 8.71 |
| **6** | **+ 4 crops per gallery photo (final)** | `megaloc_head_224_crops4` | **14.84** | **4.22** | **8.24** | **8.64** |
| | Step 6 with BoQ as a second network (612 MB) | `megaloc_head_boq_224_crops4` | 14.84 | 3.98 | 7.39 | 7.53 |

Among the models trained on our photos, the final model has the lowest 5-fold error. Adding BoQ does not lower the 5-fold error and doubles the weights file, so we kept the single network.

## Which script gives which result

Scripts are in `retrieval/` unless a folder is given.

| In the report | Script |
|---|---|
| Data Collection: photos and stations per split and session, 61 of 67 stations revisited, labels 3.1 m apart, 11.0 m spacing | `dataset_stats.py` |
| Station grouping at pauses of 8 s and the spacing check of the raw photos | `check_raw.py` |
| The split by place (15 m cells, 6 m rule), the 5 folds and the session holdouts | `build_dataset.py` (`val_stations`), `common.py` (`splits`) |
| Table 1: ResNet-18 regression | `baseline/train_local.py`, `baseline/summarize_runs.py`, `baseline/make_submission.py` |
| Table 1 and Table 2: DINOv2, pretrained and trained on our photos | `train.py`, `wise_eval.py`, `build_submission.py` |
| A linear regression head on the DINOv2 features (5-fold 41.91 m) | `dinov2_regress.py` |
| Table 1 and Table 2: MegaLoc and BoQ (ViT-B/14) with pretrained weights | `vpr.py`, `build_vpr_submission.py` |
| Figure 2, left: training the head only, or the head with 2 or 4 blocks | `train.py`, `ft_summary.py --curves` |
| Table 1: MegaLoc with its head trained, with and without crops and BoQ; Table 2: BoQ with ResNet-50, alone and as a second network (+0.55 m on 5-fold) | `cnn_vpr.py`, `partner_eval.py` (the table it prints uses each model's best beta; the beta 30 values of Table 2 are in `vpr_runs/partner_eval_mlhead.json`) |
| The final package and its fold-0 check | `build_vpr_views.py` |
| The final model's local validation and per-photo predictions | `final_predictions.py` |
| Two extra 2× zoom crops (0.29 m better on 5-fold) | `gallery_aug.py` |
| Re-ranking and other inference-only variants | `rerank_eval.py` |
| Exploratory analysis (coverage, confidence, the 10 samples), the weighting ablation, Figure 4 | `failure_analysis.py` |
| Figure 5: two example predictions | `explain_knn.py`, `make_examples_fig.py` |
| Video demo | `demo/run_demo.py` |

## Files

```
build_dataset.py           the split rule (val_stations); the other scripts import it (see Setup before running it)
dataset_stats.py           the dataset numbers of the report, recomputed from dataset/
check_raw.py               checks a folder of raw phone photos: EXIF and GPS fields, stations, station spacing
baseline/                  step 1: direct regression
  train_local.py           Jiahao's training script: ResNet-18 with --fold / --holdout / --aug
  model.py preprocess.py   the course baseline's two files with our small changes (label statistics, EXIF rotation)
  make_submission.py summarize_runs.py logs/queue_*.sh
                           packaging, the table of runs, the queued runs (folds 1-4, session holdouts)
retrieval/                 steps 2-6: regression by retrieval
  common.py evaluate.py    data loading, splits, haversine distance; the kNN prediction rule (top k, softmax weights)
  train.py                 trains DINOv2 (step 3) or MegaLoc (step 5) on our photos with the soft-label NCA loss
  logs/queue_ft.sh         runs one training setting on each of the 7 validation splits
  ft_summary.py wise_eval.py
                           table and curves of the training runs; trained weights averaged with the published ones
  build_submission.py dinov2_regress.py
                           the DINOv2 packages; a linear regression head on the DINOv2 features
  vpr.py build_vpr_submission.py
                           place-recognition models (MegaLoc, BoQ) and their packages
  gallery_aug.py           the gallery crops (the other scripts import them); 4 against 6 crops with MegaLoc + BoQ
  build_vpr_views.py       builds the final package, and the package with BoQ
  final_predictions.py failure_analysis.py explain_knn.py make_examples_fig.py
                           the final model: local validation, per-photo predictions, failure analysis, example figure
  cnn_vpr.py partner_eval.py rerank_eval.py
                           BoQ with ResNet-50; BoQ next to the head-trained MegaLoc; inference-only variants
  submission_template/     model.py, model_vpr.py, model_vpr_views.py, preprocess.py: templates the build scripts fill in
  vpr_runs/predictions_megaloc_head_224_crops4.csv
                           per-photo predictions of the final model on every validation split
submission/megaloc_head_224_crops4/
                           model.py and preprocess.py of the final package, as submitted
demo/run_demo.py           the video demo: the fold-0 copy of the final model on four validation photos
```

## Setup

- **Training and evaluation:** Python 3.12 with torch 2.9.1+cu128, torchvision 0.24.1+cu128, numpy, pandas, pillow and huggingface_hub, on a GPU.
- **Checking a package:** a clean environment with the CPU build of torch==2.9.1 plus torchvision, pandas and pillow, running the course's `eval_project_a.py`.
- **Folders:** the scripts look for `dataset/` inside this folder and for the course's starter files in `ProjectA/` next to it (`ProjectA/train/` holds the 10 sample photos). The docstrings call this folder `CIS5190_519_Dataset/`, the name of our team folder, and the training environment `.venv-gpu`.
- **Photos:** run this inside this folder. It gives `dataset/train/` (1,461 photos) and `dataset/val/` (235), each with a `metadata.csv`. Two photos of the public copy have a blurred face, so results can differ in the last digits.

  ```bash
  python -c "from huggingface_hub import snapshot_download; snapshot_download('Muggle-ZzzH/penn-image2gps-pennception', repo_type='dataset', local_dir='dataset')"
  ```

- **Pretrained weights:** save them in `retrieval/vpr_weights/`. DINOv2 and ResNet-18 are downloaded by `torch.hub` and torchvision. `vpr.py` and `cnn_vpr.py` re-implement the networks and read the files as plain tensors, so no downloaded code runs.

  | Save as | From |
  |---|---|
  | `megaloc/model.safetensors` | `https://huggingface.co/gberton/MegaLoc/resolve/a0f34722c4297ff787e022433799250180860af7/model.safetensors` |
  | `boq/dinov2_12288.pth` | `https://github.com/amaralibey/Bag-of-Queries/releases/download/v1.0/dinov2_12288.pth` |
  | `boq/resnet50_16384.pth` | the same v1.0 release of `amaralibey/Bag-of-Queries` |

  ```
  d4f9f2bcb60018f91eb6a8e061ed054fd55654e10c2569cf13841ea986ffb4f8  megaloc/model.safetensors
  d72ee0ce899e2790be6cf6d1d57f75dfad0c76475bd2198e6dc0c3f0221b3583  boq/dinov2_12288.pth
  4691d1545db847da2c0ba911f34e6c520a5da63f8b94c6415fe87d0d8800ebaa  boq/resnet50_16384.pth
  ```

  The final model needs only MegaLoc. BoQ is for the comparisons.
- **Windows:** set `PYTHONUTF8=1`.
- **Do not run `build_dataset.py` as a script.** Its `__main__` rebuilds `dataset/` from a `manifest.csv` (not included) and deletes photos that are not in the manifest. The other scripts only import its split rule. `check_raw.py` reads the EXIF data of the raw photos, which the public dataset no longer has.

## How to reproduce

Run each block inside the folder named in its heading. Results go to `retrieval/ft_runs/` (training runs), `retrieval/vpr_runs/` (descriptor caches and tables), `retrieval/submissions/` (packages) and `retrieval/checks/` (fold-0 check packages).

### The final model (inside `retrieval/`)

```bash
# train the aggregation head: on each of the 7 validation splits, then on all photos (the submitted weights)
bash logs/queue_ft.sh mlhead --model megaloc-nolin --hw 224x224 --beta 30 --beta-eval 30 --tau 25 --train-blocks 0 --save
python train.py --split all --name mlhead_all --model megaloc-nolin --hw 224x224 --beta 30 --beta-eval 30 --tau 25 --train-blocks 0 --save
# build the package we submitted, and its fold-0 check (head trained on dataset/train only)
python build_vpr_views.py --kinds megaloc-nolin --tuned megaloc-nolin=ft_runs/mlhead_all/backbone.pth   --alpha 1 --gallery all   --out submissions/megaloc_head_224_crops4
python build_vpr_views.py --kinds megaloc-nolin --tuned megaloc-nolin=ft_runs/mlhead_fold0/backbone.pth --alpha 1 --gallery train --out checks/megaloc_head_224_crops4_fold0
python final_predictions.py    # local validation: 5-fold 14.84, holdouts 4.22, 10 samples 8.24; writes the per-photo CSV
python failure_analysis.py     # the report's analysis, from that CSV (no GPU, photos or weights needed)
CUDA_VISIBLE_DEVICES=-1 python explain_knn.py ../dataset/val/metadata.csv   # the 5 matches behind each fold-0 prediction
python make_examples_fig.py    # the report's Figure 5
```

`megaloc-nolin` is MegaLoc without its last linear layer. Check the fold-0 package in the clean CPU environment, from the folder that holds `ProjectA/` and this folder (`CODE`); it must print 13.000 m:

```bash
PKG=$CODE/retrieval/checks/megaloc_head_224_crops4_fold0
python ProjectA/eval_project_a.py --model $PKG/model.py --preprocess $PKG/preprocess.py --weights $PKG/model.pth --csv $CODE/dataset/val/metadata.csv
```

The video demo runs the same fold-0 package on four validation photos, on CPU (inside this folder):

```bash
python -B demo/run_demo.py --package retrieval/checks/megaloc_head_224_crops4_fold0 --dataset dataset
```

### Step 1: direct regression (inside `baseline/`)

```bash
python train_local.py --name aug --aug --epochs 15 --lr 3e-4 --cosine    # fold 0 (the split on disk)
bash logs/queue_folds.sh       # folds 1-4
bash logs/queue_holdouts.sh    # session holdouts
python summarize_runs.py       # table of all runs
python make_submission.py aug  # package as submissions/aug/
```

### Steps 2 and 3: DINOv2 (inside `retrieval/`)

```bash
bash logs/queue_ft.sh d224 --hw 224x224 --tau 25 --save                    # train the last 4 blocks on each validation split
python train.py --split all --name d224_all --hw 224x224 --tau 25 --save   # and on all photos, for the package
python wise_eval.py d224 --hw 224x224 --alphas 0 0.5 1                     # a = 0: step 2 (published weights); a = 0.5: step 3
python build_submission.py --arch vitb14 --gallery all --out submissions/dinov2_b_224
python build_submission.py --arch vitb14 --gallery all --weights ft_runs/d224_all/backbone.pth --alpha 0.5 --out submissions/dinov2_b_ft_224
python dinov2_regress.py                                                   # a linear regression head on the same features
```

### Steps 4 and 5 and the comparisons (inside `retrieval/`)

```bash
python vpr.py --models megaloc-nolin boq --sizes 224x224 --betas 20 30 50 --save-feats --out eval_224.json   # pretrained MegaLoc and BoQ
python build_vpr_submission.py --kind megaloc-nolin --hw 224x224 --gallery all --out submissions/megaloc_224
python build_vpr_submission.py --kind megaloc-nolin --hw 224x224 --gallery all --weights ft_runs/mlhead_all/backbone.pth --alpha 1 --out submissions/megaloc_head_224
# how much of MegaLoc to train: the head plus the last 2 or the last 4 blocks
bash logs/queue_ft.sh ml2blk --model megaloc-nolin --hw 224x224 --beta 30 --beta-eval 30 --tau 25 --train-blocks 2 --save
bash logs/queue_ft.sh ml224 --model megaloc-nolin --hw 224x224 --beta 30 --beta-eval 30 --tau 25 --save
python ft_summary.py mlhead ml2blk ml224 --curves
# gallery crops and BoQ; keep this order, because the later scripts read the descriptors the earlier ones cache
python gallery_aug.py                     # MegaLoc + BoQ, pretrained: plain photos, 4 crops, 6 crops
python cnn_vpr.py                         # descriptors of BoQ with ResNet-50
python partner_eval.py mlhead --alpha 1   # BoQ (ResNet-50, ViT-B/14) alone and next to the head-trained MegaLoc
python build_vpr_views.py --tuned megaloc-nolin=ft_runs/mlhead_all/backbone.pth --alpha 1 --gallery all --out submissions/megaloc_head_boq_224_crops4
python rerank_eval.py megaloc-nolin_224x224+boq_224x224   # re-ranking and other inference-only variants
```

## Evaluation protocol

- **Metric:** mean haversine distance in metres (R = 6,371,000 m), as on the leaderboard.
- **5 location folds (new places):** the block is cut into 15 m cells and each cell goes to one of 5 folds. A fold holds out every station in its cells, and every station within 6 m of a held-out station. No gallery photo is then within 6 m of a test photo. We report the mean of the 5 folds. Fold 0 is the split on disk (`dataset/train`, `dataset/val`).
- **Session holdouts (known places, another day):** all photos of the sunny or of the overcast session (`cloudy` in the file names) are the test photos. We report the mean of the two.
- **The course's 10 sample photos**, with all our photos as the gallery: a sanity check only.
- **Trained models** are trained separately for every split, on that split's gallery only. The 10 samples and the submitted package use the model trained on all 1,696 photos.
- **Each package is built twice:** with all photos (the one we submit) and with `dataset/train` only. The second must reproduce the fold-0 error under the course's `eval_project_a.py`, which shows that every weight was loaded.

## Weights

- **The final model's `model.pth`** is the file scored on the leaderboard: 317,342,209 bytes, sha256 `768ec20411c2456078754b24f7d198c56704cee819ea2f89dacdd62b8c013a34`. It holds MegaLoc's weights with our trained head, and the gallery (int8 descriptors and coordinates of our photos). It is too large for this repository; "The final model" above rebuilds it from the published MegaLoc weights and our photos. Training runs in mixed precision on a GPU, so a rebuilt file is not expected to be bit-identical.
- **Its fold-0 check:** 297,781,825 bytes, sha256 `fb0dbcc61d9392cd012ea77eec11b670ff03fd66f4a44e642f96cd092e53d978`.
- The other runs' weights and the descriptor caches are not included; the commands above regenerate them.

## References

- DINOv2 (Oquab et al., TMLR 2024), the features of steps 2 and 3 and the backbone of MegaLoc
- MegaLoc (Berton & Masone, CVPR Workshops 2025), the network of the final model
- SALAD (Izquierdo & Civera, CVPR 2024), MegaLoc's aggregation head
- BoQ (Ali-bey et al., CVPR 2024), the second network in our comparisons
- WiSE-FT (Wortsman et al., CVPR 2022), averaging trained weights with the published ones
- NCA (Goldberger et al., NIPS 2004), the loss that our training loss is a soft-label form of
