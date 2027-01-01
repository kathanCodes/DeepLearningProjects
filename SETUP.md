# Setup and running

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python 3.10 – 3.13 | CI uses 3.12 |
| PyTorch 2.2+ and torchvision 0.17+ | A CUDA GPU is strongly recommended. On an 8-core CPU, ResNet-18 trains at about 34 images/s at 112 px (so one epoch over 18,332 images takes about 9 min), and 224 px is about 4× slower |
| Disk | About 560 MB for the dataset, plus about 45 MB per saved model |

## Install

```bash
git clone https://github.com/kathanCodes/DeepLearningProjects.git
cd DeepLearningProjects
python3.12 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # or /whl/cpu
pip install -r requirements.txt pytest ruff
```

The tests need nothing else. Auditing, training and evaluation need the dataset.

## Get the dataset

The images are course data showing real people, including minors, so they are not published here. Download them from the link the course provides and unpack them into `dataset/` in the repository root. Git ignores that folder; don't commit it.

```
dataset/
├── train/
│   ├── 0/               # young, 9,166 images
│   └── 1/               # old, 9,166 images
├── valid/               # 134 images
└── valid_labels.csv
```

## 1. Audit the data

```bash
python audit_dataset.py --data-dir dataset --out audit            # sizes, balance, colour stats, train/valid duplicates
python audit_dataset.py --data-dir dataset --out audit --sheets   # also per-class contact sheets (git-ignored)
```

## 2. Train

```bash
# Recommended: the improved recipe (strong aug, mixup 0.2, label smoothing 0.1, wd 5e-4, cosine, 30 epochs)
python train.py --data-dir dataset --out runs/improved --name b23cm1063 --recipe improved

# Optional: also guide the backbone with CLIP embeddings whose gender direction is removed
pip install transformers                                  # once; CLIP weights (~600 MB) download on first use
python make_guidance.py --data-dir dataset --out guidance/clip_b32.npz
python train.py --out runs/guided --recipe improved --guidance guidance/clip_b32.npz

# The starter notebook's configuration (Adam 1e-3, batch 64, 20 epochs, 224 px, flip), for comparison
python train.py --out runs/starter --recipe starter

# Phase I, step 4: the final retrain on train + valid (the last epoch is kept)
python train.py --out runs/final --include-valid --epochs 20

# Quick CPU check on a subset
python train.py --out runs/quick --max-train 2000 --epochs 2 --img-size 112
```

Send the console output or `runs/<name>/metrics.json` of each run to complete `docs/REPORT.md` §6.3.

Each run writes `runs/<name>/<roll>.pth` (the **full** model, as the assignment requires), `runs/<name>/<roll>.py` (the class definition the pickle refers to) and `runs/<name>/metrics.json` (configuration plus loss and accuracy per epoch). Without `--include-valid`, the checkpoint with the best validation accuracy is kept.

| Option | Default | Meaning |
|--------|---------|---------|
| `--name` | `b23cm1063` | File stem of the `.pth` and `.py` pair: your lower-case roll number |
| `--recipe` | `starter` | Default hyper-parameters: `starter` (the notebook) or `improved`. Any option below overrides the recipe |
| `--epochs`, `--lr`, `--weight-decay` | recipe (20 / 30, 1e-3, 0 / 5e-4) | The optimiser is always Adam, which the assignment fixes |
| `--batch-size` | 64 | |
| `--augment` | recipe (`starter` / `strong`) | `strong`: random resized crop at scale 0.5–1, colour jitter, grey-scale, random erasing |
| `--mixup`, `--label-smoothing` | recipe (0 / 0.2, 0 / 0.1) | Mixup Beta(α, α); cross-entropy label smoothing |
| `--schedule`, `--warmup-epochs` | recipe (`constant` / `cosine`, 0 / 1) | Learning-rate schedule |
| `--guidance`, `--guide-weight` | off, 0.5 | Embedding `.npz` from `make_guidance.py`, and the weight of its cosine loss |
| `--no-amp` | off | Disable mixed precision (it is used automatically on CUDA) |
| `--img-size` | 224 | Training resolution. Evaluation always resizes to 224 |
| `--max-train` | 0 (all) | Train on a random subset |
| `--workers`, `--device`, `--seed` | 4, auto, 42 | DataLoader workers, `cuda` or `cpu`, seed |

## 3. Check the submission and the shortcut

```bash
python evaluate_submission_student.py \
    --model_path runs/starter/b23cm1063.pth \
    --model_file runs/starter/b23cm1063.py \
    --data_dir dataset/ --valid

# Accuracy per slice: write a CSV "image,slice" (e.g. aligned / counter), then
python slice_eval.py --model_path runs/improved/b23cm1063.pth --model_file runs/improved/b23cm1063.py \
    --data_dir dataset --slices my_slices.csv --out runs/improved/slices.json
```

## Tests and lint

```bash
pytest                      # 14 tests on a generated 32-px dataset; no course data needed
ruff check . && ruff format --check .
```

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `SyntaxError: unterminated string literal` in `evaluate_submission_student.py` | You have the distributed copy. Use the fixed one in this repository (issue E-1) |
| `error: unrecognized arguments: --valid` | Same: the distributed copy had the flag commented out (E-2) |
| `ModuleNotFoundError: No module named 'model_class'` when evaluating | The model was saved from a class imported as `model_class` but submitted as `roll_no.py`. Train with `train.py`, which builds the model from `<roll>.py` (E-4) |
| Training silently runs on CPU on a single-GPU machine | The starter notebook sets `CUDA_VISIBLE_DEVICES="1"`. Remove that line, or use `train.py` (E-3) |
| `ValueError: Expected more than 1 value per channel` | A batch of one reached `BatchNorm1d` in the head. `train.py` uses `drop_last=True` |
