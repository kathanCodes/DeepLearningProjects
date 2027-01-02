# Age Classification with a From-Scratch ResNet-18

[![CI](https://github.com/kathanCodes/DeepLearningProjects/actions/workflows/ci.yml/badge.svg)](https://github.com/kathanCodes/DeepLearningProjects/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Coursework](https://img.shields.io/badge/type-coursework-6c757d)

Deep Learning (Spring 2026) programming assignment, Kathan Zula (B23CM1063). The task: classify a face photograph as **young (0)** or **old (1)** with a ResNet-18 trained from scratch, scored by accuracy on a hidden test set. The assignment handout is kept unchanged in [docs/ASSIGNMENT.md](docs/ASSIGNMENT.md).

> **About this repository.** It holds the course-provided handout, starter notebook and evaluation script, and the submitted model definition, [`model_class.py`](model_class.py): ResNet-18 with a Gaussian-noise, BatchNorm, GELU and dropout head. The submitted weights and reports were not committed and are not reproduced here. **The face images are not in the repository:** they are course data showing real people, including minors. Anyone with access to the course data can put it in `dataset/`, which git ignores ([SETUP.md](SETUP.md#get-the-dataset)). This upgrade adds a training CLI, a dataset audit, a per-slice evaluation tool, tests and CI. It also fixes the evaluation script, which could not run. The audit answers the handout's hint ("check train and valid images and see if there is some pattern"): **in the training set, age is confounded with gender**. [docs/REPORT.md](docs/REPORT.md) has the evidence and the measurements.

## Features

| Component | What it does | Status |
|-----------|--------------|--------|
| `model_class.py` | ResNet-18 (`weights=None`, depth unchanged), `fc` → Identity; head GaussianNoise(0.15) → Linear 512→256 → BatchNorm1d → GELU → Dropout(0.5) → Linear 256→2; Kaiming initialisation | ✅ submitted, unchanged; constraints tested |
| `train.py` | The starter notebook as a CLI, with two recipes: `starter` (the notebook) and `improved` (strong augmentation, mixup, label smoothing, weight decay, cosine schedule, AMP). Also per-epoch validation, metrics JSON, best checkpoint, `--include-valid` final retrain, and optional embedding guidance | ✅ new |
| `make_guidance.py` | Pre-computes CLIP image embeddings with the gender direction removed, used as an auxiliary target by `train.py --guidance`. The foundation model is a *reference* only; the saved model is the from-scratch ResNet-18 | ✅ new (optional) |
| `evaluate_submission_student.py` | Course evaluation script: loads `torch.save(model)` + `roll_no.py`, reports validation accuracy | ✅ fixed (it was a SyntaxError) |
| `audit_dataset.py` | Sizes, class balance, colour and sharpness statistics, SHA-1 and perceptual-hash leakage check, contact sheets | ✅ new |
| `slice_eval.py` | Accuracy and confusion matrix per user-defined slice of the validation set | ✅ new |
| `starter_notebook.ipynb` | Course starter notebook | kept unchanged; superseded by `train.py` |

## Key finding

The validation set is the opposite of the training set:

| Split | Class 0 "young" | Class 1 "old" |
|-------|-----------------|---------------|
| Train (18,332; 112 per class inspected) | almost all women and girls | all men |
| Valid (134; all inspected) | about 33 of 70 male | about 34 of 64 female |

So half of the validation images are counter-examples to the gender cue. A model that has learned "female → young, male → old" scores about 50 % on them.

A short CPU run of the starter configuration (112 px, full training set) reached **90.2 % training accuracy but 69.4 % validation accuracy after one epoch**. That gap is the shortcut. The **`--recipe improved`** configuration targets it:

- strong crops and random erasing, which hide hair and clothing cues;
- mixup 0.2 and label smoothing 0.1;
- weight decay and a cosine learning-rate schedule;
- 30 epochs.

Optional **CLIP embedding guidance with the gender direction projected out** is also available (`make_guidance.py`). Results for the full GPU runs are pending in [docs/REPORT.md §6.3](docs/REPORT.md#63-results).

## Tech stack

Python · PyTorch · torchvision · Pillow · NumPy · pytest · Ruff · GitHub Actions

## Architecture

```mermaid
flowchart LR
  D[dataset/train 0,1<br/>18,332 PNG, 128 px] --> A[audit_dataset.py]
  D --> T[train.py<br/>Adam, CE, flip / strong aug]
  V[dataset/valid + labels<br/>134 PNG] --> T
  M[model_class.py<br/>ResNet-18 + robust head] --> T
  T --> P[runs/x/roll.pth + roll.py<br/>full pickled model]
  P --> E[evaluate_submission_student.py<br/>accuracy]
  P --> S[slice_eval.py<br/>per-slice accuracy]
```

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -r requirements.txt pytest ruff
pytest                                                    # 14 tests, no dataset needed

# the rest needs the course data in dataset/
python audit_dataset.py --data-dir dataset --out audit
python train.py --out runs/improved --recipe improved      # recommended; GPU recommended
python evaluate_submission_student.py --model_path runs/improved/b23cm1063.pth \
    --model_file runs/improved/b23cm1063.py --data_dir dataset/ --valid
```

All options, the dataset layout and troubleshooting are in [SETUP.md](SETUP.md).

## Project structure

```
.
├── model_class.py                 # submitted model definition (unchanged)
├── train.py                       # training CLI (starter / improved recipes)
├── make_guidance.py               # optional CLIP embedding guidance
├── age_data.py                    # datasets and transforms shared by the scripts
├── evaluate_submission_student.py # course evaluation script (fixed)
├── audit_dataset.py               # dataset audit
├── slice_eval.py                  # per-slice evaluation
├── starter_notebook.ipynb         # course starter notebook (unchanged)
├── dataset/                       # course data, not in the repository (git-ignored)
├── tests/                         # 14 tests on a generated dataset
├── docs/ASSIGNMENT.md             # assignment handout (unchanged)
├── docs/REPORT.md                 # academic review report
├── SETUP.md                       # how to run
├── pyproject.toml · requirements.txt
└── .github/workflows/ci.yml
```

## Testing

- **Model constraints:** the backbone is an unmodified ResNet-18 (four stages of two BasicBlocks, 11,176,512 parameters, 7×7 stem). The head has the documented size, Gaussian noise is active only in training, and inference is deterministic.
- **Submission format, end to end:** `train.py` trains on a generated 32-px dataset and saves `b23cm1063.pth` + `b23cm1063.py`. The evaluation script then loads them *with the repository removed from `sys.path`*, as on the instructor's machine. A `state_dict` is rejected.
- **Recipes:** the improved recipe with mixup and guidance trains end to end, the learning rate decays, and the guidance projection is not saved in the model. Gender-direction removal is checked to be orthogonal, and the code handles both transformers 4 and 5.
- **Tools:** data helpers and transforms, audit leakage detection (planted duplicate) and contact sheets, slice metrics.

CI runs Ruff and pytest on Python 3.12 with CPU PyTorch. The tests build a small synthetic dataset, so no course data is needed.

## Deployment

Not deployed. The deliverable is a trained model file evaluated offline by the instructor. A public demo would mean serving a face-analysis model built from photographs of real people who did not consent to that use, and a model that has learned a gender shortcut (see above). See [docs/REPORT.md §7](docs/REPORT.md#7-deployment).

## Roadmap

- Measure the shortcut with a labelled, gender-balanced held-out slice (the validation set is about 50 % counter-examples), and report it with `slice_eval.py`.
- Run `--recipe improved`, with and without `--guidance`, on a GPU at 224 px, and add the logs to the report.
- Measure the shortcut with `slice_eval.py` on aligned vs. counter-example slices.

## Documentation

- [SETUP.md](SETUP.md): installation, audit, training, evaluation, troubleshooting
- [docs/REPORT.md](docs/REPORT.md) ([PDF](docs/REPORT.pdf)): features, issues and resolutions, industry expectations, testing, limitations
- [docs/ASSIGNMENT.md](docs/ASSIGNMENT.md): the assignment handout

## Licence and use

This is university coursework. No open-source licence is granted. The dataset, handout, starter notebook and evaluation script were provided by the course. The images show real people, including minors. Don't redistribute them or use them outside the assignment.

## Author

Kathan Zula (B23CM1063) · GitHub [@kathanCodes](https://github.com/kathanCodes)
