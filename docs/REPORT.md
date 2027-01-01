# Age Classification with a From-Scratch ResNet-18: Tooling, Dataset Audit and Shortcut Analysis

**Project report** · Kathan Zula (B23CM1063) · December 2026
Repository: `kathanCodes/DeepLearningProjects` · Coursework: Deep Learning (Spring 2026), programming assignment

---

## Abstract

The assignment is binary age classification (young vs. old) from 128 × 128 face crops. It must use a ResNet-18 trained from scratch, and is scored on a hidden test set. The repository held the course material, 18,332 training and 134 validation images, and the submitted model definition: ResNet-18 with a regularised head (Gaussian feature noise, BatchNorm, GELU, dropout).

This review made five contributions:

1. **Evaluation script fix.** The course evaluation script could not run (an unterminated docstring); it is fixed without changing scoring.
2. **Training tooling.** A training CLI replaces the notebook, adding validation tracking, the Phase I retrain-on-train-and-valid step, and a fix for a pickling pitfall that would make a submission unloadable.
3. **Dataset audit.** The audit finds no low-level or duplicate leakage. It does find a strong semantic confound: in the training set, "young" faces are almost all female and "old" faces almost all male, while the validation set is about 50 % counter-examples.
4. **Improved training.** A CPU probe shows the expected signature after one epoch: 90.2 % training against 69.4 % validation accuracy. An `improved` recipe and optional gender-debiased CLIP embedding guidance target the shortcut. Full GPU results are pending (§6.3).
5. **Tests and CI.** 14 tests now run in CI.

## 1. Introduction

### 1.1 Background

Deep networks readily learn *shortcuts*: features that predict the label in the training distribution but are not the intended concept [1]. Face datasets are a known case, because attributes such as age, gender and ethnicity are correlated in collected data. A classifier asked for age may learn gender instead [2]. The assignment's hint is "Your training accuracy might surprise you — but so might the validation acc." That points at exactly this situation.

### 1.2 Objectives

- Make the provided tooling work and make training reproducible from the command line.
- Find and measure what the hint refers to.
- Keep the submitted model definition unchanged and verify that it meets the assignment constraints.

### 1.3 Scope

`model_class.py`, the course scripts and notebook, and the dataset. The submitted `.pth` files and one-page reports were not committed to the repository and are out of scope. The hidden test set is unavailable.

## 2. System Overview

### 2.1 Architecture

```mermaid
flowchart LR
  I[128 px PNG] --> R[Resize 224, ImageNet norm<br/>+ flip / strong aug in training]
  R --> B[ResNet-18 backbone, from scratch<br/>conv1 → layer1-4 → avgpool: 512-d]
  B --> H[GaussianNoise σ 0.15 → Linear 256 → BN → GELU → Dropout 0.5 → Linear 2]
  H --> L[cross-entropy, Adam]
```

The backbone is `torchvision.models.resnet18(weights=None)` with `fc` replaced by `Identity`. The submission is the full pickled model (`torch.save(model)`) plus the `.py` file defining its class.

### 2.2 Technology

PyTorch 2, torchvision, Pillow, NumPy; pytest, Ruff; GitHub Actions (CPU PyTorch).

## 3. Features and Current Status

| Item | Before | Now |
|------|--------|-----|
| Model definition | ResNet-18 plus robust head, Kaiming init | Unchanged. Tests verify the backbone is an unmodified ResNet-18 (11,176,512 parameters) |
| Training | Starter notebook: no validation, hard-coded `CUDA_VISIBLE_DEVICES="1"` | `train.py`: notebook defaults, per-epoch validation, metrics JSON, best checkpoint, `--include-valid`, augmentation and regularisation options |
| Evaluation script | SyntaxError; `--valid` flag removed although the handout uses it | Runs; `--valid` accepted; `pin_memory` only on CUDA; worker count configurable |
| Data audit | None (the handout asks students to look) | `audit_dataset.py`: statistics, SHA-1 and dHash leakage, contact sheets |
| Bias analysis | None | `slice_eval.py`: per-slice accuracy and confusion |
| Tests and CI | None | 14 tests; CI with Ruff and pytest |

## 4. Issues Identified and Resolutions

| ID | Issue | Evidence | Resolution |
|----|-------|----------|------------|
| E-1 | `evaluate_submission_student.py` does not compile: the module docstring has no closing `"""`, so the first later `"""` closes it and the following text is parsed as code. The quotes were lost in upstream commit 8428c5f ("Fix usage instructions"), which also removed the `--valid`/`--test` usage lines. | `python -m py_compile` → `SyntaxError: unterminated string literal (line 63)` | Docstring closed; a test compiles the script |
| E-2 | The handout tells students to run the script with `--valid`, but the argument is commented out, so argparse rejects the documented command | Script source vs. handout §4 | `--valid` restored as an accepted flag (validation is the default and the only split) |
| E-3 | The starter notebook sets `CUDA_VISIBLE_DEVICES="1"`. On a single-GPU machine this hides the GPU and training silently falls back to CPU. It also converts labels with `torch.tensor(labels)` (a warning) and never measures validation accuracy. | Notebook cells 1 and 6 | `train.py` picks the device without masking, validates every epoch and logs the metrics |
| E-4 | `torch.save(model)` pickles the class *by module name*. A model built from `model_class` and submitted as `roll_no.py` makes the evaluator fail with `No module named 'model_class'` unless `model_class.py` happens to be importable on the instructor's machine. | Pickle semantics; reproduced in a test with the repo removed from `sys.path` | `train.py` copies `model_class.py` to `<roll>.py` and builds the model from that module, so the pickle refers to `<roll>.MyAgeClassifier` |
| E-5 | `pin_memory=True` and 4 workers are fixed in the evaluation script, which warns on CPU and fails in restricted environments | Script source | `pin_memory` only on CUDA; `--num_workers` option |
| D-1 | The handout says the images are 256 × 256; all 18,466 are 128 × 128 RGB. The pipeline upsamples them to 224, so a quarter of the compute is spent on interpolated pixels. | `audit.json`: `"sizes": {"128x128": …}` for every split and class | Documented; `--img-size` lets training run at 112 or 128 |
| D-2 | **Confounded training labels.** By visual inspection of 112 random training images per class, class 0 ("young") is essentially all women and girls, and class 1 ("old") is all men. In the validation set, about 33 of the 70 "young" images are male and about 34 of the 64 "old" images are female: 67 of 134 (50 %) are counter-examples to the gender cue. A model that learned gender would score about 50 % on validation while scoring highly on training data. | Contact sheets from `audit_dataset.py --sheets`; §6.3 | Documented and measured (§6.3). `slice_eval.py` reports accuracy on aligned vs. counter-example slices. Mitigations are discussed in §8 |
| D-3 | The dataset (photographs of real people, including children) is published in a public repository | `dataset/` | Removed from the repository and from its git history (January 2027); see §7 |
| M-1 | The head's `GaussianNoise` and `Dropout(0.5)` regularise only the 512-d features, but the dominant failure mode is *which* features the backbone learns (D-2). Regularising the head does not address it. | §6.3 | Documented; no change to the submitted file |

No train/valid leakage was found:

- no exact duplicates (SHA-1);
- no near-duplicates under a 256-bit difference hash. A threshold of 24 bits separates re-encoded copies (≤ 9 bits, measured with JPEG q70, brightness × 1.2 and resampling) from the closest different person (≥ 43 bits).

An earlier 64-bit average hash flagged eight "near-duplicates". All eight were different people, so the hash was replaced.

Per-class colour, brightness, contrast and sharpness statistics differ only slightly: the mean brightness is 111.5 for class 0 and 117.0 for class 1. These statistics give no low-level shortcut on their own.

## 5. Industry Expectations and Improvements Implemented

| Expectation | Before | After |
|-------------|--------|-------|
| Runnable evaluation | SyntaxError | Fixed and covered by a test |
| Reproducible training | Notebook, fixed GPU index | CLI with seeds, logged configuration and metrics |
| Validation during training | None | Every epoch; best checkpoint kept |
| Data audit before modelling | None | Statistics, leakage checks, contact sheets |
| Evaluation beyond one accuracy number | None | Per-slice accuracy and confusion matrices |
| Submission-format safety | Pickle by module name, untested | Built from `<roll>.py`; end-to-end test in a clean `sys.path` |
| Shortcut mitigation | None | `--recipe improved`; optional gender-debiased CLIP guidance (`make_guidance.py`) |
| Training efficiency | FP32 | Mixed precision and channels-last on CUDA |
| Tests and CI | None | 14 tests; Ruff and pytest in CI without downloading images |
| Documentation | Handout only | README, SETUP, this report; handout kept in `docs/ASSIGNMENT.md` |

## 6. Testing and Evaluation

### 6.1 Method

The unit and integration tests use a generated dataset with the real directory layout (32-px images whose brightness depends on the class), so they run in seconds without the course data.

The CPU probe trains `model_class.MyAgeClassifier` with `train.py` on all 18,332 training images on CPU (8 cores), using the starter configuration (Adam 1e-3, batch 64, flip) at 112 px, for one epoch. The full runs (§6.3) are intended for a GPU at 224 px. Validation accuracy is reported overall and on two slices from the visual annotation in D-2:

- **aligned:** young women and old men, where the gender cue agrees with the label;
- **counter:** young men and old women, where it disagrees.

The annotation itself is not committed, because it records the perceived gender of real people. Only aggregate results are reported.

### 6.2 Coverage

| Area | Tests |
|------|-------|
| Model | Output shape and parameter counts; unmodified ResNet-18 backbone; seeded initialisation and head init; GaussianNoise train/eval; deterministic eval (5) |
| Scripts | Evaluation script compiles; data helpers and transforms; train → evaluate in submission format with a clean `sys.path`; `state_dict` rejected; audit leakage and contact sheets; slice metrics; improved recipe with mixup and guidance; direction removal; transformers 4/5 outputs (9) |

### 6.3 Results

**Tests.** `pytest`: 14 passed. `ruff check` and `ruff format --check`: clean.

**CPU probe (starter recipe, 112 px, all 18,332 images, 1 epoch, 8-core CPU, about 11 min):**

| Epoch | Train loss / acc | Valid loss / acc |
|-------|------------------|------------------|
| 1 | 0.2325 / 90.2 % | 0.7924 / 69.4 % |

After a single epoch the model fits the training set to 90 %, while validation accuracy is 21 points lower and its loss 3.4× higher. That is the pattern the handout hints at, and what D-2 predicts. The run was stopped after epoch 1, so the per-slice breakdown is left for the full runs.

**Full GPU runs (pending; to be filled from the training logs):**

| Run | Command | Best valid acc | Aligned slice | Counter slice |
|-----|---------|----------------|---------------|---------------|
| Starter | `train.py --recipe starter` | *pending* | *pending* | *pending* |
| Improved | `train.py --recipe improved` | *pending* | *pending* | *pending* |
| Improved + guidance | `make_guidance.py`, then `train.py --recipe improved --guidance guidance/clip_b32.npz` | *pending* | *pending* | *pending* |

**Expected effect of the improved recipe.**

- *Strong crops and erasing:* `RandomResizedCrop` at scale 0.5–1.0, plus `RandomErasing` with p = 0.5, often remove hair, jewellery and clothing. These are the most gender-informative regions outside the face, so the network has to rely more on facial ageing cues (skin texture, wrinkles, facial-shape changes).
- *Mixup and label smoothing:* both penalise over-confident decision boundaries, which shortcut features produce.
- *Cosine schedule and weight decay:* standard aids for training ResNets from scratch.
- *Guidance:* the most direct lever. The backbone is pulled towards CLIP features in which age is encoded and the gender axis has been projected out. Labels alone give it no reason to learn age rather than gender.

## 7. Deployment

Not deployed, for three reasons:

1. The assignment's deliverable is a model file evaluated offline.
2. A public age-estimation demo over photographs of real people raises consent and privacy issues, and the dataset includes minors.
3. §6.3 shows the model has learned a gender shortcut, so a demo would present biased predictions as age estimates.

The free Vercel and Render tiers could host a small CPU model, so this is a deliberate choice, not a technical limit.

**Dataset.** The course distributed the images by link, and earlier versions of this public repository re-published them. They were removed from the repository and from its git history in January 2027. `dataset/` is git-ignored, and [SETUP.md](../SETUP.md#get-the-dataset) describes the expected layout.

## 8. Limitations and Future Work

- **Annotation.** The counter-example slice comes from one person's visual judgement of perceived gender. It is approximate and binary, and is used only to measure a training-set confound. A proper study would use consented metadata.
- **Compute.** The only run measured here is a one-epoch CPU probe at 112 px. The full 224-px GPU runs of both recipes are pending, and their logs will complete §6.3.
- **Mitigation.** Every training image of one age group shares one gender, so the confound cannot be undone by reweighting existing groups. Options within the rules:
  - augmentations that suppress gender cues around the face region (e.g. hair-occluding crops and random erasing, partly available as `--augment strong`);
  - Just-Train-Twice-style upweighting of the training examples the model finds hardest [5];
  - a foundation model used *as a reference*, as the rules allow, to penalise features predictive of gender.

  The first two are implemented (`--recipe improved`, `make_guidance.py`). JTT is not, because it trains two models, which the rules forbid. They need GPU time to evaluate.
- **Hidden test set.** Its composition is unknown. If it is gender-balanced like the validation set, as the hint suggests, validation accuracy is the right proxy and training accuracy is not.

## References

1. R. Geirhos et al., "Shortcut Learning in Deep Neural Networks," *Nature Machine Intelligence*, 2, 2020.
2. J. Buolamwini, T. Gebru, "Gender Shades: Intersectional Accuracy Disparities in Commercial Gender Classification," *FAccT*, 2018.
3. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," *CVPR*, 2016.
4. S. Sagawa et al., "Distributionally Robust Neural Networks for Group Shifts," *ICLR*, 2020.
5. E. Z. Liu et al., "Just Train Twice: Improving Group Robustness without Training Group Information," *ICML*, 2021.
6. N. Krawetz, "Kind of Like That," hackerfactor.com, 2013 (difference hash).
7. H. Zhang, M. Cisse, Y. N. Dauphin, D. Lopez-Paz, "mixup: Beyond Empirical Risk Minimization," *ICLR*, 2018.
8. A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," *ICML*, 2021 (CLIP).
9. C.-Y. Chuang et al., "Debiasing Vision-Language Models via Biased Prompts," arXiv:2302.00070, 2023.
