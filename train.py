"""Train the ResNet-18 age classifier from scratch and save a submission-format model.

Generalises ``starter_notebook.ipynb``. The defaults reproduce the notebook:
Adam, lr 1e-3, no weight decay, batch 64, 20 epochs, 224 px, horizontal flip.
``--recipe improved`` is the recommended configuration (see RECIPES and docs/REPORT.md).
It adds per-epoch validation, a metrics log, seeding without a hard-coded GPU
index, and the Phase I "retrain on train + valid" step (``--include-valid``).

    python train.py --data-dir dataset --out runs/b23cm1063 --name b23cm1063 --recipe improved
    python evaluate_submission_student.py --model_path runs/b23cm1063/b23cm1063.pth \\
        --model_file runs/b23cm1063/b23cm1063.py --data_dir dataset --valid
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from age_data import LabelledImages, eval_transform, train_samples, train_transform, valid_samples

HERE = Path(__file__).resolve().parent


def load_submission_module(path: Path):
    """Import ``path`` (a copy of model_class.py named after the roll number) under its own name.

    ``torch.save(model)`` pickles the class by module name. Building the model from
    ``<name>.py`` makes the pickle refer to ``<name>.MyAgeClassifier``, which is what the
    evaluation script imports. A model built from ``model_class`` would only load where
    ``model_class.py`` also happens to be importable (issue E-4).
    """
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


RECIPES = {
    # The starter notebook, unchanged.
    "starter": dict(
        epochs=20,
        lr=1e-3,
        weight_decay=0.0,
        label_smoothing=0.0,
        augment="starter",
        mixup=0.0,
        schedule="constant",
        warmup_epochs=0,
    ),
    # Recommended: regularisation and augmentation aimed at the gender shortcut (docs/REPORT.md D-2).
    # Strong crops and erasing hide hair and clothing cues, mixup and label smoothing soften
    # over-confident shortcut features, and the cosine schedule helps a from-scratch ResNet converge.
    "improved": dict(
        epochs=30,
        lr=1e-3,
        weight_decay=5e-4,
        label_smoothing=0.1,
        augment="strong",
        mixup=0.2,
        schedule="cosine",
        warmup_epochs=1,
    ),
}


def forward_parts(model, images):
    """Logits and, for MyAgeClassifier, the 512-d backbone features used by --guidance."""
    if hasattr(model, "backbone") and hasattr(model, "robust_head"):
        feats = model.backbone(images)
        return model.robust_head(feats), feats
    return model(images), None


def lr_lambda(schedule: str, warmup_steps: int, total_steps: int):
    def f(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        if schedule == "cosine":
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        return 1.0

    return f


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    *,
    scheduler=None,
    scaler=None,
    mixup=0.0,
    guidance=None,
    projector=None,
    guide_weight=0.0,
    rng=None,
) -> tuple[float, float]:
    """One pass over ``loader``; trains when ``optimizer`` is given. Returns (loss, accuracy).

    Training extras: mixup (Beta(alpha, alpha) on image pairs), and embedding guidance, an
    auxiliary cosine loss pulling a linear projection of the backbone features towards
    foundation-model embeddings (``make_guidance.py``). The projection is discarded after
    training; the saved model is unchanged MyAgeClassifier.
    """
    train = optimizer is not None
    model.train(train)
    use_amp = scaler is not None
    loss_sum, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for batch in loader:
            images, labels = batch[0].to(device), batch[1].to(device)
            target_emb = guidance[batch[2]].to(device).float() if (train and guidance is not None) else None
            lam, perm = 1.0, None
            if train and mixup > 0:
                lam = float(rng.beta(mixup, mixup))
                perm = torch.randperm(images.size(0), device=device)
                images = lam * images + (1 - lam) * images[perm]
                if target_emb is not None:
                    target_emb = lam * target_emb + (1 - lam) * target_emb[perm]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs, feats = forward_parts(model, images)
                loss = criterion(outputs, labels)
                if perm is not None:
                    loss = lam * loss + (1 - lam) * criterion(outputs, labels[perm])
                if target_emb is not None and feats is not None:
                    pred = projector(feats)
                    loss = loss + guide_weight * (1 - nn.functional.cosine_similarity(pred, target_emb, dim=1)).mean()
            if train:
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            loss_sum += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


def load_guidance(path: str, samples: list[tuple[str, int]], data_dir: str) -> torch.Tensor:
    """Embeddings from make_guidance.py, aligned with ``samples`` (keys are paths relative to data_dir)."""
    data = np.load(path, allow_pickle=False)
    index = {str(k): i for i, k in enumerate(data["keys"])}
    rows = []
    for p, _ in samples:
        key = os.path.relpath(p, data_dir).replace(os.sep, "/")
        if key not in index:
            raise SystemExit(f"--guidance file has no embedding for {key}; rerun make_guidance.py")
        rows.append(index[key])
    return torch.from_numpy(data["embeddings"][rows].astype(np.float32))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="dataset")
    p.add_argument("--out", default="runs/default")
    p.add_argument("--name", default="b23cm1063", help="file stem of <name>.pth and <name>.py (lower-case roll no.)")
    p.add_argument("--recipe", choices=list(RECIPES), default="starter", help="default hyper-parameters (see RECIPES)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float)
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--label-smoothing", type=float)
    p.add_argument("--augment", choices=["starter", "strong"])
    p.add_argument("--mixup", type=float, help="mixup Beta(alpha, alpha); 0 disables")
    p.add_argument("--schedule", choices=["constant", "cosine"])
    p.add_argument("--warmup-epochs", type=int)
    p.add_argument("--guidance", help="embeddings .npz from make_guidance.py (optional)")
    p.add_argument("--guide-weight", type=float, default=0.5)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--include-valid", action="store_true", help="final retrain on train + valid (Phase I, step 4)")
    p.add_argument("--max-train", type=int, default=0, help="use a random subset of N training images (0 = all)")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision on CUDA")
    args = p.parse_args(argv)
    for key, value in RECIPES[args.recipe].items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    seed_everything(args.seed)
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_list = train_samples(os.path.join(args.data_dir, "train"))
    if args.max_train:
        train_list = random.Random(args.seed).sample(train_list, min(args.max_train, len(train_list)))
    valid_list = valid_samples(args.data_dir)
    if args.include_valid:
        train_list += valid_list
    guidance = load_guidance(args.guidance, train_list, args.data_dir) if args.guidance else None

    pin = device.type == "cuda"
    train_loader = DataLoader(
        LabelledImages(train_list, train_transform(args.img_size, args.augment), with_index=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=pin,
        drop_last=True,  # BatchNorm1d in the head needs more than one sample per batch
        generator=torch.Generator().manual_seed(args.seed),
    )
    valid_loader = DataLoader(
        LabelledImages(valid_list, eval_transform(args.img_size)),
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=pin,
    )

    model_file = out / f"{args.name}.py"
    shutil.copyfile(HERE / "model_class.py", model_file)
    model = load_submission_module(model_file).build_model(num_classes=2).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    params = list(model.parameters())
    projector = None
    if guidance is not None:
        projector = nn.Linear(512, guidance.shape[1]).to(device)  # auxiliary, not saved
        params += list(projector.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)  # Adam, as the rules fix
    steps_per_epoch = max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(args.schedule, args.warmup_epochs * steps_per_epoch, args.epochs * steps_per_epoch)
    )
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" and not args.no_amp else None
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    rng = np.random.default_rng(args.seed)
    print(
        f"Device {device} | recipe {args.recipe} | train {len(train_list)} | valid {len(valid_list)} | "
        f"parameters {sum(q.numel() for q in model.parameters()):,} | guidance {guidance is not None}",
        flush=True,
    )

    history, best_acc = [], -1.0
    model_path = out / f"{args.name}.pth"
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            scheduler=scheduler,
            scaler=scaler,
            mixup=args.mixup,
            guidance=guidance,
            projector=projector,
            guide_weight=args.guide_weight,
            rng=rng,
        )
        va_loss, va_acc = run_epoch(model, valid_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "lr": round(scheduler.get_last_lr()[0], 6),
                "train_loss": round(tr_loss, 4),
                "train_acc": round(tr_acc, 4),
                "valid_loss": round(va_loss, 4),
                "valid_acc": round(va_acc, 4),
                "seconds": round(time.time() - t0, 1),
            }
        )
        note = " (valid is in the training data)" if args.include_valid else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs}  train {tr_loss:.4f}/{tr_acc:.4f}  "
            f"valid {va_loss:.4f}/{va_acc:.4f}{note}",
            flush=True,
        )
        # Keep the best validation checkpoint; with --include-valid the validation set is not
        # held out, so the last epoch is kept instead.
        if args.include_valid or va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.to(memory_format=torch.contiguous_format), model_path)  # the FULL model

    (out / "metrics.json").write_text(json.dumps({"config": vars(args), "history": history}, indent=2))
    print(f"Saved {model_path} and {model_file} (best valid accuracy {best_acc:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
