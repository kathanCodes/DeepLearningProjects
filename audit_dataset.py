"""Audit the dataset before training: sizes, class balance, colour statistics and leakage.

Answers the assignment's hint ("check train and valid images and see if there
is some pattern") with numbers where numbers are possible:

* image sizes and modes per split (the README says 256x256; the files are 128x128),
* class balance,
* per-class colour and sharpness statistics (a low-level shortcut would show here),
* exact duplicates (SHA-1) and near-duplicates (256-bit difference hash) between
  train and valid, which would inflate validation accuracy.

Shortcuts that are *semantic*, such as the gender confound documented in
docs/REPORT.md, need a human look: ``--sheets`` writes per-class contact sheets
to the output folder (they show real people's faces, so they are git-ignored).

    python audit_dataset.py --data-dir dataset --out audit
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from age_data import train_samples, valid_samples


def difference_hash(img: Image.Image, size: int = 16) -> int:
    """256-bit difference hash: sign of horizontal gradients of a grey-scale thumbnail.

    An 8x8 average hash is too coarse for aligned face crops: on this dataset it matched
    eight train/valid pairs of different people. A 16x16 dHash separates them.
    """
    a = np.asarray(img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR), dtype=np.float32)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def image_stats(path: str) -> dict:
    with Image.open(path) as im:
        size, mode = im.size, im.mode
        a = np.asarray(im.convert("RGB"), dtype=np.float32)
        dhash = difference_hash(im)
    grey = a.mean(axis=2)
    return {
        "size": f"{size[0]}x{size[1]}",
        "mode": mode,
        "brightness": float(a.mean()),
        "contrast": float(a.std()),
        "chroma": float(np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()),
        "sharpness": float(np.abs(np.diff(grey, 2, 0)).mean() + np.abs(np.diff(grey, 2, 1)).mean()),
        "sha1": hashlib.sha1(Path(path).read_bytes()).hexdigest(),
        "dhash": dhash,
    }


def summarise(rows: list[dict]) -> dict:
    keys = ("brightness", "contrast", "chroma", "sharpness")
    return {
        "n": len(rows),
        "sizes": dict(Counter(r["size"] for r in rows)),
        "modes": dict(Counter(r["mode"] for r in rows)),
        **{k: round(float(np.mean([r[k] for r in rows])), 2) for k in keys},
    }


def contact_sheet(paths: list[str], out: Path, cols: int = 12, tile: int = 96) -> None:
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile))
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            sheet.paste(im.convert("RGB").resize((tile, tile)), ((i % cols) * tile, (i // cols) * tile))
    sheet.save(out)


def audit(data_dir: str, max_train: int = 0, seed: int = 42, near: int = 24) -> tuple[dict, dict]:
    train = train_samples(Path(data_dir) / "train")
    if max_train:
        train = random.Random(seed).sample(train, min(max_train, len(train)))
    valid = valid_samples(data_dir)
    stats = {p: image_stats(p) for p, _ in train + valid}

    report = {"splits": {}}
    for split, samples in (("train", train), ("valid", valid)):
        report["splits"][split] = {
            str(label): summarise([stats[p] for p, y in samples if y == label]) for label in (0, 1)
        }

    train_sha = {stats[p]["sha1"]: p for p, _ in train}
    exact = [(p, train_sha[stats[p]["sha1"]]) for p, _ in valid if stats[p]["sha1"] in train_sha]
    train_hashes = [stats[p]["dhash"] for p, _ in train]
    near_dupes = []
    for p, _ in valid:
        dist = np.array([(h ^ stats[p]["dhash"]).bit_count() for h in train_hashes])
        if dist.size and dist.min() <= near:
            near_dupes.append((p, train[int(dist.argmin())][0], int(dist.min())))
    report["leakage"] = {
        "exact_duplicates": len(exact),
        "near_duplicates": len(near_dupes),
        "near_threshold_bits": near,
        "examples": [{"valid": Path(v).name, "train": Path(t).name, "bits": d} for v, t, d in near_dupes[:20]],
    }
    report["train_images_audited"] = len(train)
    return report, {"train": train, "valid": valid}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="dataset")
    p.add_argument("--out", default="audit")
    p.add_argument("--max-train", type=int, default=0, help="audit a random subset of N training images")
    p.add_argument("--sheets", action="store_true", help="also write per-class contact sheets")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    report, samples = audit(args.data_dir, args.max_train, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    if args.sheets:
        rng = random.Random(args.seed)
        for split, items in samples.items():
            for label in (0, 1):
                paths = [q for q, y in items if y == label]
                contact_sheet(rng.sample(paths, min(96, len(paths))), out / f"sheet_{split}_{label}.png")
    print(json.dumps(report["splits"], indent=2))
    print("leakage:", {k: v for k, v in report["leakage"].items() if k != "examples"})
    print(f"Written {out / 'audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
