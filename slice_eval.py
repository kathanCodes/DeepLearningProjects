"""Accuracy per slice of the validation set, to expose shortcut learning.

Overall accuracy can hide a model that is right only where a spurious cue agrees with
the label. Give a CSV ``image,slice`` (any slice names, for example "aligned" /
"counter" for images where a suspected cue agrees or disagrees with the label) and
this prints accuracy and a confusion matrix per slice. Images without a slice are
reported as "unassigned".

    python slice_eval.py --model_path runs/x/b23cm1063.pth --model_file runs/x/b23cm1063.py \\
        --data_dir dataset --slices my_slices.csv --out runs/x/slices.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

import torch

import evaluate_submission_student as ev


def slice_metrics(preds: dict[str, int], labels: dict[str, int], slices: dict[str, str]) -> dict:
    out: dict[str, dict] = defaultdict(lambda: {"n": 0, "correct": 0, "confusion": [[0, 0], [0, 0]]})
    for img, pred in preds.items():
        if img not in labels:
            continue
        for name in ("all", slices.get(img, "unassigned")):
            s = out[name]
            s["n"] += 1
            s["correct"] += int(pred == labels[img])
            s["confusion"][labels[img]][pred] += 1
    for s in out.values():
        s["accuracy"] = round(s["correct"] / s["n"], 4) if s["n"] else None
    return dict(out)


def read_slices(path: str) -> dict[str, str]:
    with open(path, newline="") as fh:
        return {row["image"]: row["slice"] for row in csv.DictReader(fh)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_path", required=True)
    p.add_argument("--model_file", required=True)
    p.add_argument("--data_dir", default="dataset")
    p.add_argument("--slices", required=True, help="CSV with columns image,slice")
    p.add_argument("--out", help="optional JSON output path")
    p.add_argument("--num_workers", type=int, default=ev.NUM_WORKERS)
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev.import_model_module(args.model_file)
    model = ev.load_model(args.model_path, device)
    preds = ev.predict_flat(model, f"{args.data_dir}/valid", device, num_workers=args.num_workers)
    labels = ev.read_labels(f"{args.data_dir}/valid_labels.csv")
    result = slice_metrics(preds, labels, read_slices(args.slices))
    for name, s in sorted(result.items()):
        print(f"{name:<12} n={s['n']:<4} accuracy={s['accuracy']}  confusion[true][pred]={s['confusion']}")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
