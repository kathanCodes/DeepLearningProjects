"""Pre-compute foundation-model embeddings to guide training (optional, used by ``train.py --guidance``).

The assignment allows pretrained foundation models "only as references (e.g. for
embeddings or guidance)". This script embeds every training (and validation) image
with CLIP once. ``train.py`` then adds an auxiliary loss that pulls a linear
projection of the ResNet-18 features towards these embeddings; the projection is
discarded and only the from-scratch ResNet-18 is saved.

Because the training labels are confounded with gender (docs/REPORT.md, D-2), the
gender direction is removed from the embeddings by default: it is estimated from
text prompts ("a photo of a man" minus "a photo of a woman"), and each image
embedding is projected onto its orthogonal complement [Chuang et al., 2023]. The
guidance therefore carries CLIP's age-related information without its gender axis.

    pip install transformers            # once; downloads the CLIP weights (~600 MB) on first use
    python make_guidance.py --data-dir dataset --out guidance/clip_b32.npz
    python train.py --recipe improved --guidance guidance/clip_b32.npz --out runs/guided

Check with your instructor that embedding guidance counts as "reference" use.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from age_data import train_samples, valid_samples

GENDER_PROMPTS = (
    ["a photo of a man", "a photo of a boy", "a photo of a male face"],
    ["a photo of a woman", "a photo of a girl", "a photo of a female face"],
)


def as_embeddings(output) -> torch.Tensor:
    """``get_*_features`` returns a tensor in transformers 4 and a model output whose
    ``pooler_output`` holds the projected embeddings in transformers 5."""
    return output if isinstance(output, torch.Tensor) else output.pooler_output


def remove_direction(emb: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Project rows of ``emb`` onto the complement of ``direction`` and re-normalise."""
    d = direction / np.linalg.norm(direction)
    out = emb - np.outer(emb @ d, d)
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-8)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="dataset")
    p.add_argument("--out", default="guidance/clip_b32.npz")
    p.add_argument("--model", default="openai/clip-vit-base-patch32")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--keep-gender", action="store_true", help="do not remove the gender direction")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    from transformers import CLIPModel, CLIPProcessor  # optional dependency

    device = torch.device(args.device)
    model = CLIPModel.from_pretrained(args.model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.model)

    samples = train_samples(os.path.join(args.data_dir, "train")) + valid_samples(args.data_dir)
    keys, chunks = [], []
    with torch.no_grad():
        for start in range(0, len(samples), args.batch_size):
            batch = samples[start : start + args.batch_size]
            images = [Image.open(path).convert("RGB") for path, _ in batch]
            inputs = processor(images=images, return_tensors="pt").to(device)
            feats = as_embeddings(model.get_image_features(**inputs))
            chunks.append(torch.nn.functional.normalize(feats, dim=1).cpu().numpy())
            keys += [os.path.relpath(path, args.data_dir).replace(os.sep, "/") for path, _ in batch]
            print(f"\r{start + len(batch)}/{len(samples)} images", end="", flush=True)
        print()
        emb = np.concatenate(chunks)
        if not args.keep_gender:
            text = processor(text=GENDER_PROMPTS[0] + GENDER_PROMPTS[1], return_tensors="pt", padding=True).to(device)
            t = torch.nn.functional.normalize(as_embeddings(model.get_text_features(**text)), dim=1).cpu().numpy()
            k = len(GENDER_PROMPTS[0])
            emb = remove_direction(emb, t[:k].mean(0) - t[k:].mean(0))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        keys=np.array(keys),
        embeddings=emb.astype(np.float16),
        model=args.model,
        gender_removed=not args.keep_gender,
    )
    print(f"Wrote {out}: {emb.shape[0]} x {emb.shape[1]} embeddings (gender direction removed: {not args.keep_gender})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
