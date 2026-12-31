import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def tiny_dataset(tmp_path):
    """A dataset with the real layout: train/0, train/1, flat valid/ and valid_labels.csv."""
    rng = np.random.default_rng(0)

    def img(label):
        base = 60 if label == 0 else 190  # a separable signal so a tiny model can learn it
        arr = np.clip(base + rng.normal(0, 20, (32, 32, 3)), 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    for label in (0, 1):
        d = tmp_path / "train" / str(label)
        d.mkdir(parents=True)
        for i in range(12):
            img(label).save(d / f"{label}{i:04d}.png")
    (tmp_path / "valid").mkdir()
    lines = ["image,label,usage"]
    for i in range(8):
        label = i % 2
        img(label).save(tmp_path / "valid" / f"v{i:04d}.png")
        lines.append(f"v{i:04d}.png,{label},Public")
    (tmp_path / "valid_labels.csv").write_text("\n".join(lines) + "\n")
    return tmp_path
