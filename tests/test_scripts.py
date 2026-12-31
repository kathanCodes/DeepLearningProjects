import json
import py_compile
import sys
from pathlib import Path

import pytest
import torch

import age_data
import audit_dataset
import evaluate_submission_student as ev
import train

ROOT = Path(__file__).resolve().parents[1]


def test_evaluation_script_compiles():
    py_compile.compile(str(ROOT / "evaluate_submission_student.py"), doraise=True)


def test_data_helpers(tiny_dataset):
    tr = age_data.train_samples(tiny_dataset / "train")
    assert len(tr) == 24 and [y for _, y in tr] == [0] * 12 + [1] * 12
    va = age_data.valid_samples(tiny_dataset)
    assert len(va) == 8 and age_data.read_labels(tiny_dataset / "valid_labels.csv")["v0001.png"] == 1
    x, y = age_data.LabelledImages(tr, age_data.eval_transform(32))[0]
    assert x.shape == (3, 32, 32) and y == 0
    for mode in ("starter", "strong"):
        assert age_data.train_transform(32, mode)(age_data.Image.open(tr[0][0]).convert("RGB")).shape == (3, 32, 32)
    with pytest.raises(ValueError):
        age_data.train_transform(32, "nope")


def test_train_then_evaluate_in_submission_format(tiny_dataset, tmp_path, monkeypatch):
    out = tmp_path / "run"
    rc = train.main(
        [
            "--data-dir",
            str(tiny_dataset),
            "--out",
            str(out),
            "--name",
            "b23cm1063",
            "--epochs",
            "2",
            "--batch-size",
            "8",
            "--img-size",
            "32",
            "--workers",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    metrics = json.loads((out / "metrics.json").read_text())
    assert len(metrics["history"]) == 2 and 0 <= metrics["history"][-1]["valid_acc"] <= 1

    # The pickle must refer to the submission module (b23cm1063), not to model_class.
    for name in ("b23cm1063", "model_class"):
        sys.modules.pop(name, None)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p).resolve() != ROOT])
    acc = ev.main(
        [
            "--model_path",
            str(out / "b23cm1063.pth"),
            "--model_file",
            str(out / "b23cm1063.py"),
            "--data_dir",
            str(tiny_dataset),
            "--valid",
            "--num_workers",
            "0",
        ]
    )
    assert 0 <= acc <= 100


def test_evaluate_rejects_state_dict(tiny_dataset, tmp_path):
    from model_class import build_model

    path = tmp_path / "weights.pth"
    torch.save(build_model().state_dict(), path)
    with pytest.raises(SystemExit):
        ev.main(
            [
                "--model_path",
                str(path),
                "--model_file",
                str(ROOT / "model_class.py"),
                "--data_dir",
                str(tiny_dataset),
                "--num_workers",
                "0",
            ]
        )


def test_audit_finds_leakage(tiny_dataset, tmp_path):
    # Copy one training image into valid: the audit must flag it as an exact duplicate.
    src = next((tiny_dataset / "train" / "0").iterdir())
    (tiny_dataset / "valid" / "dup.png").write_bytes(src.read_bytes())
    with open(tiny_dataset / "valid_labels.csv", "a") as fh:
        fh.write("dup.png,0,Public\n")
    report, _ = audit_dataset.audit(str(tiny_dataset))
    assert report["leakage"]["exact_duplicates"] == 1
    assert report["splits"]["train"]["0"]["sizes"] == {"32x32": 12}
    assert report["splits"]["train"]["0"]["brightness"] < report["splits"]["train"]["1"]["brightness"]
    assert audit_dataset.main(["--data-dir", str(tiny_dataset), "--out", str(tmp_path / "a"), "--sheets"]) == 0
    assert (tmp_path / "a" / "sheet_valid_1.png").exists()


def test_slice_metrics():
    import slice_eval

    preds = {"a.png": 0, "b.png": 1, "c.png": 1, "d.png": 0}
    labels = {"a.png": 0, "b.png": 1, "c.png": 0, "d.png": 1}
    res = slice_eval.slice_metrics(preds, labels, {"a.png": "aligned", "b.png": "aligned", "c.png": "counter"})
    assert res["all"]["accuracy"] == 0.5
    assert res["aligned"]["accuracy"] == 1.0 and res["counter"]["accuracy"] == 0.0
    assert res["unassigned"]["n"] == 1 and res["counter"]["confusion"] == [[0, 1], [0, 0]]


def test_improved_recipe_with_guidance_and_mixup(tiny_dataset, tmp_path):
    import numpy as np

    import make_guidance

    samples = age_data.train_samples(tiny_dataset / "train") + age_data.valid_samples(tiny_dataset)
    keys = [str(Path(p).relative_to(tiny_dataset)).replace("\\", "/") for p, _ in samples]
    rng = np.random.default_rng(0)
    emb = make_guidance.remove_direction(rng.normal(size=(len(keys), 16)), rng.normal(size=16))
    path = tmp_path / "g.npz"
    np.savez(path, keys=np.array(keys), embeddings=emb.astype(np.float16))
    out = tmp_path / "run"
    assert (
        train.main(
            [
                "--data-dir",
                str(tiny_dataset),
                "--out",
                str(out),
                "--recipe",
                "improved",
                "--epochs",
                "2",
                "--batch-size",
                "8",
                "--img-size",
                "32",
                "--workers",
                "0",
                "--device",
                "cpu",
                "--guidance",
                str(path),
            ]
        )
        == 0
    )
    m = json.loads((out / "metrics.json").read_text())
    assert m["config"]["mixup"] == 0.2 and m["config"]["augment"] == "strong" and len(m["history"]) == 2
    assert m["history"][-1]["lr"] < m["history"][0]["lr"]  # cosine decay
    saved = torch.load(out / "b23cm1063.pth", weights_only=False)
    assert not any("projector" in k for k in saved.state_dict())  # the guidance head is not saved


def test_remove_direction_is_orthogonal():
    import numpy as np

    import make_guidance

    rng = np.random.default_rng(1)
    d = rng.normal(size=8)
    out = make_guidance.remove_direction(rng.normal(size=(5, 8)), d)
    assert np.allclose(out @ d, 0, atol=1e-6) and np.allclose(np.linalg.norm(out, axis=1), 1)


def test_as_embeddings_handles_transformers_4_and_5():
    from types import SimpleNamespace

    import make_guidance

    t = torch.ones(2, 4)
    assert make_guidance.as_embeddings(t) is t
    assert make_guidance.as_embeddings(SimpleNamespace(pooler_output=t)) is t
