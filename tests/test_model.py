import pytest
import torch
import torch.nn as nn
from torchvision.models.resnet import BasicBlock

from model_class import GaussianNoise, MyAgeClassifier, build_model

RESNET18_BACKBONE_PARAMS = 11_176_512  # torchvision resnet18 (11,689,512) without its 1000-way fc


def test_output_shape_and_parameter_count():
    model = build_model().eval()
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 2)
    backbone = sum(p.numel() for p in model.backbone.parameters())
    head = sum(p.numel() for p in model.robust_head.parameters())
    assert backbone == RESNET18_BACKBONE_PARAMS
    assert head == 512 * 256 + 256 + 2 * 256 + 256 * 2 + 2


def test_backbone_is_an_unmodified_resnet18():
    """The assignment forbids changing ResNet-18's depth or core layers."""
    b = build_model().backbone
    assert [len(getattr(b, f"layer{i}")) for i in range(1, 5)] == [2, 2, 2, 2]
    assert all(isinstance(m, BasicBlock) for i in range(1, 5) for m in getattr(b, f"layer{i}"))
    assert b.conv1.weight.shape == (64, 3, 7, 7)
    assert isinstance(b.fc, nn.Identity)


def test_trained_from_scratch_initialisation_is_seeded():
    torch.manual_seed(0)
    a = build_model().state_dict()
    torch.manual_seed(0)
    b = build_model().state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    head_linear = build_model().robust_head[1]
    assert head_linear.weight.std().item() == pytest.approx(0.01, rel=0.1)
    assert torch.count_nonzero(head_linear.bias) == 0


def test_gaussian_noise_only_in_training():
    layer = GaussianNoise(std=0.15)
    x = torch.ones(1000, 16)
    assert torch.equal(layer.eval()(x), x)
    noisy = layer.train()(x)
    assert not torch.equal(noisy, x)
    assert (noisy - x).std().item() == pytest.approx(0.15, rel=0.1)


def test_eval_mode_is_deterministic():
    model = MyAgeClassifier().eval()
    x = torch.randn(4, 3, 64, 64)
    assert torch.equal(model(x), model(x))
