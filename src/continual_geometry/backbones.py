from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class MLPBackbone(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512, out_dim: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(inplace=True),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleCNNBackbone(nn.Module):
    def __init__(self, in_channels: int = 3, width: int = 64, out_dim: int = 512) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, width, kernel_size=3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(width * 4, out_dim), nn.ReLU(inplace=True))
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x))


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class ResNetBackbone(nn.Module):
    def __init__(self, in_channels: int = 3, small_image: bool = False) -> None:
        super().__init__()
        self.in_planes = 64
        if small_image:
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
            )
            self.maxpool = nn.Identity()
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
            )
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_dim = 512

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(self.in_planes, planes, stride=stride)]
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_planes, planes, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


def infer_input_spec(backbone_name: str, benchmark_cfg=None) -> Tuple[int, int]:
    if benchmark_cfg is not None:
        image_size = int(getattr(benchmark_cfg, "image_size", 32))
        dataset_name = str(getattr(benchmark_cfg, "dataset_name", "")).lower()
        in_channels = 1 if "mnist" in dataset_name else 3
        return in_channels, image_size

    name = backbone_name.lower()
    if "mnist" in name or "gray" in name or "grey" in name:
        return 1, 28
    if "tiny" in name:
        return 3, 64
    return 3, 32


def build_backbone(backbone_name: str, benchmark_cfg=None) -> Tuple[nn.Module, int]:
    name = backbone_name.lower()
    in_channels, image_size = infer_input_spec(name, benchmark_cfg=benchmark_cfg)

    if name in {"resnet18", "resnet", "resnet18_cifar", "resnet18_tiny", "resnet18_mnist"}:
        backbone = ResNetBackbone(in_channels=in_channels, small_image=image_size <= 32)
        return backbone, backbone.out_dim
    if name in {"cnn", "simple_cnn", "cnn_cifar", "cnn_tiny", "cnn_mnist"}:
        backbone = SimpleCNNBackbone(in_channels=in_channels)
        return backbone, backbone.out_dim
    if name in {"mlp", "mlp_mnist", "mlp_flatten"}:
        backbone = MLPBackbone(input_dim=in_channels * image_size * image_size)
        return backbone, backbone.out_dim

    raise KeyError(f"Unsupported backbone: {backbone_name}")
