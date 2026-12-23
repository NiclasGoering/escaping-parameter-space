"""Networks trained in the paper.

Every model exposes its linear readout as ``model.readout``. The representation certified in the
paper is exactly the input of that layer, which lets one function extract it for all architectures.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU, "tanh": nn.Tanh}


# ----------------------------------------------------------------------------------------------
# Fully connected network (Tables 2 and 3, Figure 3)
# ----------------------------------------------------------------------------------------------
class FFNN(nn.Module):
    """``depth`` hidden layers of equal width, followed by a linear readout."""

    def __init__(self, input_dim: int, width: int, depth: int, activation: str, num_classes: int) -> None:
        super().__init__()
        self.activation = ACTIVATIONS[activation]()
        self.hidden_layers = nn.ModuleList()
        for layer_index in range(depth):
            layer = nn.Linear(input_dim if layer_index == 0 else width, width)
            if activation in ("tanh", "gelu"):
                gain = nn.init.calculate_gain("tanh") if activation == "tanh" else 1.0
                nn.init.xavier_normal_(layer.weight, gain=gain)
            else:
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
            self.hidden_layers.append(layer)
        self.readout = nn.Linear(width, num_classes)
        nn.init.xavier_normal_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward_with_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return the logits and the activations of every hidden layer."""
        x = x.flatten(1)
        hidden = []
        for layer in self.hidden_layers:
            x = self.activation(layer(x))
            hidden.append(x)
        return self.readout(x), hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_hidden(x)[0]


# ----------------------------------------------------------------------------------------------
# Torchvision ResNets with a CIFAR stem (Tables 2 and 3, Figure 1b)
# ----------------------------------------------------------------------------------------------
class TorchvisionResNet(nn.Module):
    """ResNet-18 or ResNet-50 with a 3x3 stride-1 first convolution and no max-pooling."""

    def __init__(self, arch: str, in_channels: int, activation: str, num_classes: int) -> None:
        super().__init__()
        net = getattr(torchvision.models, arch)(weights=None, num_classes=num_classes)
        net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        _replace_relu(net, activation)
        self.net = net

    @property
    def readout(self) -> nn.Module:
        return self.net.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _replace_relu(module: nn.Module, activation: str) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.ReLU):
            setattr(module, name, ACTIVATIONS[activation]())
        else:
            _replace_relu(child, activation)


# ----------------------------------------------------------------------------------------------
# Small vision transformer (Tables 2 and 3)
# ----------------------------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    """Pre-norm transformer encoder block."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float, activation: str) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            ACTIVATIONS[activation](),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    """ViT with a class token; the representation is that token after the final layer norm."""

    def __init__(
        self,
        image_size: int,
        in_channels: int,
        num_classes: int,
        activation: str,
        patch_size: int,
        embed_dim: int,
        depth: int,
        heads: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        num_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(embed_dim, heads, mlp_ratio, dropout, activation) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.readout = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(tokens), -1, -1), tokens], dim=1)
        x = self.pos_drop(x + self.pos_embed)
        for block in self.blocks:
            x = block(x)
        return self.readout(self.norm(x)[:, 0])


# ----------------------------------------------------------------------------------------------
# ResNet-18 with adjustable width (Figures 2 and 4)
# ----------------------------------------------------------------------------------------------
class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, channels: int, stride: int, activation: str) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = ACTIVATIONS[activation]()
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride=stride, bias=False), nn.BatchNorm2d(channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class CifarResNet18(nn.Module):
    """ResNet-18 for 32x32 inputs whose four stages have width, 2x, 4x and 8x width channels.

    The standard network has ``width=64``.
    """

    def __init__(self, width: int = 64, activation: str = "relu", num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.act = ACTIVATIONS[activation]()
        blocks = []
        in_channels = width
        for stage in range(4):
            channels = width * 2**stage
            for stride in (1 if stage == 0 else 2, 1):
                blocks.append(BasicBlock(in_channels, channels, stride, activation))
                in_channels = channels
        self.blocks = nn.Sequential(*blocks)
        self.readout = nn.Linear(in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.act(self.bn1(self.conv1(x))))
        return self.readout(F.adaptive_avg_pool2d(x, 1).flatten(1))
