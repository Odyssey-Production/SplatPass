"""The network of DA3MONO-LARGE, forward only: depth and sky from one picture.

Adapted from Depth Anything 3, Copyright (c) 2025 ByteDance Ltd. and/or its affiliates, whose
image transformer is DINOv2, Copyright (c) Meta Platforms, Inc. and affiliates. Both are under the
Apache License 2.0: https://github.com/ByteDance-Seed/Depth-Anything-3. Only what this one model
runs is kept, so that the tool needs none of the packages of the original. The names of the
layers are those of the published weights.
"""

import torch
from torch import Tensor, nn
from torch.nn.functional import interpolate, scaled_dot_product_attention

PATCH = 14
WIDTH, DEPTH, HEADS = 1024, 24, 16
TAKEN = (4, 11, 17, 23)
"""Blocks of the transformer whose output the head reads."""
STAGES = (256, 512, 1024, 1024)
FEATURES = 256
GRID = 37
"""Patches along each side of the position table the model was trained with."""


class DepthNet(nn.Module):
    """Pictures in, depth and sky out."""

    def __init__(self) -> None:
        super().__init__()
        # A ModuleDict names its parts as an attribute would, and keeps them typed.
        self.backbone = nn.ModuleDict({"pretrained": _Transformer()})
        self.head = _Head()

    def forward(self, pictures: Tensor) -> tuple[Tensor, Tensor]:
        """Estimate the depth and the sky.

        Args:
            pictures: N x 3 x height x width, sides multiples of `PATCH`, normalised for ImageNet.

        Returns:
            N x height x width depths, relative and larger when farther, and as many sky values,
            larger where the sky is more certain.
        """
        rows, columns = pictures.shape[-2] // PATCH, pictures.shape[-1] // PATCH
        tokens = self.backbone["pretrained"](pictures)
        # As the authors do: only the transformer runs in half precision.
        with torch.autocast(pictures.device.type, enabled=False):
            return self.head([part.float() for part in tokens], rows, columns)


class _Transformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, WIDTH, PATCH, PATCH)})
        self.cls_token = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + GRID * GRID, WIDTH))
        self.blocks = nn.ModuleList(_Block() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)

    def forward(self, pictures: Tensor) -> list[Tensor]:
        patches = self.patch_embed["proj"](pictures)
        rows, columns = patches.shape[-2:]
        x = torch.cat([self.cls_token.expand(len(pictures), -1, -1), patches.flatten(2).mT], 1)
        x = x + self._positions(rows, columns).to(x.dtype)
        taken = []
        for number, block in enumerate(self.blocks):
            x = block(x)
            if number in TAKEN:
                taken.append(self.norm(x)[:, 1:])
        return taken

    def _positions(self, rows: int, columns: int) -> Tensor:
        """The position table, stretched to the patches of this picture."""
        if rows == columns == GRID:
            return self.pos_embed
        table = self.pos_embed[:, 1:].float().reshape(1, GRID, GRID, WIDTH).permute(0, 3, 1, 2)
        # The 0.1 is part of how the model was trained.
        scale = ((rows + 0.1) / GRID, (columns + 0.1) / GRID)
        table = interpolate(table, scale_factor=scale, mode="bicubic")
        table = table.permute(0, 2, 3, 1).reshape(1, rows * columns, WIDTH)
        return torch.cat([self.pos_embed[:, :1].float(), table], 1)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.attn = nn.ModuleDict(
            {"qkv": nn.Linear(WIDTH, 3 * WIDTH), "proj": nn.Linear(WIDTH, WIDTH)}
        )
        self.ls1 = _Scale()
        self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.mlp = nn.ModuleDict(
            {"fc1": nn.Linear(WIDTH, 4 * WIDTH), "fc2": nn.Linear(4 * WIDTH, WIDTH)}
        )
        self.ls2 = _Scale()

    def forward(self, x: Tensor) -> Tensor:
        count, length, _ = x.shape
        qkv = self.attn["qkv"](self.norm1(x)).reshape(count, length, 3, HEADS, WIDTH // HEADS)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        mixed = scaled_dot_product_attention(query, key, value)
        x = x + self.ls1(self.attn["proj"](mixed.transpose(1, 2).reshape(count, length, WIDTH)))
        return x + self.ls2(self.mlp["fc2"](nn.functional.gelu(self.mlp["fc1"](self.norm2(x)))))


class _Scale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(WIDTH))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class _Head(nn.Module):
    """Brings the four outputs of the transformer together, from coarse to fine."""

    def __init__(self) -> None:
        super().__init__()
        self.projects = nn.ModuleList(nn.Conv2d(WIDTH, width, 1) for width in STAGES)
        first, second, _, fourth = STAGES
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(first, first, 4, 4),
                nn.ConvTranspose2d(second, second, 2, 2),
                nn.Identity(),
                nn.Conv2d(fourth, fourth, 3, 2, 1),
            ]
        )
        parts: dict[str, nn.Module] = {
            f"layer{number}_rn": nn.Conv2d(width, FEATURES, 3, 1, 1, bias=False)
            for number, width in enumerate(STAGES, 1)
        }
        parts |= {f"refinenet{number}": _Fusion(lateral=number < 4) for number in range(1, 5)}
        parts["output_conv1"] = nn.Conv2d(FEATURES, FEATURES // 2, 3, 1, 1)
        parts["output_conv2"] = _output()
        parts["sky_output_conv2"] = _output()
        self.scratch = nn.ModuleDict(parts)

    def forward(self, tokens: list[Tensor], rows: int, columns: int) -> tuple[Tensor, Tensor]:
        scratch = self.scratch
        maps = []
        for part, project, resize in zip(tokens, self.projects, self.resize_layers, strict=True):
            grid = part.mT.reshape(len(part), WIDTH, rows, columns)
            maps.append(resize(project(grid)))
        first = scratch["layer1_rn"](maps[0])
        second = scratch["layer2_rn"](maps[1])
        third = scratch["layer3_rn"](maps[2])
        fourth = scratch["layer4_rn"](maps[3])
        x = scratch["refinenet4"](fourth, None, third.shape[-2:])
        x = scratch["refinenet3"](x, third, second.shape[-2:])
        x = scratch["refinenet2"](x, second, first.shape[-2:])
        x = scratch["refinenet1"](x, first, None)
        x = _resize(scratch["output_conv1"](x), (rows * PATCH, columns * PATCH))
        depth = scratch["output_conv2"](x)[:, 0].exp()
        return depth, scratch["sky_output_conv2"](x)[:, 0].relu()


class _Fusion(nn.Module):
    def __init__(self, lateral: bool) -> None:
        super().__init__()
        if lateral:
            self.resConfUnit1 = _Residual()
        self.resConfUnit2 = _Residual()
        self.out_conv = nn.Conv2d(FEATURES, FEATURES, 1)

    def forward(self, x: Tensor, side: Tensor | None, size: tuple[int, int] | None) -> Tensor:
        if side is not None:
            x = x + self.resConfUnit1(side)
        x = self.resConfUnit2(x)
        return self.out_conv(_resize(x, size or (2 * x.shape[-2], 2 * x.shape[-1])))


class _Residual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(FEATURES, FEATURES, 3, 1, 1)
        self.conv2 = nn.Conv2d(FEATURES, FEATURES, 3, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.conv2(self.conv1(x.relu()).relu())


def _output() -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(FEATURES // 2, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 1, 1))


def _resize(x: Tensor, size: tuple[int, int]) -> Tensor:
    return interpolate(x, size=size, mode="bilinear", align_corners=True)
