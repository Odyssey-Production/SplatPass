"""Depth and sky of every frame, from the model DA3MONO-LARGE.

The weights are not part of the tool: they are downloaded from their official source at the first
use, at one revision, and checked.
"""

import hashlib
import json
import logging
import struct
import urllib.request
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor

from splatpass.cache import replace
from splatpass.depthnet import PATCH, DepthNet
from splatpass.popsift import cache_folder

log = logging.getLogger(__name__)

REVISION = "f465978e618db8cc79c83b8bbf24964857db1875"
URL = f"https://huggingface.co/depth-anything/DA3MONO-LARGE/resolve/{REVISION}/model.safetensors"
SIZE = 1_336_734_448
SHA256 = "7a799a7f95eb8d4c404c2ca8be3dc3276b350a417ddc4420db72ba850cc0e960"
LONG_SIDE = 504
"""Longest side of the pictures the model reads, in pixels; what it was made for."""
SKY = 0.3
"""Above this sky value a pixel is sky, the threshold of the authors."""


def weights_file() -> Path:
    """Where the weights are kept once downloaded."""
    return cache_folder() / f"da3mono-large-{REVISION[:8]}.safetensors"


def fetch_weights() -> Path:
    """Download the weights unless they are there.

    Returns:
        The file.

    Raises:
        OSError: The download failed, or what came is not the expected file.
    """
    path = weights_file()
    if is_expected(path):
        return path
    log.info("downloading the depth model, %.1f GB, once: %s", SIZE / 1e9, URL)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    digest, got, told = hashlib.sha256(), 0, 0
    try:
        with urllib.request.urlopen(URL, timeout=60) as source, part.open("wb") as target:
            while block := source.read(1 << 20):
                target.write(block)
                digest.update(block)
                got += len(block)
                if got * 10 // SIZE > told:
                    told = got * 10 // SIZE
                    log.info("depth model: %d %%", 10 * told)
    except OSError as error:
        part.unlink(missing_ok=True)
        message = f"cannot download the depth model from {URL}: {error}; check the network"
        raise OSError(f"{message}, or put the file at {path}") from error
    if got != SIZE or digest.hexdigest() != SHA256:
        part.unlink()
        raise OSError(f"the depth model from {URL} is not the expected file; run again")
    replace(part, path)
    return path


def is_expected(path: Path) -> bool:
    """Whether the file is there and holds the published weights."""
    if not path.is_file() or path.stat().st_size != SIZE:
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == SHA256


def read_safetensors(path: Path) -> dict[str, Tensor]:
    """The tensors of a safetensors file of 32 bit floats."""
    with path.open("rb") as file:
        length = struct.unpack("<Q", file.read(8))[0]
        table = json.loads(file.read(length))
        table.pop("__metadata__", None)
        tensors = {}
        for name, entry in table.items():
            if entry["dtype"] != "F32":
                raise ValueError(f"{path}: {name} is {entry['dtype']}, not F32")
            start, end = entry["data_offsets"]
            file.seek(8 + length + start)
            data = bytearray(file.read(end - start))
            tensors[name] = torch.frombuffer(data, dtype=torch.float32).reshape(entry["shape"])
    return tensors


def load_model(path: Path, device: str) -> DepthNet:
    """The network with its weights, ready to run."""
    with torch.device("meta"):
        net = DepthNet()
    state = {name.removeprefix("model."): t for name, t in read_safetensors(path).items()}
    net.load_state_dict(state, assign=True)
    return net.to(device).eval()


def model_size(width: int, height: int) -> tuple[int, int]:
    """Width and height the model reads a picture at."""
    scale = LONG_SIDE / max(width, height)
    patches = [max(1, round(side * scale / PATCH)) for side in (width, height)]
    return patches[0] * PATCH, patches[1] * PATCH


@torch.no_grad()
def estimate(frames: Iterable[np.ndarray], net: DepthNet) -> dict[str, Tensor]:
    """Depth and sky of every frame.

    Each frame is read alone: the scale of the depth changes from one to the next, and has to be
    fitted to the scene.

    Args:
        frames: Height x width x 3 arrays of 16 bit RGB.
        net: From `load_model`.

    Returns:
        "depth", frames x h x w half floats, relative, larger when farther, at the size the model
        reads; "sky", half floats of the same size, sky where `SKY` or more. In the sky the depth
        tells nothing: it is the farthest of the rest, as the authors set it.
    """
    device = next(net.parameters()).device
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
    deviation = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]
    depths, skies = [], []
    for frame in frames:
        size = model_size(frame.shape[1], frame.shape[0])
        small = cv2.resize(frame.astype(np.float32) / 65535, size, interpolation=cv2.INTER_AREA)
        picture = torch.from_numpy(small).to(device).permute(2, 0, 1)
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            depth, sky = net(((picture - mean) / deviation)[None])
        depth, sky = depth[0].float(), sky[0].float()
        depths.append(_farthest_in_sky(depth, sky).half().cpu())
        skies.append(sky.half().cpu())
    return {"depth": torch.stack(depths), "sky": torch.stack(skies)}


def _farthest_in_sky(depth: Tensor, sky: Tensor) -> Tensor:
    """Give the sky the 99th percentile of the depth outside it."""
    outside = depth[sky < SKY]
    if outside.numel() <= 10 or depth.numel() - outside.numel() <= 10:
        return depth
    far = outside.sort().values[int(0.99 * (outside.numel() - 1))]
    return torch.where(sky < SKY, depth, far)
