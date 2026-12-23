import hashlib
import json
import struct

import numpy as np
import pytest
import torch

from splatpass import depth


def _write(path, tensors: dict) -> None:
    table, blocks, end = {}, [], 0
    for name, tensor in tensors.items():
        block = tensor.numpy().tobytes()
        offsets = [end, end + len(block)]
        table[name] = {"dtype": "F32", "shape": list(tensor.shape), "data_offsets": offsets}
        blocks.append(block)
        end += len(block)
    head = json.dumps(table).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blocks))


def test_tensors_are_read_back(tmp_path) -> None:
    written = {"a": torch.arange(6.0).reshape(2, 3), "b.c": torch.tensor([1.5])}
    _write(tmp_path / "w", written)
    read = depth.read_safetensors(tmp_path / "w")
    assert read.keys() == written.keys()
    assert all(torch.equal(read[name], written[name]) for name in written)


@pytest.fixture
def source(tmp_path, monkeypatch) -> bytes:
    """A small file in place of the published weights."""
    content = b"weights" * 1000
    (tmp_path / "published").write_bytes(content)
    monkeypatch.setenv("SPLATPASS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(depth, "URL", (tmp_path / "published").as_uri())
    monkeypatch.setattr(depth, "SIZE", len(content))
    monkeypatch.setattr(depth, "SHA256", hashlib.sha256(content).hexdigest())
    return content


def test_the_weights_are_fetched_once(source, monkeypatch) -> None:
    path = depth.fetch_weights()
    assert path.read_bytes() == source
    monkeypatch.setattr(depth, "URL", "file:///nowhere")
    assert depth.fetch_weights() == path


def test_another_file_is_refused(source, monkeypatch) -> None:
    monkeypatch.setattr(depth, "SHA256", "0" * 64)
    with pytest.raises(OSError, match="not the expected file"):
        depth.fetch_weights()
    assert not list(depth.weights_file().parent.iterdir())


def test_without_network_the_message_says_what_to_do(source, monkeypatch) -> None:
    monkeypatch.setattr(depth, "URL", "file:///nowhere")
    with pytest.raises(OSError, match="check the network, or put the file at"):
        depth.fetch_weights()


def test_every_frame_gets_depth_and_sky() -> None:
    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.nothing = torch.nn.Parameter(torch.zeros(1))

        def forward(self, pictures):
            value = pictures.mean(1)
            return value.exp(), value.relu()

    dark = np.zeros((1080, 1920, 3), np.uint16)
    out = depth.estimate([dark, dark + 65535], Net())
    assert out["depth"].shape == out["sky"].shape == (2, 280, 504)
    assert not out["sky"][0].any() and out["sky"][1].all()
    assert depth.model_size(1080, 1920) == (280, 504)
