# SplatPass

Turn one continuous video shot into 32-bit compositing passes with Gaussian splats.

> **Status: in development.** Nothing is usable yet. The design is in [docs/design.md](docs/design.md).

**Input:** one shot. The camera is unknown, but it must travel: a camera that only turns shows no depth.

**Output:** one multilayer 32-bit EXR per frame, seen from the camera of the shot.

| Pass | Content |
|---|---|
| `Combined` | the source, linear |
| `WorldPosition` | X right, Y away, Z up; the scene spans about 0 to 1 |
| `Depth` | distance along the camera axis |
| `Motion` | what moves in this frame once the camera is removed, in pixels per frame |
| `SplatMotion` | motion added up over the shot |
| `SplatMotionMax` | motion of the busiest 3 seconds |

There is no depth model and no segmentation model: everything comes from splats trained on the shot.
Scale and axes are relative, not metres.

## Requirements

- NVIDIA GPU
- [uv](https://docs.astral.sh/uv/), FFmpeg
- CUDA toolkit 12.x and a C++ compiler (MSVC on Windows), to build the GPU kernels at first use

## Contributing

The code format, the checks and the way pull requests are reviewed and merged are in
[CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

[Apache 2.0](LICENSE). Third-party work is listed in [CREDITS.md](CREDITS.md).
