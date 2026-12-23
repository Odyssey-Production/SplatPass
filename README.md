<p align="center"><img src="docs/images/logo.svg" width="110" alt="SplatPass logo"></p>

# SplatPass

Turn one continuous video shot into 32-bit compositing passes with Gaussian splats.

<p align="center"><a href="docs/images/passes.webp"><img src="docs/images/passes.webp" width="100%" alt="One shot and its passes, side by side: source, WorldP, Depth, Normal, ST, Opacity and motion"></a></p>

An AI-generated shot and its passes. `Depth` is shown with near in white. Motion is what the tool found moving: an internal step, not an output. Click the picture to see it larger.

> **Status: in development.** The command line works from a clone of the repository, on Windows with
> an NVIDIA card. There is no ready-made package yet. The design is in [docs/design.md](docs/design.md).

**Input:** one shot. The camera is unknown. Where it travels, the shot itself shows the depth; where it
stays in place, the depth comes from a depth model alone. A camera that only turns is refused.

**Output:** one multilayer 32-bit EXR per frame, seen from the camera of the shot, and the camera itself.

| Output | Content |
|---|---|
| `WorldP` | world position: X right, Y away, Z up; the scene spans about 0 to 1 |
| `Depth` | distance along the camera axis, in the same units |
| `Normal` | world direction the surface faces, in the same axes, -1 to 1 |
| `ST` | where the same point is in a chosen reference frame, to stick a paint or a patch on the shot |
| `Opacity` | opacity of the splats: how much of the pixel the scene covers |
| 3D camera | the solved camera, animated, in a USD file, in the axes and units of `WorldP` |

The passes come from splats trained on the shot. Where the camera moves too little for them to tell
depth, and for the sky, a depth model (DA3MONO-LARGE, Apache 2.0, 1.3 GB, downloaded at first use)
guides them. `--no-depth-model` turns it off.
Scale and axes are relative; a distance measured in one frame gives them in metres (`--measure`).

## Requirements

- NVIDIA GPU
- [uv](https://docs.astral.sh/uv/), FFmpeg, Git
- CUDA toolkit 12.x and a C++ compiler, to build the GPU kernels at first use: the Visual Studio Build
  Tools on Windows, GCC on Linux. `nvcc` must be on the path, or `CUDA_PATH` set

A `prebuilt` folder made by `packaging/build_prebuilt.py` spares the compiler, Git and the CUDA
toolkit. It is built for the seven CUDA architectures of PyTorch; only sm_86 has been run.

The first run downloads [PopSift](https://github.com/alicevision/popsift) and compiles it, once, at a
pinned commit. The result is kept in the cache folder of the user, or in `SPLATPASS_CACHE` if it is set.

## Use

```shell
uv run splatpass run <shot> <output folder>
```

`uv run splatpass check` names everything the machine misses.

`<shot>` is a video or a folder of pictures (PNG, JPEG, TIFF or EXR). `uv run splatpass run --help` lists the options. Each
step keeps its result in `<output folder>/work`, so that a run that stopped goes on from there.

EXR pictures are taken as linear light: they get the sRGB curve, with the same exposure for every
frame, and values over 1 are clipped. No gamut is converted: ACEScg and other colour spaces are
taken as they are.
In a file with several layers, the colours are taken from the unnamed one, else from the only one
named `rgba`, `beauty`, `combined` or `composite`; `--layer NAME` chooses another.

## Contributing

The code format, the checks and the way pull requests are reviewed and merged are in
[CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

[Apache 2.0](LICENSE). Third-party work is listed in [CREDITS.md](CREDITS.md).
