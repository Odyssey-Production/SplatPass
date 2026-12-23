# Credits

Third-party work that SplatPass uses. Update this file in the same pull request as the dependency.

| Name | Used for | Licence |
|---|---|---|
| [gsplat](https://github.com/nerfstudio-project/gsplat) | training and drawing the splats | Apache 2.0 |
| [PopSift](https://github.com/alicevision/popsift) | SIFT features on the GPU; compiled on the user's machine, or shipped compiled in the Windows package (source: the commit pinned in `src/splatpass/popsift.py`) | MPL 2.0 |
| [uv](https://github.com/astral-sh/uv) | installing Python and the packages at the first run of the Windows package | Apache 2.0 or MIT |
| [CPython](https://www.python.org), built by [python-build-standalone](https://github.com/astral-sh/python-build-standalone) | the Python the package installs for itself | PSF License |
| [CMake](https://cmake.org) | compiling PopSift | BSD 3-Clause |
| [Ninja](https://ninja-build.org) | compiling the GPU code | Apache 2.0 |
| [GLM](https://github.com/g-truc/glm) | compiled into gsplat | Happy Bunny or MIT |
| [setuptools](https://github.com/pypa/setuptools) | gsplat compiles its kernels through it | MIT |
| [packaging](https://github.com/pypa/packaging) | used by gsplat | Apache 2.0 or BSD 2-Clause |
| [Hatchling](https://github.com/pypa/hatch) | building the SplatPass package | MIT |
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), with [DINOv2](https://github.com/facebookresearch/dinov2) | the network that estimates depth and sky; `src/splatpass/depthnet.py` is adapted from it | Apache 2.0 ([LICENSE](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/LICENSE)) |
| [DA3MONO-LARGE](https://huggingface.co/depth-anything/DA3MONO-LARGE) weights | depth and sky; downloaded at first use, not shipped | Apache 2.0 (`license: apache-2.0` on the model card, and the model table of the Depth Anything 3 README) |
| [PyTorch](https://pytorch.org) | all GPU computing | BSD 3-Clause |
| [NumPy](https://numpy.org) | arrays | BSD 3-Clause |
| [SciPy](https://scipy.org) | grouping matches into tracks | BSD 3-Clause |
| [OpenCV](https://opencv.org) | reading image sequences, resizing, the optical flow and the moving region | Apache 2.0 |
| [OpenEXR](https://openexr.com) | reading EXR pictures and writing the passes | BSD 3-Clause |
| [FFmpeg](https://ffmpeg.org) | decoding video, called as a separate program | LGPL 2.1+ or GPL 2+, by build |

## Shipped compiled

The Windows package holds gsplat and PopSift compiled (`packaging/build_prebuilt.py`). These two
files may contain parts of the NVIDIA CUDA runtime, distributed under the CUDA Toolkit EULA:
Attachment A (section 2.6) lists `cudart.dll`, `cudart_static.lib` and `cudadevrt.lib` as
distributable, under the requirements of section 1.1.2. The CUDA runtime DLL itself is not shipped:
it comes with PyTorch.

The package also ships, unchanged, an LGPL build of FFmpeg
([BtbN](https://github.com/BtbN/FFmpeg-Builds)), `uv.exe`, and `msvcp140.dll`, `vcruntime140.dll`
and `vcruntime140_1.dll` of the Microsoft Visual C++ Redistributable (Visual Studio licence terms).
Their licences and sources are in the `licences` folder of the package.

## Not allowed

- **SiftGPU**, also the GPU SIFT of COLMAP: its licence only covers educational, research and
  non-profit use.
- Any code or model weights limited to research or non-commercial use.
