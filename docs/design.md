# Design

## Goal

`splatpass run <shot> <output folder>` turns any continuous shot into the passes listed in the README,
without tuning for the shot.

Fixed decisions:

- Splats only: no depth model, no segmentation model.
- Feature extraction, matching, camera solve, training and motion run on the GPU.
- No client data in the repository: no footage, frame, path, or shot name. Tests make their own shots.

## Steps

Each step is one module with one public entry point. It reads and writes the types of `scene.py`, not
the files of another step.

| Step | Module | In → out |
|---|---|---|
| Read | `media.py` | video or image folder → frames, size, rate |
| Features | `features.py` | frames → tracks (frame, point, pixel) |
| Camera | `solve.py` | tracks → one lens, one pose per frame, points |
| Splats | `train.py` | frames, cameras, points → splats |
| Motion | `motion.py` | frames, cameras, splats → motion per frame and per splat |
| Settle | `settle.py` | splats, motion → moving splats put back near the still scene around them |
| Export | `export.py` | everything → EXR files and `world.json` |

`cli.py` chains them and caches each result in a work folder. The cache key covers the input and every
setting of the steps before it, so an old result is never reused by mistake.

## Conventions

- Camera axes: X right, Y down, Z forward. World axes: X right, Y away, Z up.
- Pixel centres are at 0.5.
- One pinhole lens for the whole shot, no distortion.
- EXR channels are named `<shot>.<Pass>.<channel>`, which Blender and Nuke read as layers.

## Behaviour to guarantee

- A camera that does not travel is refused, with the measured parallax in the message.
- A shot where nothing moves gives motion near 0: values are divided by the larger of a high
  percentile and a floor in pixels.
- Features use PopSift in its VLFeat mode. SiftGPU, and so COLMAP's GPU SIFT, is excluded by its licence.
- Untagged HD video is decoded as BT.709.
- Results are checked against a synthetic shot whose camera, positions and motion are known exactly.

## Known limits

- One shot, no cut. No lens distortion. No log or HDR decoding.
- Up is a guess unless the camera pans; an option gives the pitch of the camera.
- The depth of moving things is that of their surroundings, not measured.
