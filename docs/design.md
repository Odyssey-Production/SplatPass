# Design

## Goal

`splatpass run <shot> <output folder>` turns any continuous shot into the passes listed in the README,
without tuning for the shot.

Fixed decisions:

- The passes come from the splats. A depth model (`depth.py`, DA3MONO-LARGE) guides their training
  where parallax cannot tell depth (`guide.py`); it does not write any pass. No other model, and
  none limited to non-commercial use.
- Feature extraction, matching, camera solve, training and motion run on the GPU. The optical flow of
  the region step runs on the CPU (OpenCV DIS).
- No client data in the repository: no footage, frame, path, or shot name. Tests make their own shots.

## Steps

Each step is one module, which may have several entry points. It reads and writes the types of
`scene.py`, not the files of another step. The motion step writes one file per frame, because a shot
does not fit in memory.

| Step | Module | In → out |
|---|---|---|
| Read | `media.py` | video or image folder → frames, size, rate |
| Features | `features.py` | frames → tracks (frame, point, pixel) |
| Camera | `solve.py` | tracks → one lens, one pose per frame, points |
| Time | `timing.py` | cameras, tracks → frames skipped and repeated, logged |
| Splats | `train.py` | frames, cameras, points → splats |
| Region | `region.py` | frames, cameras, splats → own motion and moving region per frame |
| Motion | `motion.py` | frames, cameras, splats → motion per frame and per splat |
| Settle | `settle.py` | splats, motion → moving splats put back near the still scene around them |
| Export | `export.py` | cameras, splats → EXR files and the USD camera |

`cli.py` chains them and caches each result in a work folder. The cache key covers the input and every
setting of the steps before it, so an old result is never reused by mistake.

## Outputs of the first version

Only these. Anything derived from them (fog, height, slope) is left to the compositor.

- **`WorldP`** (`X`, `Y`, `Z`) and **`Depth`** (`Z`) come from the rendered splat depth.
- **`Normal`** (`x`, `y`, `z`) is in world space, on the axes of `WorldP`, of unit length and facing
  the camera. Values go from -1 to 1 and are not remapped. It comes from the trained splats: the
  shortest axis of each, blended with the same weights as `Depth`, then normalised. Where `Opacity`
  is 0 it is 0, never NaN.
- **`Opacity`** (`A`) is the accumulated opacity of the splats, not a matte of an object.
- **`ST`** (`S`, `T`, `mask`): `WorldP` projected into the reference frame, an option that defaults to
  the middle of the shot. 0 to 1 across the picture, origin at the bottom left, pixel centres at 0.5
  pixel, as Nuke's STMap reads it. Values are not clamped: outside 0 to 1 means outside the reference
  picture. `mask` is 1 where the reference frame sees the point, 0 where it is outside, behind the
  camera or hidden: its depth along the reference camera is more than 2 % beyond the depth drawn
  there, or nothing is drawn there. In the reference frame itself, `ST` is the identity.
- **3D camera**: one animated camera in `<shot>.usda`, Z up, metersPerUnit 1, square pixels, with
  the rate of the shot and the same units as `WorldP` and `Depth`. A point of `WorldP` seen through
  it lands on its own pixel. Only the ratio of focal length to aperture counts: USD reads both in
  tenths of a unit, so a viewer shows them 100 times too long. `metersPerUnit` stays 1, or an
  importer would scale the camera away from `WorldP`.

One factor and one origin serve the whole shot: written positions are `(world - origin) * factor`,
and depths are multiplied by the factor. They come from the 1st and 99th percentiles of the world
positions, so that the scene spans about 0 to 1; values are not clamped. Both are in every EXR header
(`splatpassScale`, `splatpassOrigin`). Where a pixel is partly covered, `WorldP`, `Depth` and `Normal`
are those of the surface, not multiplied by `Opacity`; where `Opacity` is 0 they are 0.

The real scale can be given instead, by measuring: two pixels of one frame and the distance between
what they show, in metres. Pixels are counted from the bottom left corner of the picture, as Nuke and
Blender show them. The factor then turns units into metres, and the origin is the first of the two
points. A pixel outside the picture or with `Opacity` under 0.5, two pixels less than 10 px apart, and
a distance that is not above 0 are refused.

Every frame is one EXR, `<shot>.<number>.exr`, 32-bit float, losslessly compressed. The numbers are
those of the pictures of the shot when they have some, else they start at 1001; the first one can be
chosen.

Motion is an internal step, not an output: it only tells which splats to settle.

With a training that the depth model guided, only what has known scenery behind it is settled: the
rest, such as water or smoke against the sky, stays where that training put it.

The region step keeps for every frame, in the work folder, the own motion and the moving region; no
later step reads them yet. The own motion is the dense optical flow (OpenCV DIS, full size) minus the
flow that the camera gives to the depth of the splats. The region is where the median own motion of
13 frames, measured over 3 frames, is above both 0.32 px a frame at 1080p and 3 times the median of
the picture. That median serves the region only: the own motion that is kept, from one frame to the
next, is not smoothed.

## Depth guide

The relative depth of the model is fitted to the still tracks of each frame, with one scale and one
shift, steadied over the frames. One scale does not bring every part of the picture onto its tracks,
so the depth is then corrected where they disagree with it: the log of the ratio is averaged over the
tracks near a pixel in the picture and near it in depth, so that a track does not correct what is
behind an edge, and over 9 frames, fewer when the camera is fast.

The training is held to that depth with a weight per pixel. The doubt of a pixel is the track error
over the parallax the cameras have on it: the weight grows from 0.2 at a doubt of 0.01 to 1 at 0.05,
and is full where no still track is near; the weights are blurred, so a patch without
tracks that is smaller than the blur gets less than full. It is held to its slope too, the difference of the log
depth of pixels 4 and 16 apart at 1080p, which keeps the shape of small things.

The sky value of the model keeps the correction and the slope off the sky: it has no track, and no
slope to teach. The model is run, and downloaded, even when the parallax is good everywhere.

The model does not choose the lens: on a shot where the solve doubts it, angles of view of 71 to 107
degrees left the same difference between the model and the tracks, about 6 %.

## Conventions

- Camera axes: X right, Y down, Z forward. World axes: X right, Y away, Z up.
- Pixel centres are at 0.5.
- One pinhole lens for the whole shot, no distortion.
- EXR channels are named `<shot>.<Pass>.<channel>`, which Blender and Nuke read as layers.

## Behaviour to guarantee

- A camera that does not travel cannot be solved. One that turns on the spot is refused. One that
  stays in place is taken as one still pose, with a lens of 60
  degrees across unless `--fov` gives it, and the depth of the model alone. With `--no-depth-model`
  it is refused, with the measured parallax in the message.
- The range of focal lengths that explain the shot is logged, found by solving again with the lens held
  on each side. A wide range is warned about, not refused: the best lens is used.
- `Normal` is checked against the exact normal of the synthetic relief, by its median angle error.
- A shot where nothing moves has no splat to settle: motion is compared with a floor in pixels.
- `WorldP`, `Depth`, `ST` and the camera agree with each other, checked by projecting one into the other.
- Features use PopSift in its VLFeat mode. SiftGPU, and so COLMAP's GPU SIFT, is excluded by its licence.
- Untagged HD video is decoded as BT.709.
- Results are checked against a synthetic shot whose camera, positions and motion are known exactly.

## Known limits

- One shot, no cut. No lens distortion.
- The lens range does not show what the model cannot fit, such as a distorted picture.
- Up is a guess unless the camera pans; an option gives the pitch of the camera.
- The depth of moving things is that of their surroundings, not measured.
- Beside something near that hides the scene behind it, the depth of what moves comes out too near,
  by up to 20 % on a steep synthetic relief.
- With a camera that travels fast, the noise of the flow marks still ground as moving, and slow dust
  is missed. The noise follows `d`, the median shift in pixels per frame at 1080p that a 1 % error of
  depth would cause. The way to fix it is to raise the limits of `motion.py` with it: slow above
  `max(0.2, d)`, fast above `max(0.5, 2.5 d)`. No real shot has needed it so far.
- The region: when most of the picture moves, its threshold rises and moving things are missed; thin,
  slow dust is not in it; behind near things that hide and show the scene, the flow can be taken for
  motion. Where the splats cover nothing the own motion is not measured, and the frame file says so.
  Each frame keeps 5 bytes per pixel in the work folder: 2 GB for 200 frames of 1920 x 1080.
