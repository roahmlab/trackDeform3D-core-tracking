---
venue: IROS
year: 2026
repo: roahmlab__trackDeform3D-core-tracking
url: https://github.com/roahmlab/trackDeform3D-core-tracking
commit: d8cff60
paper: "TrackDeform3D: Markerless and Autonomous 3D Keypoint Tracking and Dataset Collection for Deformable Objects"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (fetch_data.sh, run_demo.sh, evaluate.py, check_shipped.py, requirements.lock)
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: downloaded (four sample chunks, 9.9 GB, authors' Google Drive); authors' results of 1030 clips bundled
demo: "the four trackers of run_all.sh on the sample recordings, then metrics from the saved keypoints with a separate script"
run_command: "docker build -t osrr/roahmlab__trackdeform3d-core-tracking:demo . && docker/fetch_data.sh $PWD/input_data && mkdir -p output && docker run --rm --init --user $(id -u):$(id -g) -v $PWD/input_data:/app/input_data:ro -v $PWD/datasets:/app/datasets:ro -v $PWD/output:/app/output osrr/roahmlab__trackdeform3d-core-tracking:demo"
result: partial
result_detail: "run_all.sh settings: 4 of 4 trackers finish, all frames tracked, edge error 1.6-2.2 %; but the shipped keypoints of the same recordings are not reproduced within the thresholds (median distance DLO 6-12 mm, BDLO 3-6 mm, fabric 12-20 mm at the best time lag), and with 5 s clips one of two T-shirt clips fails at initialization"
fixes: "Dockerfile and pinned versions added; script for the sample data; no change to the authors' code"
image_size: 1.2 GB
build_minutes: 3
work_minutes: 95
date: "2026-12-26"
---

## Summary
The four trackers run unchanged on CPU, and with the settings of `run_all.sh` they track the DLO, branched DLO, fabric and T-shirt samples well. The result is `partial` because our keypoints and metrics do not agree with the authors' shipped results for the same recordings within the thresholds set beforehand, and because the T-shirt fails in one clip when the clip length is 5 s.

## Repository
Four driver scripts with shared initialization, tracking and metric code. `datasets/` holds the authors' results for 1030 clips; the inputs are public for one recording per object only. The hand-held application needs HaMeR and the MANO model (account and licence) and was left out. The paper's baselines and ablations were not run.

## Steps
1. Criterion written before the first run. It has three levels: trackers finish with sane metrics (own runs); own runs against the shipped clips; shipped clips against `datasets/README.md` (authors' outputs only, a consistency check).
2. `requirements.txt` has no versions; those resolved on 2026-12-26 for Python 3.11 are in `docker/requirements.lock`. The first image had an empty lock (pip hit a time limit on a slow network) and was rebuilt.
3. Run A: the commands of `run_all.sh` (10 s clips). Run B: the same with `--clip_seconds 5`, the clip length of `datasets/`.
4. Which shipped clips show the sample recordings is not documented. They were searched with the gripper paths in the inputs. **The criterion was amended here:** the first rule (nodes within 10 mm of the gripper point) found nothing, because the end nodes sit 2-5 cm away from it. The new rule (50 mm, same start frame, same node count) was written after runs A and B but before any comparison of keypoints. It gives four clips each: `wire/4sec/chunk_1`, `branched_rope/2sec/chunk_7`, `fabric/cloth_no_occlusion_front_3sec/chunk_14`; none for the T-shirt.
5. Extra check after the comparison: the shipped DLO and BDLO keypoints lie 1.2-2.1 mm from the sample's point cloud at time lag 0 and further away at any other lag tested, so they come from the same frames. The fabric clips fit best 5 frames later (2.6-3.7 mm).

## Result
**Own runs, run A** (metrics from `docker/evaluate.py`; Abs. = edge length RMSE):

| object | frames tracked | edge error | Abs. | Abs. < 5 mm | keypoint to cloud |
|---|---|---|---|---|---|
| DLO | 606/606 | 2.20 % | 1.52 mm | 100 % | 1.90 mm |
| BDLO | 600/600 | 1.56 % | 0.99 mm | 100 % | 0.84 mm |
| fabric | 600/600 | 2.21 % | 2.74 mm | 100 % | 1.04 mm |
| T-shirt | 300/300 | 2.20 % | 1.89 mm | 100 % | 0.50 mm |

For orientation only, Table I of the paper gives Abs. 3.19 mm (rope), 3.83 mm (branched rope) and 2.99 mm (fabric), over many recordings; one recording per object cannot confirm it.

**Run B (5 s clips):** DLO, BDLO and fabric stay fine (2.50, 1.60, 2.10 % edge error). T-shirt clip 0 is fine (2.22 %), but clip 1 starts from a wrong mesh (`C1 is not second in order!`, 27 live nodes instead of 57) and has 19.7 % edge error (Abs. 50 mm). A repeat gave identical numbers. With 10 s clips the same frames are tracked well, because no new initialization happens there.

**Own runs (B) against the authors' shipped clips**, range over four clips, ours / shipped:

| object | median keypoint distance | edge error (%) | position RMSE (mm) | Chamfer (mm) |
|---|---|---|---|---|
| DLO | 5.6-12.0 mm | 1.74-4.18 / 1.38-1.90 | 2.6-6.1 / 0.8-1.5 | 4.6-7.9 / 2.9-4.3 |
| BDLO | 2.6-5.5 mm | 1.55-1.63 / 2.02-2.68 | 1.9-3.0 / 3.2-4.7 | 3.3-3.4 / 3.1-3.9 |
| fabric | 18.6-34.1 mm (11.7-20.4 at a lag of 5 frames) | 1.57-2.53 / 2.87-3.24 | 4.4-5.1 / 6.8-8.1 | 6.9-8.7 / 6.4-9.3 |

Thresholds: 10 mm, 0.5 points, 25 %. No object meets all of them. The BDLO passes on distance and Chamfer. Our values are worse than the shipped ones for the DLO and better in edge error and position RMSE for BDLO and fabric. Runs A and B agree exactly on their common first 150 frames, so chance does not explain the differences. The section "Why the shipped clips differ" has the later analysis.

**Shipped clips against `datasets/README.md`** (authors' outputs only): clip and frame counts agree for all six objects, and edge error for five of them within 0.01 points. For `branched_wire` the files give 2.38 / 2.41 % (median / mean), the README says 2.45 / 2.44 %. The files agree with their own `summary.txt`. The README row belongs to the 112 clips listed in `datasets/branched_wire/good_clips.txt`: this list gives exactly 2.45 / 2.44 %, 5.65 / 5.68 mm and 4.26 / 4.33 mm. Four of the clips (`4sec/chunk_4/clip_3` and `4sec/chunk_14/clip_1` to `clip_3`) are not in the repository.

## Why the shipped clips differ
Tests made after the comparison, on the 150-frame clips of the three recordings. They do not change the result or the criteria.

1. **Same images.** With `docker/check_shipped.py`, shipped keypoints were compared with the pixels of the sample's depth images. In the branched rope clips, the two branch nodes have the same depth value as in our output in 144 to 150 of 150 frames.
2. **Lens distortion.** For the same depth value, x and y differ by an amount that grows with the distance from the image centre. A lens model with five coefficients, fitted on 1382 pairs of the branched rope, leaves 0.002 pixels (median). The coefficients (k1 0.11614, k2 -0.18613, p1 0.00005, p2 -0.00032, k3 0.23147) are ours; they are not published. The wire clips, not used in the fit, follow the same model. The released code has no distortion.
3. **Start frame.** The fabric clips fit the depth pixels without distortion, and only when they start 5 frames after the start of the sample recording.

| share of keypoints on a depth pixel | without distortion | with distortion | grasped nodes |
|---|---|---|---|
| wire (DLO), start +0 | 0.0 % | 10.7 % | 0.0 % |
| branched rope, start +0 | 3.8 % | 22.1 % | 0.0 % |
| fabric, start +0 | 0.2 % | 0.0 % | 0.0 % |
| fabric, start +5 | 10.0 % | 0.1 % | 0.0 % |

4. **Grasped ends.** In the raw shipped arrays the grasped nodes are never on a depth pixel after the first frame, and their mean acceleration is 1.2 (wire), 0.5 (branched rope) and 0.3 mm/frame² (fabric), against 11 to 12 in our output. The other nodes are alike (3.5 to 4.8 against 3.3 to 4.7). They follow the gripper poses best with a delay of about 7 frames, but the remaining distance is 3 to 20 mm, so we could not say how they were computed.
5. **Combined test.** The tracker was run with the distortion, and with the first frame, the reference lengths and the grasped ends of the shipped clips. Branched rope: median distance 0.01 to 0.03 mm (95th percentile 8 to 11 mm, next to the grasped ends). Wire: 1.8 to 4.3 mm; the reason for the rest was not found. The distortion alone changes little (branched rope 1.9 to 6.2 mm, wire 5.3 to 11.9 mm). The fabric with the start at +5 has 11.3 to 21.2 mm.
6. **Code history.** The first public version (d543dc5) gives identical keypoints to d8cff60 for wire and branched rope, in all four clips. With its unused CPD step the distances stay between 2.6 and 13.2 mm.
7. **Smoothing.** The smoothed wire clips have `sigma` 1.0, all other objects 3.0 (the default).

**T-shirt, frame 150.** `_order_corners_along_contour` takes the rightmost corner as C1 to choose the walking direction. In frame 0 this is a corner of the hem, in frame 150 the grasped corner of the right sleeve, so the walk goes the other way and the counts `1,1,5,3,5,1,1,7` do not fit. The order `7,1,1,5,3,5,1,1` gives 57 nodes in frame 150, but the tracking then has 31 % edge error. With the direction chosen by the closer first corner, both 5 s clips are tracked with 57 nodes: 2.22 % and 2.23 % edge error. This was tested in a copy, only on this recording, and is not in the image.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/roahmlab__trackDeform3D-core-tracking.git
cd roahmlab__trackDeform3D-core-tracking
docker build -t osrr/roahmlab__trackdeform3d-core-tracking:demo .
docker/fetch_data.sh "$PWD/input_data"      # 9.9 GB
mkdir -p output
docker run --rm --init --user "$(id -u):$(id -g)" -v "$PWD/input_data:/app/input_data:ro" \
  -v "$PWD/datasets:/app/datasets:ro" -v "$PWD/output:/app/output" \
  osrr/roahmlab__trackdeform3d-core-tracking:demo
```
It prints each criterion and ends with `[demo] RESULT: PASS`. That line covers the trackers' own metrics, not the comparison with the shipped clips. Add `-e CLIP_SECONDS=5` (and another output folder) for run B with that comparison; it ends with FAIL because of the T-shirt. The limits of the comparison with the shipped clips are printed there too. For the test of the depth pixels, append `python docker/check_shipped.py` to the first command.

## Limitations / notes
- One public recording per object, so the paper's tables cannot be reproduced.
- Position RMSE and Chamfer distance of the shipped clips can only be averaged from `summary.txt` (they agree with the README except for `branched_wire`): the reference clouds are not shipped. Our "keypoint to cloud" uses the whole masked depth cloud and is not the repository's metric.
- Run times with 2 CPU cores on a shared machine, load about 3, whole script for each recording: 52 s, 100 s, 481 s, 406 s. Not comparable with the README's table.

## Test of this branch
On a second computer (Linux, 2 CPU cores and 24 GB for the container, no GPU used), from a fresh clone of the branch, with the data downloaded again:
- 10 s clips: `PASS`; all values of the table of run A are the same as on the first computer. Trackers 32, 63, 256 and 208 s.
- 5 s clips: `FAIL`, as before, only because of the T-shirt (edge error of both clips together 10.95 %, limit 5 %); the values of run B and of the comparison with the shipped clips are the same.
- `docker/check_shipped.py`: the table above.
- Compared with the tested files of the first computer, `evaluate.py` now prints each criterion (same limits) and `check_shipped.py` is new.

## Reviewer note (2026-12-26)
Edge errors of runs A and B and of the shipped `branched_wire` and `rope` clips were recomputed with separate code; same values within 0.02 points.
