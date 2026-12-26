"""Independent metrics for TrackDeform3D, computed from the saved arrays only.

Nothing is imported from the repository. Sections:
  runs     metrics of the tracker output against the input depth and mask
  shipped  clips of datasets/ that show the same recording (found from the
           gripper trajectories in the inputs) against the tracker output
  dataset  edge error of all shipped clips against datasets/README.md
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

CHUNKS = {
    "dlo": ("chunk_1", "masks/masks.npz", "masks", None),
    "bdlo": ("chunk_7", "masks/masks.npz", "masks", 600),
    "fabric": ("chunk_14", "fg_mask.npz", "fg_mask", 10000),
    "cloth": ("chunk_0", "fg_masks/masks.npz", "masks", 10000),
}
# datasets/README.md, section 3: edge % median, mean; section 2: clips, frames
README = {
    "rope": (1.43, 1.43, 227, 33872), "wire": (1.75, 1.84, 142, 21107),
    "branched_rope": (2.17, 2.19, 189, 28350),
    "branched_wire": (2.45, 2.44, 108, 14291),
    "fabric": (2.81, 2.80, 156, 23400), "t-shirt": (2.29, 2.31, 208, 31200),
}
README_POS_CD = {
    "rope": (0.73, 0.73, 2.67, 2.71), "wire": (1.52, 1.53, 3.57, 3.64),
    "branched_rope": (3.19, 3.18, 3.14, 3.16),
    "branched_wire": (5.65, 5.68, 4.26, 4.33),
    "fabric": (6.46, 6.64, 7.06, 7.18), "t-shirt": (4.23, 4.24, 5.30, 5.45),
}


def load_clip(path):
    data = np.load(path)
    key = "edge_connection" if "edge_connection" in data.files else "edge_connections"
    return data["full"], data[key], data["reference_lengths"]


def edge_errors(xyz, edges, ref):
    """Per-frame mean % error and RMSE (mm); edges with NaN nodes are left out."""
    length = np.linalg.norm(xyz[:, edges[:, 0]] - xyz[:, edges[:, 1]], axis=2)
    err = np.abs(length - ref)
    return np.nanmean(err / ref, axis=1) * 100, np.sqrt(np.nanmean(err ** 2, axis=1))


def summary_values(path):
    """Start frame, edge %, position RMSE and Chamfer distance of a summary.txt."""
    text = Path(path).read_text(encoding="utf-8")
    start = int(re.search(r"frames (\d+)-", text).group(1))
    rows = re.findall(r"^Full\s*\|\s*([\d.]+)", text, flags=re.M)
    return start, float(rows[0]), float(rows[1]), float(rows[2])


def gripper_paths(inputs, obj):
    """Both gripper positions in the camera frame (mm), as the drivers see them."""
    chunk, _, _, last = CHUNKS[obj]
    calib = np.load(inputs / obj / "calibration" / "transform_ee_cam_world.npz")
    paths = []
    for side in ("left", "right"):
        poses = np.load(inputs / obj / chunk / f"{side}_arm_poses.npz")
        pos = np.array([poses[f"arr_{i}"][:3] for i in range(len(poses.files))])
        tf = calib[f"T_{side}_base2cam"]
        pos = (pos @ tf[:3, :3].T + tf[:3, 3]) * 1000
        paths.append(pos[-last:] if last else pos)
    return paths


def eval_runs(inputs, outputs):
    result = {}
    for obj, (chunk, mask_file, mask_key, last) in CHUNKS.items():
        clips = sorted((outputs / obj / chunk).glob("clip_*"))
        if not clips:
            print(f"{obj}: no output")
            continue
        depth = np.load(inputs / obj / chunk / "rgbd.npz")["depth"]
        mask = np.load(inputs / obj / chunk / mask_file)[mask_key]
        if last:
            depth, mask = depth[-last:], mask[-last:]
        k = np.load(inputs / obj / "calibration" / "transform_ee_cam_world.npz")["K"]
        pooled = {"pct": [], "abs": [], "near": []}
        for clip in clips:
            xyz, edges, ref = load_clip(clip / "3d_keypoints.npz")
            start = summary_values(clip / "summary.txt")[0]
            live = np.isfinite(xyz).all(axis=2)
            nodes = live.any(axis=0)
            good = live[:, nodes].all(axis=1)
            pct, rmse = edge_errors(xyz[good], edges, ref)
            near = []
            for t in np.flatnonzero(good):
                d = depth[start + t].astype(float)
                v, u = np.nonzero((mask[start + t] > 0) & (d > 0) & (d < 2000))
                z = d[v, u]
                cloud = np.stack([(u - k[0, 2]) * z / k[0, 0],
                                  (v - k[1, 2]) * z / k[1, 1], z], axis=1)
                near.append(cKDTree(cloud).query(xyz[t][nodes])[0].mean()
                            if len(cloud) else np.nan)
            pooled["pct"].extend(pct[1:])
            pooled["abs"].extend(rmse[1:])
            pooled["near"].extend(near[1:])
            print(f"{obj:7s} {clip.name:8s} frames {len(xyz):4d}  tracked {good.sum():4d}"
                  f"  nodes {nodes.sum():3d}  edge {pct[1:].mean():6.2f} %"
                  f"  Abs {rmse[1:].mean():6.2f} mm  kp->cloud {np.nanmean(near[1:]):6.2f} mm"
                  f"  | repo summary edge/pos/CD {summary_values(clip / 'summary.txt')[1:]}")
            result.setdefault(obj, []).append(
                [clip.name, len(xyz), int(good.sum()), float(pct[1:].mean())])
        rmse, near = np.array(pooled["abs"]), np.array(pooled["near"])
        row = {"edge_pct": float(np.mean(pooled["pct"])), "abs_mm": float(rmse.mean()),
               "abs_under_5mm": float((rmse < 5).mean() * 100),
               "kp_cloud_mm": float(np.nanmean(near))}
        result[obj + "_all"] = row
        print(f"{obj:7s} ALL      " + "  ".join(f"{a}={b:.2f}" for a, b in row.items()))
    return result


def find_matches(shipped, grip, limit=50.0, slack=10):
    """Shipped clips with two nodes along the gripper paths: (clip, start, offsets).

    The end nodes sit a few cm from the gripper point, hence the limit in mm.
    The best start frame must agree with the one in the shipped summary.txt.
    """
    n = len(grip[0])
    found, closest = [], (np.inf, None)
    for path in sorted(shipped.glob("**/clip_*/3d_keypoints.npz")):
        xyz = load_clip(path)[0]
        xyz = xyz[:, np.isfinite(xyz).all(axis=(0, 2))]
        t = len(xyz)
        if t < 100 or t > n:
            continue
        pick = np.linspace(0, t - 1, 12).astype(int)
        starts = np.arange(n - t + 1)
        worst = np.zeros(len(starts))
        for g in grip:
            target = g[starts[:, None] + pick]
            dist = np.linalg.norm(xyz[None, pick] - target[:, :, None], axis=3).mean(axis=1)
            worst = np.maximum(worst, dist.min(axis=1))
        s = int(worst.argmin())
        full = [np.linalg.norm(xyz - g[s:s + t, None], axis=2).mean(axis=0).min() for g in grip]
        if max(full) < closest[0]:
            closest = (max(full), path)
        start = summary_values(path.parent / "summary.txt")[0]
        if max(full) < limit and abs(s - start) <= slack:
            found.append((path, start, [float(x) for x in full]))
    return found, closest


def eval_shipped(inputs, outputs, datasets):
    result = {}
    for obj, (chunk, _, _, _) in CHUNKS.items():
        found, closest = find_matches(datasets, gripper_paths(inputs, obj))
        print(f"{obj}: {len(found)} shipped clips on the same gripper paths; "
              f"closest {closest[0]:.1f} mm {closest[1].parent.relative_to(datasets)}")
        own = []
        for clip in (outputs / obj / chunk).glob("clip_*"):
            own.append((summary_values(clip / "summary.txt")[0], clip))
        for path, start, off in found:
            ref_xyz, edges, ref_len = load_clip(path)
            name = str(path.parent.relative_to(datasets))
            s_vals = summary_values(path.parent / "summary.txt")
            print(f"  {name}: start frame {start}, gripper offsets "
                  f"{off[0]:.1f}/{off[1]:.1f} mm, summary {s_vals}")
            for own_start, clip in own:
                if own_start != start:
                    continue
                xyz, o_edges, o_len = load_clip(clip / "3d_keypoints.npz")
                t = min(len(xyz), len(ref_xyz))
                a, b = xyz[:t], ref_xyz[:t]
                a = a[:, np.isfinite(a).any(axis=(0, 2))]
                b = b[:, np.isfinite(b).any(axis=(0, 2))]
                if a.shape[1] != b.shape[1]:
                    print(f"    vs {clip.name}: {a.shape[1]} and {b.shape[1]} nodes, not comparable")
                    continue
                cost = np.nanmean(np.linalg.norm(a[:, :, None] - b[:, None], axis=3), axis=0)
                rows, cols = linear_sum_assignment(cost)
                dist = np.linalg.norm(a[:, rows] - b[:, cols], axis=2)
                o_vals = summary_values(clip / "summary.txt")
                pct_o = edge_errors(xyz, o_edges, o_len)[0][1:].mean()
                pct_s = edge_errors(ref_xyz, edges, ref_len)[0][1:].mean()
                same = float(np.mean(cols == rows))
                print(f"    vs {clip.name}: keypoint distance median {np.nanmedian(dist):.2f}"
                      f"  mean {np.nanmean(dist):.2f}  p95 {np.nanpercentile(dist, 95):.2f} mm"
                      f"  (same node index {same:.0%}); edge % {pct_o:.2f} vs {pct_s:.2f};"
                      f"  pos {o_vals[2]} vs {s_vals[2]};  CD {o_vals[3]} vs {s_vals[3]}")
                result.setdefault(obj, []).append(
                    [name, clip.name, float(np.nanmedian(dist)), float(pct_o), float(pct_s),
                     o_vals[2], s_vals[2], o_vals[3], s_vals[3]])
    return result


def check(text, good):
    print(f"[criterion] {'PASS' if good else 'FAIL'}  {text}")
    return bool(good)


def check_shipped(rows):
    """Limits set before the first comparison; they do not decide the RESULT line."""
    for obj, clips in rows.items():
        dist = max(c[2] for c in clips)
        edge = max(abs(c[3] - c[4]) for c in clips)
        pos = max(abs(c[5] - c[6]) / c[6] for c in clips) * 100
        chamfer = max(abs(c[7] - c[8]) / c[8] for c in clips) * 100
        print(f"{obj}: worst of {len(clips)} clips against the shipped ones")
        check(f"median keypoint distance {dist:.1f} mm <= 10", dist <= 10)
        check(f"edge error differs by {edge:.2f} points <= 0.5", edge <= 0.5)
        check(f"position RMSE differs by {pos:.0f} % <= 25", pos <= 25)
        check(f"Chamfer distance differs by {chamfer:.0f} % <= 25", chamfer <= 25)


def check_runs(runs):
    good = True
    for obj in CHUNKS:
        if obj not in runs:
            good = check(f"{obj}: has output", False)
            continue
        share = min((c[2] / c[1] for c in runs[obj] if c[1] >= 30), default=0)
        row = runs[obj + "_all"]
        good &= check(f"{obj}: frames tracked, worst clip {share:.1%} >= 99 %", share >= 0.99)
        good &= check(f"{obj}: edge error {row['edge_pct']:.2f} % < 5", row["edge_pct"] < 5)
        good &= check(f"{obj}: keypoint to cloud {row['kp_cloud_mm']:.2f} mm < 10",
                      row["kp_cloud_mm"] < 10)
    return good


def fenced(values):
    q1, q3 = np.percentile(values, [25, 75])
    return values[values <= q3 + 1.5 * (q3 - q1)]


def eval_dataset(datasets):
    ok = True
    for obj, (med, mean, n_clips, n_frames) in README.items():
        pct, frames, table, worst = [], 0, [], 0.0
        for path in sorted((datasets / obj).glob("**/clip_*/3d_keypoints.npz")):
            xyz, edges, ref = load_clip(path)
            frames += len(xyz)
            pct.append(edge_errors(xyz, edges, ref)[0][1:].mean())
            table.append(summary_values(path.parent / "summary.txt")[1:])
            worst = max(worst, abs(pct[-1] - table[-1][0]))
        table = np.array(table)
        good = (abs(np.median(pct) - med) <= 0.02 and abs(np.mean(pct) - mean) <= 0.02
                and len(pct) == n_clips and frames == n_frames)
        ok &= bool(good)
        pos, cd = fenced(table[:, 1]), fenced(table[:, 2])
        print(f"{obj:14s} clips {len(pct)} frames {frames}  edge % med/mean "
              f"{np.median(pct):.2f}/{np.mean(pct):.2f} (README {med}/{mean})"
              f"  largest gap to a summary.txt {worst:.2f}  {'ok' if good else 'DIFFERENT'}")
        print(f"{'':14s} from summary.txt: pos {np.median(pos):.2f}/{pos.mean():.2f}"
              f"  CD {np.median(cd):.2f}/{cd.mean():.2f}  (README {README_POS_CD[obj]})")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("input_data"))
    parser.add_argument("--outputs", type=Path, default=Path("output"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--sections", nargs="+", default=["runs"],
                        choices=["runs", "shipped", "dataset"])
    args = parser.parse_args()
    result = {}
    if "runs" in args.sections:
        print("== tracker output against depth and mask")
        result["runs"] = eval_runs(args.inputs, args.outputs)
    if "shipped" in args.sections:
        print("== tracker output against the shipped clips of the same recording")
        result["shipped"] = eval_shipped(args.inputs, args.outputs, args.datasets)
        check_shipped(result["shipped"])
    if "dataset" in args.sections:
        print("== shipped clips against datasets/README.md (authors' outputs only)")
        result["dataset_ok"] = eval_dataset(args.datasets)
    (args.outputs / "metrics.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    if "runs" in result:
        good = check_runs(result["runs"])
        print("[demo] RESULT: " + ("PASS" if good else "FAIL"))
        raise SystemExit(0 if good else 1)


if __name__ == "__main__":
    main()
