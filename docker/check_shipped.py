"""Which depth pixels do the shipped keypoints of the sample recordings come from?

A keypoint that the tracker takes from the depth image projects to a whole pixel
and has the depth value of that pixel. This script counts such keypoints in the
raw arrays of datasets/, for two camera models (without and with lens distortion)
and two start frames.

The distortion coefficients are not published. We fitted them on the branched
rope: 1382 pairs of keypoints with the same depth value in our output and in the
shipped clips (median residual 0.002 pixels). The wire clips are an independent test.

Usage: python docker/check_shipped.py [--inputs input_data] [--datasets datasets]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

FITTED = np.array([0.11614, -0.18613, 5e-5, -3.2e-4, 0.23147])  # k1 k2 p1 p2 k3
CLIPS = {  # sample recording, shipped clips, frames kept by the driver, grasped nodes
    "dlo": ("chunk_1", "wire/4sec/chunk_1/clip_{}", None, (0, 14)),
    "bdlo": ("chunk_7", "branched_rope/2sec/chunk_7/clip_{}", 600, (2, 3)),
    "fabric": ("chunk_14", "fabric/cloth_no_occlusion_front_3sec/chunk_14/clip_0{}",
               None, (0, 5)),
}


def exact_nodes(xyz, depth, k, dist, first):
    """True where a keypoint is the back-projection of a pixel of the depth image."""
    uv = cv2.projectPoints(xyz.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k, dist)[0]
    uv = uv.reshape(len(xyz), -1, 2)
    pixel = uv.round().astype(int)
    whole = (np.abs(uv - pixel).max(axis=2) < 0.03) & (np.abs(xyz[..., 2] % 1 - 0.5) > 0.499)
    height, width = depth.shape[1:]
    for t in range(len(xyz)):
        if first + t >= len(depth):
            whole[t] = False
            continue
        row = pixel[t, :, 1].clip(0, height - 1)
        col = pixel[t, :, 0].clip(0, width - 1)
        whole[t] &= depth[first + t][row, col] == xyz[t, :, 2].round()
    return whole


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, default=Path("input_data"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    print("share of keypoints that are exact depth pixels, four shipped clips together")
    for obj, (chunk, pattern, last, grasped) in CLIPS.items():
        depth = np.load(args.inputs / obj / chunk / "rgbd.npz")["depth"]
        if last:
            depth = depth[-last:]
        k = np.load(args.inputs / obj / "calibration" / "transform_ee_cam_world.npz")["K"]
        for model, dist in (("no distortion", np.zeros(5)), ("distortion", FITTED)):
            for shift in (0, 5):
                flags = []
                for clip in range(4):
                    path = args.datasets / pattern.format(clip) / "3d_keypoints.npz"
                    xyz = np.load(path)["full"]
                    flags.append(exact_nodes(xyz, depth, k, dist, 150 * clip + shift)[1:])
                flags = np.concatenate(flags)
                other = np.setdiff1d(np.arange(flags.shape[1]), grasped)
                print(f"{obj:7s} {model:14s} start +{shift} frames: "
                      f"all other nodes {flags[:, other].mean():6.1%}   "
                      f"grasped nodes {flags[:, list(grasped)].mean():6.1%}")


if __name__ == "__main__":
    main()
