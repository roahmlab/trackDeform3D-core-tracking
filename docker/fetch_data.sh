#!/usr/bin/env bash
# Download the four sample chunks of TrackDeform3D (about 9.9 GB) from the
# authors' public Google Drive folder (README section 1.3).
# Usage: docker/fetch_data.sh <input_data directory> [dlo|bdlo|fabric|cloth]
# Resumable: finished files are skipped, partial files are continued.
set -euo pipefail
dest="${1:?usage: fetch_data.sh <input_data directory> [object]}"
only="${2:-}"
# columns: bytes, Drive file id, path below input_data/
while read -r size id path; do
  if [ -n "$only" ] && [ "${path%%/*}" != "$only" ]; then continue; fi
  out="$dest/$path"
  mkdir -p "$(dirname "$out")"
  for _ in 1 2 3 4 5; do
    have=$(stat -c %s "$out" 2>/dev/null || echo 0)
    [ "$have" = "$size" ] && break
    curl -fsSL -C - -m 2400 -o "$out" \
      "https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t" || sleep 5
  done
  have=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$have" != "$size" ]; then echo "[fetch] FAILED $path ($have of $size bytes)"; exit 1; fi
  echo "[fetch] ok $path"
done <<'LIST'
2220 1fhI83V8MQRRIxBfuAlgkPxrtJUGrf2fl bdlo/calibration/transform_ee_cam_world.npz
1453007 1IlglBg-S9-1A-7pOyJCcdgIDy5CmqpQ2 bdlo/chunk_7/masks/masks.npz
183116 1jQlp898k-cnd-thWuBngxg8UP19o6ftv bdlo/chunk_7/left_arm_poses.npz
2797056582 1sckQXlavTFO2fX5UVR9s-xG0YNp_kn_D bdlo/chunk_7/rgbd.npz
183116 1jwZkh9pL1sdZ8giyMaVQnzZp5D6cYovO bdlo/chunk_7/right_arm_poses.npz
2220 19L01vEyZPPSXHZm-BFJKelinn-SxfbEm cloth/calibration/transform_ee_cam_world.npz
594408 13uxvJPOcIPfeW2MYkA28VaGqmIeDozyC cloth/chunk_0/fg_masks/masks.npz
92516 1QsP0rSt-TeFrA_80ZpRvr17ERoL8Xgkr cloth/chunk_0/left_arm_poses.npz
1414656506 1WPheOMkbTxSYonAFaNDlp5fHAWqcKVXI cloth/chunk_0/rgbd.npz
92516 13W0nT2R7i6YV-PMMLUTKiBdreIHq3GsQ cloth/chunk_0/right_arm_poses.npz
2220 1IyfgxnNhgfY7YZQUMvzCIgwY3evCI5Jm dlo/calibration/transform_ee_cam_world.npz
1055272 1QVHWsDikDeMugyHkbaycNNRJz4jXo8Jf dlo/chunk_1/masks/masks.npz
182814 1xwr85pdULM94HsGcQgGJgx1T9hk1rvo8 dlo/chunk_1/left_arm_poses.npz
2792448582 1gdWm-FnKSw_lggF8ToVR2F-bH3OZPvlT dlo/chunk_1/rgbd.npz
182814 1cw8bY6NyPyY0RX_4jGvhWsb8doEKanxz dlo/chunk_1/right_arm_poses.npz
2220 14n6SeJwECBTC2oCFfvhfeGlccX5BoJ1m fabric/calibration/transform_ee_cam_world.npz
1968129 1FNfYs1VIM9WYHGmeRd-oHQBvQJHRFdOj fabric/chunk_14/fg_mask.npz
192176 1mPAmzarlrFoodWEdOfFBNabUUbqBvMMR fabric/chunk_14/left_arm_poses.npz
2935296582 1iyNJm0YNoEZ9Nfoz12LDDaMU92Fmou25 fabric/chunk_14/rgbd.npz
192176 11hbXrSzRsuNnvRA0HQMtNByah8JtQuBm fabric/chunk_14/right_arm_poses.npz
LIST
