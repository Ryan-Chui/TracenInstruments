"""Decode a folder of captured pattern frames into a point cloud.

Works on frames saved by `facesim.generate --save-images` AND on frames from
the real rig, as long as they were captured in PatternSet order
(white, black, gray00, gray00_inv, ..., [phase0..]) and named so that
sorting them gives that order (e.g. 00_white.png, 01_black.png, ...).

    python examples/decode_frames.py data/synth/frames/id_00000_scan_000 data/synth/rig.json -o scan.ply

To capture on the real rig: show each image from PatternSet.projector_images()
full-screen on the DLP projector, grab one camera frame per pattern (fixed
exposure!), undistort them with your camera calibration, save in order.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from facesim.patterns import PatternSet  # noqa: E402
from facesim.pointcloud import to_viewer_frame, write_ply  # noqa: E402
from facesim.rig import Rig  # noqa: E402
from facesim.scanner import triangulate_columns  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("rig")
    ap.add_argument("-o", "--out", default="decoded.ply")
    ap.add_argument("--phase-steps", type=int, default=0)
    ap.add_argument("--phase-period", type=int, default=16)
    args = ap.parse_args()

    rig = Rig.from_json(args.rig)
    ps = PatternSet(*rig.proj_size, phase_steps=args.phase_steps, phase_period=args.phase_period)
    files = sorted(Path(args.frames).glob("*.png"))
    if len(files) != len(ps.names):
        sys.exit(f"expected {len(ps.names)} frames ({ps.names[0]}..{ps.names[-1]}), found {len(files)}")
    frames = [np.array(Image.open(f).convert("L")) for f in files]

    column, valid, contrast = ps.decode(frames)
    pts, uv, _ = triangulate_columns(rig, column, valid)
    keep = (pts[:, 2] > 0.1) & (pts[:, 2] < 3.0)
    pts, uv = pts[keep], uv[keep]
    gray = contrast[uv[:, 1], uv[:, 0]]
    # .ply is for looking at: turn it so viewers show the face head-on (y up, face toward you)
    write_ply(args.out, to_viewer_frame(pts), np.clip(gray, 0, 255).astype(np.uint8),
              comment="viewer frame: x right, y up, z toward viewer (camera frame turned 180 deg about x)")
    print(f"{valid.sum()} pixels decoded -> {len(pts)} points -> {args.out}")


if __name__ == "__main__":
    main()
