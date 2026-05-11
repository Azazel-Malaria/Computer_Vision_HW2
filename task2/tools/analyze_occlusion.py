from __future__ import annotations

import argparse

from _bootstrap import add_src_to_path

add_src_to_path()

from aerial_mot.occlusion import analyze_occlusion


def parse_args():
    parser = argparse.ArgumentParser(description="Select 3-4 dense/occluded frames and generate ID-switch analysis.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--tracks", required=True)
    parser.add_argument("--output-dir", default="outputs/occlusion")
    parser.add_argument("--num-frames", type=int, default=4, choices=[3, 4])
    return parser.parse_args()


def main():
    args = parse_args()
    analyze_occlusion(args.video, args.tracks, args.output_dir, args.num_frames)


if __name__ == "__main__":
    main()
