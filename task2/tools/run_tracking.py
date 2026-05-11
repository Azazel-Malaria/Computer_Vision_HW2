from __future__ import annotations

import argparse

from _bootstrap import add_src_to_path

add_src_to_path()

from aerial_mot.tracking import run_tracking


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLOv8 video tracking and save stable Tracking IDs.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", default="outputs/tracks/tracked.mp4")
    parser.add_argument("--save-csv", default="outputs/tracks/tracks.csv")
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--wandb-project", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    run_tracking(
        weights=args.weights,
        video=args.video,
        output_video=args.output,
        save_csv=args.save_csv,
        tracker=args.tracker,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        max_det=args.max_det,
        wandb_project=args.wandb_project,
    )


if __name__ == "__main__":
    main()
