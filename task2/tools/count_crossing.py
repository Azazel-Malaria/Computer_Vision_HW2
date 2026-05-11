from __future__ import annotations

import argparse

from _bootstrap import add_src_to_path

add_src_to_path()

from aerial_mot.counting import count_crossing


def parse_args():
    parser = argparse.ArgumentParser(description="Run tracking and count objects crossing a virtual line.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", default="outputs/counting/counted.mp4")
    parser.add_argument("--save-csv", default="outputs/counting/crossings.csv")
    parser.add_argument(
        "--line",
        type=float,
        nargs=4,
        default=None,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Virtual line. Default: vertical middle line of the video.",
    )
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
    line = tuple(args.line) if args.line is not None else None
    count_crossing(
        weights=args.weights,
        video=args.video,
        output_video=args.output,
        save_csv=args.save_csv,
        line=line,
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
