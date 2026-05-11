from __future__ import annotations

import argparse

from _bootstrap import add_src_to_path

add_src_to_path()

from aerial_mot.training import train_detector


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 detector on VisDrone2019-DET with wandb logging.")
    parser.add_argument("--config", default="configs/default.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    train_detector(args.config)


if __name__ == "__main__":
    main()
