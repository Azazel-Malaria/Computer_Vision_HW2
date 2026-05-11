from __future__ import annotations

import argparse

from _bootstrap import add_src_to_path

add_src_to_path()

from aerial_mot.data import prepare_visdrone


def parse_args():
    parser = argparse.ArgumentParser(description="Download and convert VisDrone2019-DET to YOLO format.")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--include-test-dev", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    yaml_path = prepare_visdrone(
        data_root=args.data_root,
        auto_download=not args.no_download,
        force_prepare=args.force,
        include_test_dev=args.include_test_dev,
    )
    print(f"Dataset yaml: {yaml_path}")


if __name__ == "__main__":
    main()
