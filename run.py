"""Unified CLI entry point for the cup segmentation & measurement pipeline.

Examples
--------
    python run.py calibrate
    python run.py preprocess
    python run.py train
    python run.py eval --split test
    python run.py infer --image path/to/img.jpg
    python run.py measure --image path/to/img.jpg
    python run.py validate
    python run.py docs
    python run.py all                     # calibrate -> preprocess -> train -> eval -> docs
"""
from __future__ import annotations

import argparse
import logging
import os

from utils.config import load_config
from utils.logging_utils import get_logger
from utils.seed import set_seed


def _setup(cfg):
    set_seed(int(cfg.seed))
    os.makedirs(cfg.paths.output_dir, exist_ok=True)
    return get_logger("cupseg", log_file=os.path.join(cfg.paths.output_dir, "run.log"))


def cmd_calibrate(cfg, args, log):
    from calibration.calibrate import CameraCalibrator

    if not cfg.calibration.enabled:
        log.warning("Calibration disabled in config; nothing to do.")
        return
    calib = CameraCalibrator(cfg.paths.calib_dir)
    board = cfg.calibration.board_inner_corners
    calib.calibrate_camera(
        cfg.calibration.images_glob,
        board_inner_corners=board if board else None,
        square_size_mm=float(cfg.calibration.square_size_mm),
    )


def cmd_preprocess(cfg, args, log):
    from calibration.calibrate import CameraCalibrator
    from dataset.coco_parser import CocoSegmentationParser
    from preprocessing.cache import PreprocessCache

    calib = CameraCalibrator(cfg.paths.calib_dir)
    if cfg.calibration.enabled:
        calib.load()
    size = int(cfg.preprocessing.image_size)
    split_dirs = {"train": cfg.paths.train_dir, "valid": cfg.paths.valid_dir, "test": cfg.paths.test_dir}
    for split, sub in split_dirs.items():
        parser = CocoSegmentationParser(
            os.path.join(cfg.paths.project_root, sub), cfg.paths.ann_name,
            cfg.data.foreground_category_id,
        )
        cache = PreprocessCache(cfg.paths.cache_dir, split, size)
        cache.build(parser, calibrator=calib,
                    undistort=cfg.preprocessing.undistort_before_cache,
                    alpha=cfg.calibration.undistort_alpha)


def cmd_train(cfg, args, log):
    from training.train import run_training

    run_training(cfg)


def cmd_eval(cfg, args, log):
    from evaluation.evaluate import evaluate_split

    for split in (args.split or ["valid", "test"]):
        evaluate_split(cfg, split)


def cmd_infer(cfg, args, log):
    import cv2

    from inference.predict import SegmentationPredictor

    predictor = SegmentationPredictor(cfg)
    out_dir = cfg.paths.predictions_dir
    os.makedirs(out_dir, exist_ok=True)
    for image_path in _iter_images(args.image):
        res = predictor.predict(image_path)
        stem = os.path.splitext(res.file_name)[0]
        cv2.imwrite(os.path.join(out_dir, f"{stem}_overlay.png"), res.overlay)
        cv2.imwrite(os.path.join(out_dir, f"{stem}_mask.png"), (res.mask * 255))
        log.info("Inference %s | confidence=%.3f", res.file_name, res.confidence)


def cmd_measure(cfg, args, log):
    from measurement.measure import MeasurementPipeline

    pipeline = MeasurementPipeline(cfg)
    for image_path in _iter_images(args.image):
        record = pipeline.measure(image_path, save=True)
        log.info("Measured %s -> %s", record["file_name"], record["measurement"])


def cmd_validate(cfg, args, log):
    from measurement.validate import validate_measurements

    validate_measurements(cfg)


def cmd_docs(cfg, args, log):
    from utils.reports import generate_all_reports

    generate_all_reports(cfg)


def cmd_all(cfg, args, log):
    cmd_calibrate(cfg, args, log)
    cmd_preprocess(cfg, args, log)
    cmd_train(cfg, args, log)
    args.split = ["valid", "test"]
    cmd_eval(cfg, args, log)
    cmd_docs(cfg, args, log)


def _iter_images(path: str):
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if os.path.splitext(name)[1].lower() in (".jpg", ".jpeg", ".png"):
                yield os.path.join(path, name)
    else:
        yield path


_COMMANDS = {
    "calibrate": cmd_calibrate, "preprocess": cmd_preprocess, "train": cmd_train,
    "eval": cmd_eval, "infer": cmd_infer, "measure": cmd_measure,
    "validate": cmd_validate, "docs": cmd_docs, "all": cmd_all,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Cup segmentation & measurement pipeline")
    parser.add_argument("command", choices=list(_COMMANDS.keys()))
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--image", help="image file or folder (infer/measure)")
    parser.add_argument("--split", nargs="*", help="splits to evaluate (eval)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    log = _setup(cfg)
    if args.command in ("infer", "measure") and not args.image:
        parser.error(f"--image is required for '{args.command}'")
    _COMMANDS[args.command](cfg, args, log)


if __name__ == "__main__":
    main()
