"""Run D using the dataset/model settings already edited in run_prediction.py.

Examples: python run_prediction_d.py check
          python run_prediction_d.py train
          python run_prediction_d.py inference --weights model
          python run_prediction_d.py inference --weights ema
"""
import argparse
from pathlib import Path

import torch

import run_prediction as base
from diffusionpack.prediction_config import PredictionInferenceConfig, PredictionTrainConfig


def main():
    parser = argparse.ArgumentParser(description="D: v-parameterized prediction with ordinary epsilon MSE")
    parser.add_argument("mode", choices=("check", "train", "inference"))
    parser.add_argument("--output", default="runs/prediction_d")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--weights", choices=("model", "ema"), default="model")
    parser.add_argument("--seed", type=int, default=123, help="inference noise seed; training keeps the existing seed")
    args = parser.parse_args()
    output = Path(args.output)
    train_options = dict(vars(base.train_config), output_parameterization="v",
                         output=str(output), resume=str(output / "latest.pt") if args.resume else None)
    config = PredictionTrainConfig(**train_options)
    if args.mode == "check":
        return base.check_prediction(config, base.valid_csv, base.valid_targets,
                                     base.test_csv, base.test_targets,
                                     batch_size=base.check_batch_size, check_all=base.check_all)
    if args.mode == "train":
        return base.train_prediction(config)
    infer_options = dict(vars(base.inference_config), checkpoint=str(output / "latest.pt"),
                         output=str(output / ("forecasts_" + args.weights)), weights=args.weights,
                         sampler="ddim", sampling_steps=40, eta=0.0)
    torch.manual_seed(args.seed)
    return base.infer_prediction(PredictionInferenceConfig(**infer_options))


if __name__ == "__main__":
    main()
