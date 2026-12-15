import argparse
from dataclasses import fields
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from diffusionpack.drifting.config import DriftingConfig
from diffusionpack.drifting.runner import run_drifting


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a pixel-space Drifting Model.")
    parser.add_argument("--action", choices=("all", "pretrain", "train", "inference", "fid", "check"),
                        default="all")
    for field in fields(DriftingConfig):
        name = "--" + field.name.replace("_", "-")
        if field.type is bool:
            parser.add_argument(name, action=argparse.BooleanOptionalAction, default=None)
        elif field.type is tuple:
            parser.add_argument(name, nargs="+", type=int if field.name == "mae_layers" else float)
        else:
            parser.add_argument(name, type=field.type)
    args = vars(parser.parse_args())
    action = args.pop("action")
    options = {key: value for key, value in args.items() if value is not None}
    if options.get("dataset") in ("imagenette", "folder"):
        options.setdefault("resolution", 64)
        options.setdefault("output", "runs/drifting_imagenette64_v2")
        options.setdefault("mae_output", "runs/drifting_imagenette64_mae_v2")
    resolution = options.get("resolution", 32)
    options.setdefault("patch_size", max(1, resolution // 16))
    options.setdefault("mae_input_patch_size", max(1, resolution // 32))
    for name in ("mae_layers", "temperatures"):
        if name in options:
            options[name] = tuple(options[name])
    config = DriftingConfig(**options)
    if action == "fid" and "data_root" not in options:
        config.data_root = ""
    root = Path(__file__).resolve().parents[2]
    for name in ("data_root", "output", "mae_output", "checkpoint", "fid_reference_dir"):
        value = getattr(config, name)
        if value:
            setattr(config, name, str(root / Path(value).expanduser()))
    return run_drifting(config, action)


if __name__ == "__main__":
    main()
