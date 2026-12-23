"""Show the original schedule or run the training reference on prepared data."""

import argparse
from pathlib import Path

import yaml

from src.assets import ROOT
from src.training.schedule import lr_at, steps_per_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train.yaml")
    parser.add_argument(
        "--show-plan", action="store_true", help="No GPU, images or weights required"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume a completed epoch from the same run"
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    n = steps_per_epoch(cfg)
    if args.show_plan:
        print(f"{n} steps/epoch, {n * cfg['epochs']} steps total, {len(cfg['loss'])} losses")
        for epoch in range(1, cfg["epochs"] + 1):
            print(
                f"Epoch {epoch}: steps {(epoch - 1) * n + 1}..{epoch * n}, final LR {lr_at(cfg, epoch * n):.6g}"
            )
        return
    from src.training.loop import train

    train(cfg, args.resume)


if __name__ == "__main__":
    main()
