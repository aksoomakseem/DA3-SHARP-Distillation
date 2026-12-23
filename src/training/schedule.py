"""One warmup and cosine in epochs 1–3, then a constant rate in epochs 4–9."""

import math
import random


def steps_per_epoch(cfg):
    n = cfg["training_pairs"]
    world = cfg["world_size"]
    if world < 1 or n < 1 or n % world:
        raise ValueError("training_pairs must be a positive multiple of world_size")
    if not 0 < cfg["warmup_steps"] < cfg["cosine_epochs"] * (n // world):
        raise ValueError("Invalid warmup length")
    return n // world


def lr_at(cfg, step):
    end = steps_per_epoch(cfg) * cfg["cosine_epochs"]
    warm = cfg["warmup_steps"]
    if step < 1:
        raise ValueError("Steps are 1-based")
    if step <= warm:
        return cfg["peak_lr"] * step / warm
    if step >= end:
        return cfg["min_lr"]
    phase = (step - warm) / (end - warm)
    return cfg["min_lr"] + 0.5 * (cfg["peak_lr"] - cfg["min_lr"]) * (
        1 + math.cos(math.pi * phase)
    )


def order(cfg, epoch, rank):
    indices = list(range(cfg["training_pairs"]))
    random.Random(cfg["seed"] + epoch - 1).shuffle(indices)
    return indices[rank :: cfg["world_size"]]
