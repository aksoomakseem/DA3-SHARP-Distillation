"""Pixel-center cameras with no center cropping. Source pixel (0,0) has center (.5,.5)."""

import json
from pathlib import Path

import torch


def dimensions(original, long_edge=1176, out_edge=1536):
    w, h = original
    if max(w, h) > 4 * min(w, h):
        raise ValueError("Please supply a picture with aspect ratio between 1:4 and 4:1")
    if long_edge < 224 or long_edge % 14 or out_edge < 64 or out_edge % 2:
        raise ValueError(
            "Choose a multiple of 14 >= 224 for --long-edge, and an even --render-size >= 64"
        )

    def scale(edge, multiple):
        return tuple(multiple * round(edge * i / max(w, h) / multiple) for i in (w, h))

    return scale(long_edge, 14), scale(out_edge, 2)


def resize_k(k, original, dest):
    result = k.clone()
    result[0] *= dest[0] / original[0]
    result[1] *= dest[1] / original[1]
    return result


def cameras(original, device, config=None, shift=None):
    """Read pixel-space K and a 4x4 world-to-camera transform in meters."""
    w, h = original
    f = max(w, h)
    values = json.loads(Path(config).read_text(encoding="utf-8")) if config else {}
    if not isinstance(values, dict) or set(values) - {"K", "target_K", "relative_w2c"}:
        raise ValueError("Expected K, optional target_K and relative_w2c")

    def mat(val, n):
        m = torch.tensor(val, device=device, dtype=torch.float32)
        if m.shape != (n, n) or not torch.isfinite(m).all():
            raise ValueError(f"Expected a finite {n}x{n} matrix")
        return m

    source = mat(values.get("K", [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), 3)
    target = mat(values["target_K"], 3) if "target_K" in values else source.clone()
    for k in (source, target):
        if (
            k[0, 0] <= 0
            or k[1, 1] <= 0
            or not torch.allclose(k[2], k.new_tensor([0, 0, 1]))
            or k[0, 1] != 0
            or k[1, 0] != 0
        ):
            raise ValueError("Use a rectified pinhole camera with positive focal lengths")
    pose = torch.eye(4, device=device)
    if "relative_w2c" in values:
        if shift is not None:
            raise ValueError("Use --shift-x or relative_w2c, not both")
        pose = mat(values["relative_w2c"], 4)
        rot = pose[:3, :3]
        if (
            not torch.allclose(pose[3], pose.new_tensor([0, 0, 0, 1]))
            or not torch.allclose(rot.T @ rot, torch.eye(3, device=device), atol=1e-4)
            or torch.det(rot) <= 0
        ):
            raise ValueError("Expected a rigid transform from source to target")
    else:
        pose[0, 3] = -(0.05 if shift is None else shift)
        if not torch.isfinite(pose).all():
            raise ValueError("Nonfinite camera motion")
    return source, target, pose
