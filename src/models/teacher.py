"""Frozen SHARP and per-source training cache. Never imported by infer.py."""

import fcntl
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from src.datasets.hypersim import PAD, TARGET, camera, masks, rect, relative, resize
from src.training.checkpoints import atomic_torch


def _sharp_unprojected_geometry(
    gaussians: Any, source_intrinsics: torch.Tensor, image_size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    from sharp.utils.gaussians import compose_covariance_matrices

    width, height = image_size
    intrinsics_4 = torch.eye(4, dtype=torch.float32, device=source_intrinsics.device)
    intrinsics_4[:3, :3] = source_intrinsics[:3, :3].float()
    ndc = torch.tensor(
        [
            [2.0 / width, 0.0, -1.0, 0.0],
            [0.0, 2.0 / height, -1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
        device=source_intrinsics.device,
    )
    unprojection = torch.linalg.inv(ndc @ intrinsics_4)
    linear = unprojection[:3, :3]
    offset = unprojection[:3, 3]
    means = gaussians.mean_vectors[0].float() @ linear.T + offset
    covariance_ndc = compose_covariance_matrices(
        gaussians.quaternions[0].float(), gaussians.singular_values[0].float()
    )
    covariance = linear @ covariance_ndc @ linear.T
    return means.contiguous(), covariance.contiguous()


@torch.inference_mode()
def _render_sharp(
    gaussians: Any,
    source_intrinsics: torch.Tensor,
    relative_target_extrinsics: torch.Tensor,
    target_intrinsics: torch.Tensor,
    resolution: int,
    eps2d: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from gsplat import rasterization
    from sharp.utils.color_space import linearRGB2sRGB

    means, covariance = _sharp_unprojected_geometry(gaussians, source_intrinsics, (1536, 1536))
    rendered, alpha, _ = rasterization(
        means=means,
        quats=None,
        scales=None,
        covars=covariance,
        opacities=gaussians.opacities[0].float(),
        colors=gaussians.colors[0].float(),
        viewmats=relative_target_extrinsics[None].float(),
        Ks=target_intrinsics[None, :3, :3].float(),
        width=resolution,
        height=resolution,
        backgrounds=torch.zeros((1, 3), device=means.device),
        render_mode="RGB+ED",
        rasterize_mode="classic",
        packed=False,
        eps2d=eps2d,
    )
    color = rendered[..., :3].permute(0, 3, 1, 2).contiguous()
    depth = rendered[..., 3:4].permute(0, 3, 1, 2).contiguous()
    alpha = alpha.permute(0, 3, 1, 2).contiguous()
    return linearRGB2sRGB(color).clamp(0, 1), depth, alpha


class TeacherCache:
    """One frozen SHARP prediction per source. Atomically publish all its target labels."""

    def __init__(self, records, pairs, dev, weights, output, key):
        self.weights, self.records, self.pairs, self.dev = weights, records, pairs, dev
        self.path = Path(output) / "teacher" / key
        self.path.mkdir(parents=True, exist_ok=True)
        self.lockdir = self.path / "locks"
        self.lockdir.mkdir(exist_ok=True)
        self.key = key
        self.by_source = defaultdict(list)
        for i, p in enumerate(pairs):
            self.by_source[p["source"]].append(i)
        self.model = None

    def filename(self, i):
        return self.path / f"{i // 256:03}" / f"{i:05}.pt"

    def load_model(self):
        from sharp.models import PredictorParams, create_predictor

        model = create_predictor(PredictorParams())
        state = torch.load(self.weights, map_location="cpu", weights_only=True)
        for key in ("model_state", "state_dict", "model"):
            if isinstance(state.get(key), dict):
                state = state[key]
                break
        model.load_state_dict(state, strict=True)
        model.requires_grad_(False)
        self.model = model.to(self.dev).eval()

    @torch.no_grad()
    def produce(self, source, items):
        if self.model is None:
            self.load_model()
        k = camera(source.r, (1536, 1536), self.dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gs = self.model(
                resize(source.original, (1536, 1536), "bilinear", True),
                (k[0, 0] / 1536.0).reshape(1),
            )
        assert gs.mean_vectors.shape[1] == 1179648
        if source.original_mask is not None:
            keep = source.mask((768, 768)).repeat(1, 2, 1, 1)
            gs = gs._replace(opacities=gs.opacities * keep.reshape_as(gs.opacities).float())
        for i in items:
            p = self.pairs[i]
            b = self.records[p["target"]]
            color, z, alpha = _render_sharp(
                gs,
                k,
                relative(source.r, b, self.dev),
                camera(b, TARGET, self.dev, pad=PAD),
                1536,
                0.3,
            )
            color, z, alpha = rect(color), rect(z), rect(alpha)
            assert all(torch.isfinite(t).all() for t in (color, z, alpha)), p
            fr, inside = masks(source, b, z, alpha)
            # Compute both hard masks prior to alpha quantization.
            entry = dict(
                key=self.key,
                index=i,
                source=p["source"],
                target=p["target"],
                rgb=(color * 255).round().byte().contiguous().cpu(),
                alpha=alpha.half().contiguous().cpu(),
                support=(inside & (alpha >= 0.5)).contiguous().cpu(),
                outside=((~fr) & (alpha >= 0.95)).contiguous().cpu(),
            )
            path = self.filename(i)
            path.parent.mkdir(exist_ok=True)
            atomic_torch(path, entry)
            del color, z, alpha, entry

    def get(self, i, a, b):
        path = self.filename(i)
        key = self.pairs[i]["source"]
        created = 0
        if not path.exists():
            lock = self.lockdir / hashlib.sha256(key.encode()).hexdigest()
            with lock.open("a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                missing = [j for j in self.by_source[key] if not self.filename(j).exists()]
                if missing:
                    self.produce(a, missing)
                created = len(missing)
        entry = torch.load(path, weights_only=True, map_location="cpu")
        assert (entry["key"], entry["index"], entry["source"], entry["target"]) == (
            self.key,
            i,
            key,
            b.r["sample_id"],
        )
        c, t, u, v = (entry[k].to(self.dev) for k in ("rgb", "alpha", "support", "outside"))
        return (c.float() / 255.0, t.float(), u & b.support, v & b.support), created
