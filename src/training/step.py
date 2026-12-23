"""One head prediction, two differentiable renderings, and validation metrics."""

import math

import torch
from torch.nn import functional as F

from src.datasets.hypersim import PAD, SOURCE, TARGET, camera, masks, rect, relative
from src.losses.objective import _masked_l1, _masked_mean, loss_terms
from src.models.da3 import encode
from src.rendering.gaussians import novel_view, render


def student(api, a, b):
    scene = encode(api, a.rgb, a.K, a.support)
    g, es, scale = scene
    x, zx, ax = render(g, es, a.K, SOURCE)
    y, zy, ay = novel_view(
        scene, relative(a.r, b.r, a.dev), camera(b.r, TARGET, a.dev, pad=PAD), (1536, 1536)
    )
    valid = (b.z > 0.001) & b.support
    _, inside = masks(a, b.r, b.z, valid.float())
    return dict(
        x=x,
        zx=zx * scale,
        ax=ax,
        y=rect(y),
        zy=rect(zy),
        ay=rect(ay),
        ma=a.support & (a.z > 0.001),
        mb=valid & inside,
    )


def update(api, a, b, label, perceptual, optimizer, weights, parameters):
    optimizer.zero_grad(set_to_none=True)
    output = student(api, a, b)
    terms = loss_terms(a, b, output, label, perceptual)
    if terms.keys() != weights.keys():
        raise ValueError("Check the 11 supervised terms in the recipe")
    total = sum(terms[name] * weight for name, weight in weights.items())
    if not torch.isfinite(total):
        raise RuntimeError("Non-finite objective")
    total.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return total.detach()


def _ssim_map(
    prediction: torch.Tensor, target: torch.Tensor, window_size: int = 11
) -> torch.Tensor:
    padding = window_size // 2
    kwargs = {"kernel_size": window_size, "padding": padding, "count_include_pad": False}
    mu_x = F.avg_pool2d(prediction, **kwargs)
    mu_y = F.avg_pool2d(target, **kwargs)
    sigma_x = F.avg_pool2d(prediction.square(), **kwargs) - mu_x.square()
    sigma_y = F.avg_pool2d(target.square(), **kwargs) - mu_y.square()
    sigma_xy = F.avg_pool2d(prediction * target, **kwargs) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    return (numerator / denominator.clamp_min(1e-8)).clamp(0.0, 1.0)


@torch.no_grad()
def diagnostics(a, b, r):
    gt = b.z
    ma, mb = r["ma"], r["mb"]

    def absrel(z, q, mask):
        return _masked_mean((z - q).abs() / q.clamp_min(0.001), mask)

    def hole(alpha, m):
        return _masked_mean((alpha < 0.5).float(), m)

    return dict(
        src_absrel=absrel(r["zx"], a.z, ma),
        tgt_absrel=absrel(r["zy"], gt, mb),
        target_support=mb.float().mean(),
        source_hole=hole(r["ax"], ma),
        target_hole=hole(r["ay"], mb),
        alpha_mean=_masked_mean(r["ay"], mb),
        target_gt_valid=_masked_mean((r["zy"] > 0.001).float(), mb),
    )


@torch.no_grad()
def evaluate_pair(api, pl, a, b):
    r = student(api, a, b)
    t = torch.where(b.support, r["y"], b.rgb)
    # The legacy SSIM map uses 11x11 mean pooling with stride 11, including edge windows.
    ssim_support = (
        F.avg_pool2d(b.support.float(), 11, stride=11, padding=5, count_include_pad=False)
        >= 0.999
    )
    scores = diagnostics(a, b, r)
    scores.update(
        target_mae=_masked_l1(t, b.rgb, b.support),
        target_mae_frustum=_masked_l1(t, b.rgb, r["mb"]),
        source_mae=_masked_l1(r["x"], a.rgb, a.support),
        psnr=-10 * torch.log10(_masked_mean((t - b.rgb).square(), b.support).clamp_min(1e-12)),
        ssim=_masked_mean(_ssim_map(t, b.rgb), ssim_support),
        lpips=pl.lpips(t * 2 - 1, b.rgb * 2 - 1).mean(),
        dists=pl.dists(t, b.rgb, require_grad=False).mean(),
        source_rmse=_masked_mean((r["zx"] - a.z).square(), r["ma"]).sqrt(),
        target_rmse=_masked_mean((r["zy"] - b.z).square(), r["mb"]).sqrt(),
    )
    for name, q, z, m in [("src", a.z, r["zx"], r["ma"]), ("tgt", b.z, r["zy"], r["mb"])]:
        scores[name + "_delta1"] = _masked_mean(
            (torch.maximum(q / z.clamp_min(0.001), z / q.clamp_min(0.001)) < 1.25).float(), m
        )
    vals = torch.stack(list(scores.values())).cpu().tolist()
    if not all(math.isfinite(x) for x in vals):
        raise ValueError("nonfinite validation metric")
    return dict(zip(scores, vals))
