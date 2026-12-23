"""Three supervision sources. The teacher never supplies a depth regression target."""

import torch
from torch.nn import functional as F


class PerceptualLosses:
    def __init__(self, device: torch.device) -> None:
        import lpips
        from DISTS_pytorch import DISTS

        self.lpips = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
        self.dists = DISTS().eval().to(device)
        for module in (self.lpips, self.dists):
            for parameter in module.parameters():
                parameter.requires_grad_(False)


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask.expand_as(value).to(value)
    return (value * expanded).sum() / expanded.sum().clamp_min(1.0)


def _masked_l1(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return _masked_mean((prediction - target).abs(), mask)


def _alpha_bce(alpha: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return _masked_mean(-torch.log(alpha.clamp_min(1e-5)), mask)


def _edge_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    gray_prediction = prediction.mean(dim=1, keepdim=True)
    gray_target = target.mean(dim=1, keepdim=True)
    kernels = torch.tensor(
        [
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        ],
        device=prediction.device,
        dtype=prediction.dtype,
    )[:, None]
    pred_edges = F.conv2d(gray_prediction, kernels, padding=1)
    target_edges = F.conv2d(gray_target, kernels, padding=1)
    valid = F.avg_pool2d(mask.float(), 3, stride=1, padding=1) >= 0.999
    return _masked_mean((pred_edges - target_edges).abs(), valid)


def loss_terms(a, b, r, label, pl):
    tc, ta, sup, out = label
    t, z, alpha, mb = (r[k] for k in ("y", "zy", "ay", "mb"))
    p = torch.where(mb, t, b.rgb)
    lp = pl.lpips(p * 2 - 1, b.rgb * 2 - 1).mean()
    di = pl.dists(p, b.rgb, require_grad=True).mean()

    def logz(zz, d, m):
        return _masked_mean((zz.clamp_min(0.001).log() - d.clamp_min(0.001).log()).abs(), m)

    bce = F.binary_cross_entropy(alpha.clamp(1e-5, 1 - 1e-5), ta.clamp(0, 1), reduction="none")
    return dict(
        source_rgb=_masked_l1(r["x"], a.rgb, a.support),
        source_alpha=_alpha_bce(r["ax"], a.support),
        source_gt_depth=logz(r["zx"], a.z, r["ma"]),
        target_rgb=_masked_l1(t, b.rgb, mb),
        target_edge=_edge_l1(t, b.rgb, mb),
        lpips=lp,
        dists=di,
        target_gt_depth=logz(z, b.z, mb),
        teacher_rgb=_masked_l1(t, tc, sup),
        teacher_alpha=_masked_mean(bce, b.support),
        outfrustum_alpha=_masked_mean(bce, out),
    )
