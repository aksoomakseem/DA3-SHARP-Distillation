"""Render RGB, expected camera depth and accumulated opacity."""

import torch


def render(g, view, k, size):
    if view.device.type == "cpu":
        from .cpu import preview

        return preview(g, view, k, size)
    from gsplat import rasterization

    sh = g.harmonics[0].permute(0, 2, 1).float().contiguous()
    if sh.shape[1] != 9:
        raise ValueError("Expected degree 2 spherical harmonics")
    values, alpha, _ = rasterization(
        means=g.means[0].float(),
        quats=g.rotations[0].float(),
        scales=g.scales[0].float(),
        opacities=g.opacities[0].float(),
        colors=sh,
        viewmats=view[None].float(),
        Ks=k[None].float(),
        width=size[0],
        height=size[1],
        backgrounds=torch.zeros((1, 3), device=view.device),
        render_mode="RGB+ED",
        rasterize_mode="classic",
        packed=False,
        eps2d=0.3,
        sh_degree=2,
    )
    rgb = values[..., :3].permute(0, 3, 1, 2).contiguous().clamp(0, 1)
    z = values[..., 3:4].permute(0, 3, 1, 2).contiguous()
    return rgb, z, alpha.permute(0, 3, 1, 2).contiguous()


def novel_view(scene, relative_w2c, k, size):
    gaussians, source_pose, scale = scene
    pose = relative_w2c.clone()
    pose[:3, 3] /= scale
    rgb, z, alpha = render(gaussians, pose @ source_pose, k, size)
    return rgb, z * scale, alpha
