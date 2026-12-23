"""CPU preview for classmates without CUDA. Never used by the training/evaluation renderer.

Project each Gaussian's covariance using the local pinhole Jacobian. Bin the
ellipses in depth order, then apply front-to-back transmittance per pixel.
This bounded-footprint preview is not bit equivalent to gsplat.
"""

import numpy as np
import torch
import torch.nn.functional as F


def colors(g, view):
    """Real degree-2 spherical harmonics evaluated in the world view direction."""
    camera = -view[:3, :3].T @ view[:3, 3]
    x, y, z = F.normalize(g.means[0] - camera, dim=-1).unbind(-1)
    c = 0.4886025119
    sh = torch.stack(
        [
            x.new_full(x.shape, 0.2820947918),
            -c * y,
            c * z,
            -c * x,
            1.09254843 * x * y,
            -1.09254843 * y * z,
            0.315391565 * (2 * z * z - x * x - y * y),
            -1.09254843 * x * z,
            0.546274215 * (x * x - y * y),
        ],
        dim=1,
    )
    return ((g.harmonics[0] * sh[:, None]).sum(-1) + 0.5).clamp_min(0)


def project(g, view, k):
    rotation = view[:3, :3]
    x, y, z = (g.means[0] @ rotation.T + view[:3, 3]).unbind(-1)
    inv = z.clamp_min(1.0e-2).reciprocal()
    fx, fy = k[0, 0], k[1, 1]
    mu = torch.stack((fx * x * inv + k[0, 2] - 0.5, fy * y * inv + k[1, 2] - 0.5), dim=-1)
    w, i, j, qz = F.normalize(g.rotations[0], dim=-1).unbind(-1)
    basis = torch.stack(
        [
            1 - 2 * (j * j + qz * qz),
            2 * (i * j - w * qz),
            2 * (i * qz + w * j),
            2 * (i * j + w * qz),
            1 - 2 * (i * i + qz * qz),
            2 * (j * qz - w * i),
            2 * (i * qz - w * j),
            2 * (j * qz + w * i),
            1 - 2 * (i * i + j * j),
        ],
        dim=-1,
    ).view(-1, 3, 3)
    jac = torch.zeros((len(z), 2, 3))
    jac[:, 0, 0] = fx * inv
    jac[:, 1, 1] = fy * inv
    jac[:, 0, 2] = -fx * x * inv.square()
    jac[:, 1, 2] = -fy * y * inv.square()
    a = (jac @ rotation @ basis) * g.scales[0, :, None, :]
    cov = a @ a.transpose(1, 2) + torch.eye(2) * 0.3
    return mu, z, cov


def composite(pixels, ids, alpha, values, acc, trans):
    if not len(pixels):
        return
    # ids already follow depth order. Stable sort preserves it inside each ray.
    order = np.argsort(pixels, kind="stable")
    pix = pixels[order]
    op = alpha[order]
    starts = np.r_[0, 1 + np.flatnonzero(pix[1:] != pix[:-1])]
    dest = pix[starts]
    ends = np.r_[starts[1:], len(pix)]
    prefix = np.r_[0.0, np.log1p(-op).cumsum(dtype=np.float64)]
    through = np.exp(prefix[:-1] - np.repeat(prefix[starts], ends - starts))
    weights = op * through
    summed = np.add.reduceat(values[ids[order]] * weights[:, None], starts, axis=0)
    acc[dest] += trans[dest, None] * summed
    trans[dest] *= np.exp(prefix[ends] - prefix[starts])


@torch.no_grad()
def preview(g, view, k, size):
    width, height = size
    mu, z, cov = project(g, view, k)
    opacity = g.opacities[0].flatten()
    radius = (3 * cov.diagonal(dim1=1, dim2=2).sqrt()).ceil().clamp(1, 32)
    valid = (
        (z > 0.01)
        & (opacity >= 1 / 255)
        & (mu + radius >= 0).all(-1)
        & (mu - radius < mu.new_tensor(size)).all(-1)
    )
    order = torch.where(valid)[0]
    order = order[z[order].argsort(stable=True)]
    values = torch.cat((colors(g, view), z[:, None]), dim=1)[order].numpy()
    pos = mu[order].numpy()
    rad = radius[order].numpy().astype(np.int32)
    op = opacity[order].numpy()
    cov = cov[order].numpy()
    acc = np.zeros((height * width, 4), dtype=np.float64)
    trans = np.ones(height * width, dtype=np.float64)
    lo = np.maximum(0, np.floor(pos).astype(np.int32) - rad)
    hi = np.minimum(size, np.ceil(pos).astype(np.int32) + rad + 1)
    dims = hi - lo
    area = dims.prod(axis=1)
    ends = np.cumsum(area)
    start = 0
    while start < len(area):
        stop = int(np.searchsorted(ends, ends[start] + 400_000, side="right"))
        count = area[start:stop]
        ids = np.repeat(np.arange(start, stop), count)
        offset = np.arange(len(ids)) - np.repeat(count.cumsum() - count, count)
        col = lo[ids, 0] + offset % dims[ids, 0]
        row = lo[ids, 1] + offset // dims[ids, 0]
        dx, dy = col - pos[ids, 0], row - pos[ids, 1]
        xx, yy, xy = cov[ids, 0, 0], cov[ids, 1, 1], cov[ids, 0, 1]
        power = (yy * dx * dx - 2 * xy * dx * dy + xx * dy * dy) / (xx * yy - xy * xy).clip(
            1.0e-9
        )
        alpha = np.minimum(0.999, op[ids] * np.exp(-0.5 * power))
        keep = alpha >= 1 / 255
        composite((row * width + col)[keep], ids[keep], alpha[keep], values, acc, trans)
        start = stop
    alpha = 1 - trans
    acc[:, 3] /= alpha.clip(1.0e-10)
    out = torch.from_numpy(acc.astype(np.float32)).view(1, height, width, 4).permute(0, 3, 1, 2)
    return (
        out[:, :3].clamp(0, 1),
        out[:, 3:],
        torch.from_numpy(alpha.astype(np.float32)).view(1, 1, height, width),
    )
