"""Rectified, full-view RGB-D inputs and masks shared by training and validation."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

SOURCE = (1176, 882)
TARGET = (1536, 1152)
PAD = 192


def load_data(root):
    """The data owner supplies an indexed RGB-D split. No data is bundled."""
    root = Path(root)
    rows = json.loads((root / "paired_manifest.json").read_text(encoding="utf8"))["records"]
    records = {}
    for row in rows:
        if row.get("split") not in ("train", "validation"):
            continue
        r = dict(row)
        for key in ("rgb_path", "depth_path", "valid_mask_path", "image_mask_path"):
            if r.get(key):
                path = Path(r[key])
                if path.is_absolute() or ".." in path.parts or "\\" in r[key]:
                    raise ValueError(
                        "Frame paths must be portable, relative to the dataset directory"
                    )
                r[key] = root / path
        r.setdefault("image_mask_path", None)
        if r["sample_id"] in records:
            raise ValueError("Repeated frame id")
        if r["rgb_wh"] != [1024, 768] or r["K"][0][1] != 0:
            raise ValueError("Expected rectified full-frame 1024x768")
        records[r["sample_id"]] = r
    splits = []
    for split in ("train", "validation"):
        with (root / f"pairs_{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
            pairs = list(csv.DictReader(stream))
        if not pairs:
            raise ValueError("Empty " + split + " split")
        for p in pairs:
            for key in ("source", "target"):
                rec = records[p[key]]
                if rec["scene_id"] != p["scene"] or rec["split"] != split:
                    raise ValueError("Cross-scene or cross-split pair")
        splits.append(pairs)
    tr, val = splits
    if {p["scene"] for p in tr} & {p["scene"] for p in val}:
        raise ValueError("Overlapping train and validation scenes")
    return records, tr, val


def view_frustum_mask(
    depth_target: torch.Tensor,
    alpha_target: torch.Tensor,
    target_w2c_from_source: torch.Tensor,
    target_intrinsics: torch.Tensor,
    source_intrinsics: torch.Tensor,
) -> torch.Tensor:
    """Return target pixels whose rendered 3D points reproject into the source."""
    if depth_target.ndim != 4 or depth_target.shape[:2] != (1, 1):
        raise ValueError(f"Expected depth [1,1,H,W], got {tuple(depth_target.shape)}")
    _, _, height, width = depth_target.shape
    device = depth_target.device
    dtype = depth_target.dtype
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=0).reshape(3, -1)
    target_k = target_intrinsics[:3, :3].to(device=device, dtype=dtype)
    source_k = source_intrinsics[:3, :3].to(device=device, dtype=dtype)
    depth = depth_target[0, 0].reshape(-1)
    points_target = (torch.linalg.inv(target_k) @ pixels) * depth[None]
    source_from_target = torch.linalg.inv(target_w2c_from_source.to(device=device, dtype=dtype))
    points_source = source_from_target[:3, :3] @ points_target + source_from_target[:3, 3:4]
    projected = source_k @ points_source
    source_z = points_source[2]
    u = projected[0] / source_z.clamp_min(1e-6)
    v = projected[1] / source_z.clamp_min(1e-6)
    valid = (
        torch.isfinite(depth)
        & (depth > 1e-4)
        & torch.isfinite(source_z)
        & (source_z > 1e-4)
        & torch.isfinite(u)
        & torch.isfinite(v)
        & (u >= 0.0)
        & (u <= width - 1.0)
        & (v >= 0.0)
        & (v <= height - 1.0)
        & (alpha_target[0, 0].reshape(-1) > 1e-4)
    )
    return valid.reshape(1, 1, height, width)


def rect(t):
    assert t.shape[-2:] == (1536, 1536)
    return t[..., PAD : PAD + 1152, :]


def camera(r, wh, dev, *, pad=0, integer=False):
    w, h = wh
    K = np.array(r["K"], dtype=np.float64)
    assert K[0, 1] == 0 and r["rgb_wh"] == [1024, 768]
    K[:2, 2] += 0.5
    K[0] *= w / 1024
    K[1] *= h / 768
    K[1, 2] += pad
    if integer:
        K[:2, 2] -= 0.5
    return torch.tensor(K, device=dev, dtype=torch.float32)


def relative(a, b, dev):
    return torch.tensor(np.linalg.solve(b["T_c2w"], a["T_c2w"]), device=dev, dtype=torch.float32)


def read_frame(r):
    with Image.open(r["rgb_path"]) as f:
        color = np.asarray(f.convert("RGB")).copy()
    z = np.load(r["depth_path"], allow_pickle=False)
    z[~np.load(r["valid_mask_path"], allow_pickle=False).astype(bool, copy=False)] = 0.0
    support = np.load(r["image_mask_path"], allow_pickle=False) if r["image_mask_path"] else None
    return color, z, support


def stream(indices, pairs, records):
    """Finite CPU lookahead in sampler order. Worker threads never touch CUDA."""

    def load(i):
        p = pairs[i]
        return i, read_frame(records[p["source"]]), read_frame(records[p["target"]])

    it = iter(indices)
    with ThreadPoolExecutor(max_workers=3) as pool:
        queue = []
        for i in it:
            queue.append(pool.submit(load, i))
            if len(queue) >= 4:
                yield queue.pop(0).result()
        for j in queue:
            yield j.result()


def resize(x, wh, mode="nearest-exact", align=None):
    return F.interpolate(x, (wh[1], wh[0]), mode=mode, align_corners=align)


class Frame:
    def __init__(self, record, arrays, wh, dev):
        self.r = record
        self.dev = dev
        self.original = torch.from_numpy(arrays[0]).to(dev).permute(2, 0, 1)[None].float() / 255
        self.original_mask = (
            None if arrays[2] is None else torch.from_numpy(arrays[2]).to(dev)[None, None].float()
        )
        self.rgb = resize(self.original, wh, "bilinear", False)
        self.z = resize(torch.from_numpy(arrays[1]).to(dev)[None, None], wh)
        self.support = self.mask(wh)
        self.K = camera(record, wh, dev)

    def mask(self, wh):
        if self.original_mask is None:
            return torch.ones(1, 1, wh[1], wh[0], device=self.dev, dtype=torch.bool)
        return resize(self.original_mask, wh) > 0.5


@torch.no_grad()
def masks(a, b, z, alpha):
    """Frustum and rectification support, independently of student alpha."""
    e = relative(a.r, b, a.dev)
    ka, kb = (camera(r, TARGET, a.dev, integer=True) for r in (a.r, b))
    fr = view_frustum_mask(z, alpha, e, kb, ka)
    if a.original_mask is None:
        return fr, fr
    h, w = z.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(h, device=a.dev), torch.arange(w, device=a.dev), indexing="ij"
    )
    pixels = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1).float()
    tr = torch.linalg.inv(e)
    pts = torch.linalg.inv(kb) @ pixels * z.reshape(1, -1)
    uvz = ka @ (tr[:3, :3] @ pts + tr[:3, 3:4])
    uv = (uvz[:2] / uvz[2:3].clamp_min(1.0e-6)).round().long()
    inside = a.mask(TARGET)[0, 0, uv[1].clamp(0, h - 1), uv[0].clamp(0, w - 1)].reshape_as(z)
    return fr, fr & inside
