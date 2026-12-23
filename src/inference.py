"""The CLI never reads target images, training labels, caches, or SHARP."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn.functional import interpolate

from .assets import HEAD, ROOT, WEIGHTS, verify
from .rendering.camera import cameras, dimensions, resize_k
from .rendering.gaussians import novel_view


def arguments(video=False):
    p = argparse.ArgumentParser(description="Render a nearby view using one RGB image.")
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--model", choices=["ours", "da3"], default="ours")
    p.add_argument("--da3-dir", type=Path, default=WEIGHTS / "da3")
    p.add_argument(
        "--head",
        type=Path,
        help="A compatible local head export. Defaults to the verified E6 release.",
    )
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument(
        "--camera", type=Path, help="JSON containing K and optionally target_K, relative_w2c"
    )
    p.add_argument(
        "--shift-x", type=float, help="Horizontal camera movement in meters, default 0.05"
    )
    p.add_argument("--long-edge", type=int, help="Model input long edge, multiple of 14")
    p.add_argument("--render-size", type=int, help="Rendered long edge, even")
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    p.add_argument("--seed", type=int, default=20261222)
    if video:
        p.add_argument("--frames", type=int, default=60)
        p.add_argument("--fps", type=int, default=24)
    return p


def rgb8(x):
    if not torch.isfinite(x).all():
        raise RuntimeError("Non-finite rendered color")
    return x[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().contiguous().cpu().numpy()


def resolve(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for a small preview.")
    device = torch.device(
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        print("Using a CPU preview. It is not the CUDA evaluation renderer.", flush=True)
    for filename in ("config.json", "model.safetensors"):
        verify(args.da3_dir / filename, filename)
    if args.model == "da3" and args.head:
        raise ValueError("--head requires --model ours")
    head = None
    if args.model == "ours":
        head = args.head or WEIGHTS / HEAD
        if args.head is None:
            verify(head, HEAD)
        elif not head.is_file():
            raise FileNotFoundError("Missing custom head")
    return device, head


@torch.no_grad()
def run(args, video=False):
    device, head = resolve(args)
    with Image.open(args.image) as im:
        pic = ImageOps.exif_transpose(im).convert("RGB")
    cpu = device.type == "cpu"
    long_edge = args.long_edge if args.long_edge is not None else (392 if cpu else 1176)
    out_edge = args.render_size if args.render_size is not None else (512 if cpu else 1536)
    grid, size = dimensions(pic.size, long_edge, out_edge)
    ka, kb, pose = cameras(pic.size, device, args.camera, args.shift_x)
    if video and (
        args.frames < 2
        or args.fps < 1
        or not torch.allclose(pose[:3, :3], torch.eye(3, device=device))
    ):
        raise ValueError(
            "Video supports pure translation with at least 2 frames and positive fps"
        )
    if not args.camera:
        print(
            "No calibration supplied. Using centered K with f = max(width,height). Scale is approximate."
        )
    from .models.da3 import encode, load_student

    print(f"Loading {args.model}, source {grid}, render {size}", flush=True)
    api = load_student(args.da3_dir, device, head)
    x = torch.from_numpy(np.array(pic)).to(device).float().permute(2, 0, 1)[None] / 255.0
    image = interpolate(x, (grid[1], grid[0]), mode="bilinear", align_corners=False)
    mask = torch.ones((1, 1, grid[1], grid[0]), device=device, dtype=torch.bool)
    torch.manual_seed(args.seed)
    scene = encode(api, image, resize_k(ka, pic.size, grid), mask)
    del api
    folder = args.out / args.model
    folder.mkdir(parents=True, exist_ok=True)
    target = resize_k(kb, pic.size, size)
    if video:
        import imageio_ffmpeg as ffmpeg

        writer = ffmpeg.write_frames(
            str(folder / "views.mp4"),
            size,
            fps=args.fps,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            macro_block_size=1,
            quality=8,
        )
        writer.send(None)
        try:
            for i in range(args.frames):
                t = (1 - math.cos(math.pi * i / (args.frames - 1))) / 2
                view = pose.clone()
                view[:3, 3] *= t
                k = resize_k(torch.lerp(ka, kb, t), pic.size, size)
                writer.send(rgb8(novel_view(scene, view, k, size)[0]).tobytes())
        finally:
            writer.close()
        if not (folder / "views.mp4").stat().st_size:
            raise RuntimeError("Empty video")
    else:
        rgb, z, alpha = novel_view(scene, pose, target, size)
        if (
            not torch.isfinite(z).all()
            or not torch.isfinite(alpha).all()
            or not (alpha > 0.01).any()
        ):
            raise RuntimeError("Invalid or empty render. Check camera calibration and pose.")
        Image.fromarray(rgb8(rgb)).save(folder / "rgb.png")
        Image.fromarray(alpha[0, 0].clamp(0, 1).mul(255).round().byte().cpu().numpy()).save(
            folder / "alpha.png"
        )
        np.save(folder / "depth_m.npy", z[0, 0].float().cpu().numpy())
    metadata = dict(
        model=args.model,
        head="custom" if args.head else ("E6" if head else "official"),
        source_grid_wh=grid,
        output_wh=size,
        K=ka.tolist(),
        target_K=kb.tolist(),
        relative_w2c=pose.tolist(),
        scale=scene[2],
        seed=args.seed,
        renderer="cpu_preview" if cpu else "gsplat",
        camera_supplied=bool(args.camera),
    )
    (folder / ("video.json" if video else "view.json")).write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print("Wrote", folder)
