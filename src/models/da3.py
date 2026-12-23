"""Use the original Nested model. The release contains only the native Gaussian head."""

import types
from contextlib import nullcontext

import torch
from depth_anything_3.api import DepthAnything3
from depth_anything_3.utils.alignment import (
    apply_metric_scaling,
    compute_alignment_mask,
    compute_sky_mask,
    least_squares_scale_scalar,
    sample_tensor_for_quantile,
)

PREFIX = "da3.gs_head."
FORMAT = "hypersim_da3_native_delta_v1"


def calibrated_geometry(net):
    # The camera head estimates K. Override it before BOTH Gaussian lifting and
    # the metric branch, exactly as in training. Never patch installed DA3 files.
    original = net._process_gs_head

    def process(self, features, H, W, output, in_images, extrinsics=None, intrinsics=None):
        k = self._input_k
        if k.shape != output.intrinsics.shape:
            raise ValueError("Unexpected intrinsic matrix shape")
        output.intrinsics = k.detach().clone().to(output.intrinsics)
        return original(features, H, W, output, in_images, extrinsics, intrinsics)

    net._process_gs_head = types.MethodType(process, net)


def load_student(directory, device, checkpoint=None, *, train=False):
    if not all((directory / f).is_file() for f in ("model.safetensors", "config.json")):
        raise FileNotFoundError(
            "DA3 files missing. Run python scripts/download_weights.py --model da3"
        )
    api = DepthAnything3.from_pretrained(str(directory), local_files_only=True)
    api.eval().requires_grad_(False)
    net = api.model.da3
    head = net.gs_head
    if sum(t.numel() for t in head.parameters()) != 35_628_486:
        raise ValueError("Expected the DA3 Nested Giant Large 1.1 native head")
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            state.get("format") != FORMAT
            or state.get("gaussian_layers") != 1
            or state.get("rgb_mode") != "sh"
        ):
            raise ValueError(
                "Expected a native single-layer SH head export, not an optimizer checkpoint"
            )
        tensors = state["state_dict"]
        if not tensors or not all(k.startswith(PREFIX) for k in tensors):
            raise ValueError("Invalid gs_head keys")
        head.load_state_dict({k.removeprefix(PREFIX): v for k, v in tensors.items()}, strict=True)
        del state, tensors
    calibrated_geometry(net)
    api.to(device)
    if train:
        head.train().requires_grad_(True)
        if any(
            p.requires_grad and not n.startswith(PREFIX) for n, p in api.model.named_parameters()
        ):
            raise RuntimeError("Unexpected trainable module")
    return api


def precision(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else nullcontext()
    )


@torch.no_grad()
def metric_scale(pred, model, images, mask):
    # DA3 Nested estimates its scale from the source only. No target/GT fitting.
    metric = model(images)
    meters = apply_metric_scaling(metric.depth, pred.intrinsics)
    good = compute_sky_mask(metric.sky, threshold=0.3) & mask
    if not good.any():
        raise ValueError("No usable non-sky pixels in this image")
    median = torch.quantile(
        sample_tensor_for_quantile(pred.depth_conf[good], max_samples=100000), 0.5
    )
    use = compute_alignment_mask(pred.depth_conf, good, pred.depth, meters, median) & mask
    if not use.any():
        raise ValueError("No usable alignment pixels in this image")
    s = least_squares_scale_scalar(meters[use], pred.depth[use]).item()
    if not 0 < s < float("inf"):
        raise ValueError("Invalid source scale")
    return s


def encode(api, rgb, k, support):
    """One input, one scene. Enable gradients on the head only during training."""
    net = api.model.da3
    x = (
        (rgb - rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None])
        / rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    )[:, None]
    kin = k[None, None]
    net._input_k = kin
    eye = torch.eye(4, device=rgb.device)
    with precision(rgb.device):
        pred = net(
            x,
            eye[None, None],
            kin,
            export_feat_layers=[],
            infer_gs=True,
            use_ray_pose=False,
            ref_view_strategy="saddle_balanced",
        )
        if not torch.equal(pred.intrinsics, kin.to(pred.intrinsics)):
            raise RuntimeError("Incompatible DA3 calibrated intrinsics")
        scale = metric_scale(pred, api.model.da3_metric, x, support)
    extr = pred.extrinsics[0, 0].float()
    if extr.shape == (3, 4):
        extr = torch.cat((extr, eye[3:]), dim=0)
    gaussians = pred.gaussians
    gaussians.opacities = gaussians.opacities * support.reshape_as(gaussians.opacities).float()
    return gaussians, extr, scale
