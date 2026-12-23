"""Save only the student head. Exported weights can be used with infer.py --head."""

import os
from pathlib import Path

import torch


def atomic_torch(path, obj):
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def export_head(head, step, path):
    from src.models.da3 import FORMAT, PREFIX

    state = {PREFIX + k: v.detach().cpu() for k, v in head.state_dict().items()}
    atomic_torch(
        path,
        dict(
            format=FORMAT,
            step=step,
            state_dict=state,
            gaussian_depth_parameterization="ray",
            geometry_camera="calibrated",
            camera_input="calibrated",
            rgb_mode="sh",
            gaussian_layers=1,
        ),
    )
