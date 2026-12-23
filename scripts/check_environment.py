"""Check the selected inference runtime without downloading weights."""

import argparse
import importlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.assets import HEAD, WEIGHTS, verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--training", action="store_true")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--check-files", action="store_true")
    a = p.parse_args()
    modules = ["torch", "torchvision", "depth_anything_3.api", "src.models.da3", "imageio_ffmpeg"]
    if a.cuda or a.training:
        modules += ["gsplat"]
    if a.training:
        modules += ["sharp.models", "lpips", "DISTS_pytorch"]
    for name in modules:
        lib = importlib.import_module(name)
        print("OK", name, getattr(lib, "__version__", ""))
    import torch

    if a.cuda or a.training:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        print("GPU", torch.cuda.get_device_name(), "torch CUDA", torch.version.cuda)
        if shutil.which("nvcc") is None:
            print("Warning: a JIT build of gsplat may require nvcc.")
    if a.check_files:
        files = [a.weights / "da3" / f for f in ("config.json", "model.safetensors")]
        files.append(a.weights / ("sharp_2572gikvuh.pt" if a.training else HEAD))
        for path in files:
            verify(path, path.name)
            print("verified", path.name)


if __name__ == "__main__":
    main()
