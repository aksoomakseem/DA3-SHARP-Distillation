"""Retrieve the private course head and/or public upstream files, with SHA-256 checks."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.assets import (
    DA3_ID,
    DA3_REVISION,
    HEAD,
    RELEASE,
    ROOT,
    SHARP_URL,
    WEIGHTS,
    verify,
)


def fetch(name, dest, repo):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        pending = Path(tmp) / name
        if name == HEAD:
            if not shutil.which("gh"):
                raise RuntimeError(
                    "Install GitHub CLI and run gh auth login, or download the .pt from Releases manually"
                )
            cmd = ["gh", "release", "download", RELEASE, "--pattern", name, "--dir", tmp]
            if repo:
                cmd += ["--repo", repo]
            subprocess.run(cmd, cwd=ROOT, check=True)
        elif name == Path(SHARP_URL).name:
            with urlopen(SHARP_URL, timeout=120) as src, pending.open("wb") as f:
                shutil.copyfileobj(src, f, length=4 << 20)
        else:
            from huggingface_hub import hf_hub_download

            # HF can resume interrupted public downloads in its cache.
            verified = Path(
                hf_hub_download(DA3_ID, filename=name, revision=DA3_REVISION, token=False)
            )
            verify(verified, name)
            try:
                pending.hardlink_to(verified.resolve())
            except OSError:
                shutil.copyfile(verified, pending)
        verify(pending, name)
        pending.replace(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        choices=["ours", "head", "da3", "sharp"],
        default="ours",
        help="ours = E6 and DA3 only. sharp is optional for training.",
    )
    p.add_argument("--repo", help="Owner/repository for gh if running without a Git remote")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    paths = []
    if args.model in ("ours", "head"):
        paths.append(args.weights / HEAD)
    if args.model in ("ours", "da3"):
        paths.extend(args.weights / "da3" / k for k in ("config.json", "model.safetensors"))
    if args.model == "sharp":
        paths.append(args.weights / Path(SHARP_URL).name)
    for path in paths:
        if not path.exists() and not args.verify_only:
            print("Downloading", path.name, flush=True)
            fetch(path.name, path, args.repo)
        verify(path, path.name)
        print("Verified", path.name, flush=True)


if __name__ == "__main__":
    main()
