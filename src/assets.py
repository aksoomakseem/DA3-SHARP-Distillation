"""Public upstream identities and exact files used by the selected checkpoint."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
DA3_ID = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
DA3_REVISION = "b2359bdf726fb44ef62acca04d629dcf158053e7"
SHARP_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
HEAD = "da3_gs_head_e6.pt"
RELEASE = "v1.0.0"
SHA256 = {
    "config.json": "09adf89474017e717bc05aa86fd3a378708ba8914b036d61874eced328069468",
    "model.safetensors": "8ebe871a022ed58d2fc8fdfb2ebdb31d57b60fe39611c849095851a7b7c6020c",
    HEAD: "c07d7784d9ec6ea770b706ba8c77f143980ff021271008d53fbd910e8df7eda0",
    "sharp_2572gikvuh.pt": "94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for part in iter(lambda: file.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def verify(path, name):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing {name}. See scripts/download_weights.py --help.")
    if digest(path) != SHA256[name]:
        raise ValueError(f"SHA-256 mismatch for {name}. Please check its version.")
