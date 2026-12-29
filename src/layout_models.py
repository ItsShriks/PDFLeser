"""Locate the pretrained layout models used by the detection scripts.

The Dropbox links built into LayoutParser and its config files no longer work.
The same models are hosted by LayoutParser on Hugging Face:
https://huggingface.co/layoutparser/detectron2
"""

import os
import urllib.request
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "Models"

# Pinned so that the downloaded files cannot change unexpectedly.
_REVISION = "bdedfd979ad33a5713af334da14ec09688e7e9de"
_BASE_URL = f"https://huggingface.co/layoutparser/detectron2/resolve/{_REVISION}"

PUBLAYNET_MASK_RCNN = "PubLayNet/mask_rcnn_R_50_FPN_3x"
PUBLAYNET_FASTER_RCNN = "PubLayNet/faster_rcnn_R_50_FPN_3x"

# The first file that exists is used.
YOLO11_FILENAMES = ("yolo11m_doc_layout.pt", "yolo11n_doc_layout.pt")


def config_path(model: str) -> Path:
    """Local path of a model's config, e.g. for "PubLayNet/mask_rcnn_R_50_FPN_3x"."""
    dataset, architecture = model.split("/")
    prefix = "" if dataset == "PubLayNet" else f"{dataset}_"
    return MODEL_DIR / f"config_{prefix}{architecture}.yml"


def ensure_config(model: str) -> str:
    """Return the local config path, downloading the file (about 5 KB) if missing."""
    path = config_path(model)
    if not path.exists():
        url = f"{_BASE_URL}/{model}/config.yml"
        print(f"Downloading {url}")
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary name first so a failure never leaves a partial config.
        partial = path.with_name(path.name + ".part")
        partial.write_bytes(data)
        os.replace(partial, path)
    return str(path)


def weights_config(model: str) -> list:
    """Detectron2 options that replace the dead weights link in the config.

    Pass these in `extra_config`. Detectron2 downloads the weights on first use
    (about 330-860 MB, depending on the model) and caches them.
    """
    return ["MODEL.WEIGHTS", f"{_BASE_URL}/{model}/model_final.pth"]


def find_yolo11_weights(model_dir: Path = MODEL_DIR) -> Path:
    """Return the YOLO11 document-layout weights found in model_dir.

    If there are none, the path of the file to download is returned.
    """
    for name in YOLO11_FILENAMES:
        path = Path(model_dir) / name
        if path.exists():
            return path
    return Path(model_dir) / YOLO11_FILENAMES[0]
