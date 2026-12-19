"""Deploy the Petroleum Station SOP Monitor Docker app to Hugging Face Spaces."""

from __future__ import annotations

import os
import pathlib
import shutil
import tempfile
from huggingface_hub import HfApi

TOKEN = os.environ["HF_TOKEN"]
REPO_ID = "ManaalPervaiz/petroleum-sop-monitor"

SPACE_README = """---
title: Petroleum Station SOP Monitor
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
---

# Petroleum Station SOP Monitor
Real-time fuel-tanker unloading & forecourt SOP violation detection (FastAPI + ONNX Runtime).
"""


def main() -> None:
    api = HfApi(token=TOKEN)
    api.create_repo(
        repo_id=REPO_ID,
        repo_type="space",
        space_sdk="docker",
        exist_ok=True,
    )
    print(f"Space ready: https://huggingface.co/spaces/{REPO_ID}")

    root = pathlib.Path(".").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        stage = pathlib.Path(tmp)
        for rel in ["Dockerfile", "requirements-serve.txt", "requirements.txt", "pyproject.toml"]:
            src = root / rel
            if src.exists():
                shutil.copy2(src, stage / rel)

        for folder in ["app", "configs", "src"]:
            shutil.copytree(
                root / folder,
                stage / folder,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
            )

        (stage / "models").mkdir(exist_ok=True)
        onnx_src = root / "models" / "sop_yolo_best_v4.onnx"
        if onnx_src.exists():
            shutil.copy2(onnx_src, stage / "models" / "sop_yolo_best_v4.onnx")
            print(f"Staged ONNX model ({onnx_src.stat().st_size / 1e6:.1f} MB)")

        (stage / "README.md").write_text(SPACE_README, encoding="utf-8")

        print("Uploading folder to Hugging Face Space...")
        api.upload_folder(
            folder_path=str(stage),
            repo_id=REPO_ID,
            repo_type="space",
            commit_message="Deploy Petroleum Station SOP Monitor (Docker + ONNX)",
        )
        print(f"Uploaded! Live Space: https://huggingface.co/spaces/{REPO_ID}")
        print(f"Direct App URL: https://manaalpervaiz-petroleum-sop-monitor.hf.space/")


if __name__ == "__main__":
    main()
