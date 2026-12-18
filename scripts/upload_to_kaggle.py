"""Upload GSO-Net directly from local PC to Kaggle Datasets with a live progress bar."""

import json
import os
import subprocess
import sys
from pathlib import Path

DATA_DIR = Path(r"E:\Petroleum Station SOP Monitor\data\raw\GSO-Net")
KAGGLE_JSON = Path(r"C:\Users\HP\.kaggle\kaggle.json")


def setup_metadata():
    if not KAGGLE_JSON.exists():
        print(f"Error: {KAGGLE_JSON} not found!")
        sys.exit(1)

    # Read credentials
    creds = json.loads(KAGGLE_JSON.read_text())
    os.environ["KAGGLE_USERNAME"] = creds["username"]
    os.environ["KAGGLE_KEY"] = creds["key"]

    meta_file = DATA_DIR / "dataset-metadata.json"
    meta = {
        "title": "GSO-Net Full Dataset",
        "id": f"{creds['username']}/gso-net-full",
        "licenses": [{"name": "CC-BY-NC-4.0"}],
    }
    meta_file.write_text(json.dumps(meta, indent=2))
    print(f"Created {meta_file}")


def main():
    print("=== Uploading GSO-Net to Kaggle ===")
    setup_metadata()

    # Call kaggle datasets create
    cmd = [
        sys.executable,
        "-m",
        "kaggle",
        "datasets",
        "create",
        "-p",
        str(DATA_DIR),
        "-r",
        "zip",
        "-u",
    ]
    print("Running command:", " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in proc.stdout:
        print(line, end="")
    proc.wait()
    if proc.returncode == 0:
        print("\nSuccess! Dataset uploaded to Kaggle.")
    else:
        print(f"\nExited with code: {proc.returncode}")


if __name__ == "__main__":
    main()
