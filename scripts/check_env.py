"""Environment check. Run this first, on any machine.

    python scripts/check_env.py

Writes docs/ENVIRONMENT.md and prints a table. Exit code 0 unless a hard
blocker is found and --strict is passed.
"""

from __future__ import annotations

import argparse
import importlib
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gopetrol.config import data_root, load_classes, load_config, load_rules  # noqa: E402

REQUIRED = {
    "numpy": "1.26",
    "cv2": "4.9",
    "yaml": "6.0",
    "pandas": "2.1",
    "PIL": "10.0",
    "scipy": "1.11",
    "requests": "2.31",
    "tqdm": "4.66",
    "fastapi": "0.110",
    "uvicorn": "0.29",
    "streamlit": "1.33",
    "pytest": "8.0",
    "psutil": "5.9",
    "gdown": "5.1",
}

OPTIONAL = {
    "torch": "2.3",
    "torchvision": "0.18",
    "ultralytics": "8.3",
    "sahi": "0.11",
    "onnxruntime": "1.18",
}

BINARIES = ["ffmpeg", "ffprobe", "git", "yt-dlp"]

MIN_FREE_GB_DATA = 20.0


def _version_tuple(text: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in str(text).replace("-", ".").split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _check_pkg(name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - report any import failure
        return False, f"import failed: {type(exc).__name__}"
    version = getattr(mod, "__version__", None)
    if version is None and name == "cv2":
        version = getattr(mod, "version", {}).get("opencv")
    return True, str(version or "unknown")


def _check_bin(name: str) -> tuple[bool, str]:
    path = shutil.which(name)
    if not path:
        return False, "not on PATH"
    try:
        out = subprocess.run(
            [path, "-version" if name in {"ffmpeg", "ffprobe"} else "--version"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        first = (out.stdout or out.stderr or "").strip().splitlines()
        return True, first[0][:80] if first else path
    except Exception:  # noqa: BLE001
        return True, path


def _gpu() -> tuple[bool, str]:
    try:
        import torch

        if torch.cuda.is_available():
            return True, f"CUDA {torch.version.cuda} / {torch.cuda.get_device_name(0)}"
        return False, "torch present, CUDA unavailable"
    except Exception:  # noqa: BLE001
        return False, "torch not installed"


def _ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:  # noqa: BLE001
        return None


def _disk(path: Path) -> tuple[float, float]:
    target = path if path.exists() else path.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    return round(usage.free / 1024**3, 1), round(usage.total / 1024**3, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--out", default="docs/ENVIRONMENT.md")
    args = parser.parse_args()

    blockers: list[str] = []
    warnings: list[str] = []
    lines: list[str] = []
    rows: list[tuple[str, str, str, str]] = []

    py_ok = sys.version_info >= (3, 10)
    rows.append(("python", "required", "ok" if py_ok else "FAIL", platform.python_version()))
    if not py_ok:
        blockers.append("Python 3.10+ required")

    for name, minimum in REQUIRED.items():
        ok, version = _check_pkg(name)
        status = "ok"
        if not ok:
            status = "FAIL"
            blockers.append(f"{name} missing ({version})")
        elif _version_tuple(version) and _version_tuple(version) < _version_tuple(minimum):
            status = "old"
            warnings.append(f"{name} {version} < {minimum}")
        rows.append((name, f">={minimum}", status, version))

    for name, minimum in OPTIONAL.items():
        ok, version = _check_pkg(name)
        status = "ok" if ok else "missing"
        if ok and _version_tuple(version) and _version_tuple(version) < _version_tuple(minimum):
            status = "old"
        rows.append((name, f">={minimum} (optional)", status, version))

    for name in BINARIES:
        ok, detail = _check_bin(name)
        rows.append((name, "required", "ok" if ok else "FAIL", detail))
        if not ok:
            blockers.append(f"{name} not found on PATH")

    gpu_ok, gpu_detail = _gpu()
    rows.append(("cuda", "optional", "ok" if gpu_ok else "cpu-only", gpu_detail))
    if not gpu_ok:
        warnings.append("no CUDA GPU: train on Colab/Kaggle, serve inference on CPU")

    droot = data_root()
    free_gb, total_gb = _disk(droot)
    rows.append(("disk:data_root", f">={MIN_FREE_GB_DATA:.0f} GB free", "ok" if free_gb >= MIN_FREE_GB_DATA else "low", f"{free_gb} / {total_gb} GB free @ {droot}"))
    if free_gb < MIN_FREE_GB_DATA:
        warnings.append(f"only {free_gb} GB free at {droot}; GSO-SOP needs ~20 GB+")

    ram = _ram_gb()
    rows.append(("ram", "informational", "info", f"{ram} GB" if ram else "unknown"))
    rows.append(("cpu", "informational", "info", platform.processor() or "unknown"))

    # Config sanity: fails loudly if a YAML is broken.
    try:
        cfg = load_config()
        classes = load_classes()
        rules = load_rules()
        n_classes = len(classes.get("names", {}))
        n_rules = len(rules.get("rules", []))
        rows.append(("configs", "load", "ok", f"{n_classes} classes, {n_rules} rules, imgsz={cfg['inference']['imgsz']}"))
    except Exception as exc:  # noqa: BLE001
        rows.append(("configs", "load", "FAIL", f"{type(exc).__name__}: {exc}"))
        blockers.append("config files failed to load")

    width = max(len(r[0]) for r in rows) + 2
    print(f"\nPetroleum Station SOP Monitor SOP - environment check  ({datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC})\n")
    print(f"{'component':<{width}}{'expect':<24}{'status':<12}detail")
    print("-" * 100)
    for name, expect, status, detail in rows:
        print(f"{name:<{width}}{expect:<24}{status:<12}{detail}")

    print("\nBLOCKERS:" if blockers else "\nBLOCKERS: none")
    for item in blockers:
        print(f"  - {item}")
    print("WARNINGS:" if warnings else "WARNINGS: none")
    for item in warnings:
        print(f"  - {item}")

    lines.append("# Environment report")
    lines.append("")
    lines.append(f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} by `scripts/check_env.py`.")
    lines.append(f"Machine-specific; gitignored.")
    lines.append("")
    lines.append(f"- OS: {platform.platform()}")
    lines.append(f"- Python: {platform.python_version()} ({sys.executable})")
    lines.append(f"- CPU: {platform.processor() or 'unknown'} / {platform.machine()}")
    lines.append(f"- RAM: {ram} GB")
    lines.append(f"- data_root: `{droot}` ({free_gb} GB free)")
    lines.append(f"- CUDA: {gpu_detail}")
    lines.append("")
    lines.append("| component | expect | status | detail |")
    lines.append("| --- | --- | --- | --- |")
    for name, expect, status, detail in rows:
        lines.append(f"| {name} | {expect} | {status} | {detail} |")
    lines.append("")
    lines.append("## Blockers")
    lines.extend([f"- {b}" for b in blockers] or ["- none"])
    lines.append("")
    lines.append("## Warnings")
    lines.extend([f"- {w}" for w in warnings] or ["- none"])
    lines.append("")

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {out}")

    if blockers and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
