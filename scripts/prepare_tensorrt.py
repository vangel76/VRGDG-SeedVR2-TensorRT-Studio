"""Export and build the fixed-shape TensorRT RTX VAE engines (four required, three optional)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
ARTIFACTS = ROOT / "tensorrt_backend" / "artifacts"

PROFILES = (
    ("encoder 5-frame", "vae_encoder_5f_tile512", "export_vae_encoder.py", ("--height", "512", "--width", "512", "--frames", "5", "--legacy-export")),
    ("encoder 21-frame", "vae_encoder_21f_tile512", "export_vae_encoder.py", ("--height", "512", "--width", "512", "--frames", "21", "--legacy-export")),
    ("decoder 5-frame", "vae_decoder_tile_512_5f", "export_vae_decoder.py", ("--height", "512", "--width", "512", "--latent-frames", "2", "--legacy-export")),
    ("decoder 21-frame", "vae_decoder_tile_256_21f", "export_vae_decoder.py", ("--height", "256", "--width", "256", "--latent-frames", "6", "--legacy-export")),
)
# Optional faster 21-frame decoder (512 px tiles). Its build needs a 16 GB workspace and its context ~12 GB VRAM;
# a failure here is reported but does not fail the install (the 256 px engine above is the fallback).
OPTIONAL_PROFILES = (
    ("decoder 21-frame large tiles", "vae_decoder_tile_512_21f", "export_vae_decoder.py", ("--height", "512", "--width", "512", "--latent-frames", "6", "--legacy-export")),
)
WORKSPACE_GB = {"vae_decoder_tile_512_21f": "16"}
# Optional FP8 variants (~30% faster); need FP8 tensor cores (compute capability 8.9+).
# (label, FP16 source stem, FP8 stem, calibration table, export profile used when the FP16 ONNX is missing)
FP8_PROFILES = (
    ("decoder 21-frame FP8", "vae_decoder_tile_512_21f", "vae_decoder_tile_512_21f_fp8", "vae_decoder_fp8_amax.json", OPTIONAL_PROFILES[0]),
    ("encoder 21-frame FP8", "vae_encoder_21f_tile512", "vae_encoder_21f_tile512_fp8", "vae_encoder_fp8_amax.json", PROFILES[1]),
)


def run(command: list[str]) -> None:
    print("\n> " + subprocess.list2cmdline(command), flush=True)
    subprocess.run([command[0], "-u", *command[1:]], cwd=ROOT, check=True)


def export_with_fallback(exporter: str, arguments: tuple[str, ...], onnx: Path) -> None:
    """Export on GPU first, retrying on CPU if the GPU export fails."""
    gpu_arguments = (*arguments, "--device", "cuda")
    try:
        run([str(PYTHON), str(ROOT / "tools" / exporter), *gpu_arguments, "--output", str(onnx)])
    except subprocess.CalledProcessError:
        print("GPU ONNX export failed; retrying this profile on CPU to avoid setup OOM.", flush=True)
        cpu_arguments = (*arguments, "--device", "cpu")
        run([str(PYTHON), str(ROOT / "tools" / exporter), *cpu_arguments, "--output", str(onnx)])

def fp8_supported() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (8, 9)
    except Exception:
        return False


def build_fp8_engines() -> None:
    """Quantize to FP8 Q/DQ and build; optional, never fails the install."""
    for label, source_stem, stem, table, export_profile in FP8_PROFILES:
        engine = ARTIFACTS / f"{stem}.rtxplan"
        if engine.exists() and engine.stat().st_size > 1_000_000:
            print(f"Skipping {label}; engine already exists: {engine.name}")
            continue
        if not fp8_supported():
            print(f"Skipping {label}: this GPU has no FP8 tensor cores (needs RTX 40 series or newer).", flush=True)
            continue
        source = ARTIFACTS / f"{source_stem}.onnx"
        onnx = ARTIFACTS / f"{stem}.onnx"
        print(f"\nPreparing TensorRT {label} profile (keep this window open)...", flush=True)
        started = time.perf_counter()
        try:
            if not source.exists():
                _label, _stem, exporter, arguments = export_profile
                export_with_fallback(exporter, arguments, source)
            if not onnx.exists():
                run([str(PYTHON), str(ROOT / "tools" / "quantize_vae_fp8.py"), str(source), "--output", str(onnx),
                     "--table", str(ROOT / "tools" / table)])
            run([str(PYTHON), str(ROOT / "tools" / "build_tensorrt_engine.py"), str(onnx), "--output", str(engine), "--workspace-gb", "16"])
            if not engine.exists():
                raise RuntimeError(f"TensorRT did not create {engine}")
        except (subprocess.CalledProcessError, RuntimeError) as exc:
            print(f"Optional {label} engine skipped ({exc}); the FP16 engine is used instead.", flush=True)
            continue
        print(f"Completed {label} in {time.perf_counter() - started:.1f}s", flush=True)


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for optional, (label, stem, exporter, arguments) in [(False, p) for p in PROFILES] + [(True, p) for p in OPTIONAL_PROFILES]:
        onnx = ARTIFACTS / f"{stem}.onnx"
        engine = ARTIFACTS / f"{stem}.rtxplan"
        if engine.exists() and engine.stat().st_size > 1_000_000:
            print(f"Skipping {label}; engine already exists: {engine.name}")
            continue
        print(f"\nPreparing TensorRT {label} profile (keep this window open)...", flush=True)
        started = time.perf_counter()
        try:
            if not onnx.exists():
                export_with_fallback(exporter, arguments, onnx)
            run([str(PYTHON), str(ROOT / "tools" / "build_tensorrt_engine.py"), str(onnx), "--output", str(engine),
                 "--workspace-gb", WORKSPACE_GB.get(stem, "8")])
            if not engine.exists():
                raise RuntimeError(f"TensorRT did not create {engine}")
        except (subprocess.CalledProcessError, RuntimeError) as exc:
            if not optional:
                raise
            print(f"Optional {label} engine skipped ({exc}); the standard engine is used instead.", flush=True)
            continue
        print(f"Completed {label} in {time.perf_counter() - started:.1f}s", flush=True)
    build_fp8_engines()
    print("\nAll TensorRT VAE engines are ready.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"TensorRT preparation failed with exit code {exc.returncode}. Run the installer again to resume.", file=sys.stderr)
        raise SystemExit(exc.returncode)
