"""Stable and optimized TensorRT decode paths sharing post-processing/assembly."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import torch

from .cancellation import cancellation_requested
from .media import MediaError, probe, resolve_frame_rate
from .paths import ROOT, VENV_PYTHON
from .persistent_decoder import run_persistent_decoder
from .postprocess_runner import run_postprocess_jobs


TRT_RUNNER = ROOT / "tools" / "run_tensorrt_tiled.py"
TRT_ASSEMBLER = ROOT / "tools" / "assemble_tensor_video.py"
TRT_POSTPROCESS = ROOT / "tools" / "postprocess_tensor_video.py"
TRT_ARTIFACTS = ROOT / "tensorrt_backend" / "artifacts"
TRT_ENGINE_21F = TRT_ARTIFACTS / "vae_decoder_tile_256_21f.rtxplan"
TRT_ENGINE_5F = TRT_ARTIFACTS / "vae_decoder_tile_512_5f.rtxplan"
# Optional 512 px / 21-frame decoder: ~5x fewer tiles than the 256 px engine (faster, fewer seams) but its
# execution context needs ~12 GB VRAM. Used by the optimized decoder; failures fall back to the 256 px engine.
TRT_ENGINE_21F_LARGE = TRT_ARTIFACTS / "vae_decoder_tile_512_21f.rtxplan"
# FP8 build of the same 512 px decoder (tools/quantize_vae_decoder_fp8.py): ~30% faster again, ~49 dB vs FP16.
TRT_ENGINE_21F_FP8 = TRT_ARTIFACTS / "vae_decoder_tile_512_21f_fp8.rtxplan"
ProgressCallback = Callable[[float, str], None]


def _unpadded_output_size(source: Path, resolution: int, max_resolution: int) -> tuple[int, int]:
    """Reproduce SideResize dimensions before DivisiblePad adds black pixels."""
    info = probe(source)
    if info.width >= info.height:
        height = int(resolution)
        width = int(resolution * info.width / info.height)
    else:
        width = int(resolution)
        height = int(resolution * info.height / info.width)
    if max_resolution > 0 and max(width, height) > max_resolution:
        scale = max_resolution / max(width, height)
        width, height = round(width * scale), round(height * scale)
    return max(2, width // 2 * 2), max(2, height // 2 * 2)


def _safe_print(value: str, *, end: str = "\n") -> None:
    try:
        print(value, end=end, flush=True)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(value.encode(encoding, errors="replace").decode(encoding, errors="replace"), end=end, flush=True)


def _profile_latents(latent_files: list[Path]) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for index, latent_file in enumerate(latent_files, start=1):
        payload = torch.load(latent_file, map_location="cpu", weights_only=False)
        latent = payload["latent"]
        latent_frames = int(latent.shape[2])
        finite = torch.isfinite(latent).all().item()
        peak = float(latent.float().abs().amax().item()) if finite else float("inf")
        if not finite or peak > 128.0:
            raise MediaError(
                f"AI restoration batch {index} produced corrupt latent values "
                f"(peak={peak:g}). The batch was stopped before TensorRT decoding."
            )
        del payload, latent
        if latent_frames == 6:
            engine, tile, overlap = TRT_ENGINE_21F, 32, 12
        elif latent_frames == 2:
            engine, tile, overlap = TRT_ENGINE_5F, 64, 24
        else:
            raise MediaError(
                f"TensorRT VAE has no fixed engine for latent temporal size {latent_frames}; "
                "use batch size 5 or 21."
            )
        profiles.append({
            "latent": latent_file,
            "output": latent_file.parent.parent / "tensorrt_decoded" / f"decoded_{index:03d}.pt",
            "engine": engine,
            "tile": tile,
            "overlap": overlap,
        })
    return profiles


def _large_tile_profiles(profiles: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Swap 21-frame batches to the 512 px decoder (FP8 build first) when installed; None when nothing changes."""
    large = next((engine for engine in (TRT_ENGINE_21F_FP8, TRT_ENGINE_21F_LARGE)
                  if engine.exists() and engine.stat().st_size > 1_000_000), None)
    if large is None or not any(profile["engine"] == TRT_ENGINE_21F for profile in profiles):
        return None
    return [{**profile, "engine": large, "tile": 64, "overlap": 16} if profile["engine"] == TRT_ENGINE_21F else profile
            for profile in profiles]


def _stable_decode(
    profiles: list[dict[str, Any]], child_env: dict[str, str], progress_callback: ProgressCallback | None
) -> list[Path]:
    decoded_files: list[Path] = []
    for index, profile in enumerate(profiles, start=1):
        decoded = Path(profile["output"])
        command = [
            str(VENV_PYTHON), str(TRT_RUNNER), str(profile["engine"]), str(profile["latent"]),
            "--tile-latent", str(profile["tile"]), "--overlap-latent", str(profile["overlap"]),
            "--streams", "1", "--output", str(decoded),
        ]
        if progress_callback:
            progress_callback(
                0.78 + 0.12 * (index - 1) / len(profiles),
                f"Stable TensorRT VAE decoding batch {index} of {len(profiles)}",
            )
        result = subprocess.run(
            command, cwd=ROOT, env=child_env, text=True, encoding="utf-8", errors="replace", capture_output=True
        )
        _safe_print(result.stdout, end="")
        if result.returncode:
            raise MediaError(f"TensorRT VAE decode failed:\n{result.stderr[-4000:]}")
        decoded_files.append(decoded)
    return decoded_files


def _optimized_decode(
    profiles: list[dict[str, Any]], manifest_path: Path, child_env: dict[str, str],
    progress_callback: ProgressCallback | None,
) -> list[Path]:
    engines = {str(profile["engine"]) for profile in profiles}
    tiles = {int(profile["tile"]) for profile in profiles}
    overlaps = {int(profile["overlap"]) for profile in profiles}
    if len(engines) != 1 or len(tiles) != 1 or len(overlaps) != 1:
        raise MediaError("Optimized decoder requires one uniform TensorRT temporal profile")
    manifest = {
        "version": 1,
        "engine": next(iter(engines)),
        "tile_latent": next(iter(tiles)),
        "overlap_latent": next(iter(overlaps)),
        "jobs": [{"latent": str(profile["latent"]), "output": str(profile["output"])} for profile in profiles],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if progress_callback:
        progress_callback(0.78, f"Starting optimized TensorRT decoder for {len(profiles)} batches")
    run_persistent_decoder(manifest_path, len(profiles), child_env, progress_callback)
    outputs = [Path(profile["output"]) for profile in profiles]
    missing = [str(path) for path in outputs if not path.exists()]
    if missing:
        raise MediaError("Optimized decoder did not create: " + ", ".join(missing))
    return outputs


def decode_postprocess_and_assemble(
    output: Path,
    source: Path,
    capture_dir: Path,
    settings: Any,
    child_env: dict[str, str],
    progress_callback: ProgressCallback | None,
) -> Path:
    decoded_dir = output.parent / "tensorrt_decoded"
    decoded_dir.mkdir(parents=True, exist_ok=True)
    latent_files = sorted(capture_dir.glob("vae_latent_*.pt"))
    if not latent_files:
        raise MediaError(f"TensorRT render produced no VAE latents in {capture_dir}")
    profiles = _profile_latents(latent_files)
    requested = str(getattr(settings, "decoder_mode", "optimized_fast")).lower()
    requested = requested if requested in {"stable", "optimized", "optimized_fast"} else "optimized_fast"
    record: dict[str, Any] = {
        "version": 1,
        "requested": requested,
        "used": None,
        "fallback_reason": None,
        "source": str(source),
        "output": str(output),
        "settings": asdict(settings),
    }
    record_path = output.parent / "decoder-manifest.json"
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    if requested in {"optimized", "optimized_fast"}:
        try:
            optimized_profiles = _large_tile_profiles(profiles) or profiles
            record["decoder_engine"] = Path(optimized_profiles[0]["engine"]).name
            decoded_files = _optimized_decode(
                optimized_profiles, output.parent / "persistent-decode-manifest.json", child_env, progress_callback
            )
            record["used"] = "optimized-fast" if requested == "optimized_fast" else "optimized"
        except Exception as exc:
            if cancellation_requested():
                raise MediaError("Render cancelled") from exc
            record["fallback_reason"] = str(exc)
            _safe_print(f"Optimized decoder failed; retrying saved latents with Stable decoder: {exc}")
            if progress_callback:
                progress_callback(0.78, "Optimized decoder failed; retrying saved latents with Stable decoder")
            for profile in profiles:
                Path(profile["output"]).unlink(missing_ok=True)
            decoded_files = _stable_decode(profiles, child_env, progress_callback)
            record["used"] = "stable-fallback"
            record["decoder_engine"] = Path(profiles[0]["engine"]).name
    else:
        decoded_files = _stable_decode(profiles, child_env, progress_callback)
        record["used"] = "stable"
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return postprocess_and_assemble(output, source, decoded_files, settings, child_env, progress_callback,
                                    done_message=f"TensorRT render complete · decoder: {record['used']}")


def postprocess_effect_args(settings: Any, source: Path, source_fps: float, target_width: int, target_height: int, face_state: Path) -> list[str]:
    """Effect flags for tools/postprocess_tensor_video.py (also passed to the RTX runner as --post)."""
    color_mode = str(getattr(settings, "color_correction", "none") or "none")
    face_model = str(getattr(settings, "face_model", "none") or "none")
    face_active = face_model in {"codeformer", "gfpgan"} and float(getattr(settings, "face_strength", 0.0)) > 0
    common = [
        "--seed", str(settings.seed),
        "--color-correction", color_mode, "--source", str(source), "--source-fps", f"{source_fps:.9g}",
        "--target-width", str(target_width), "--target-height", str(target_height),
        "--face-model", face_model if face_active else "none", "--face-strength", str(getattr(settings, "face_strength", 0.5)),
        "--face-fidelity", str(getattr(settings, "face_fidelity", 0.7)), "--face-detail", str(getattr(settings, "face_detail", 0.5)),
        "--face-min-size", str(int(getattr(settings, "face_min_size", 64))), "--face-state", str(face_state),
        "--sharpen-strength", str(settings.sharpen_strength if settings.sharpen_enabled else 0.0),
        "--microtexture-strength", str(settings.microtexture_strength if settings.microtexture_enabled else 0.0),
        "--skin-evenness", str(settings.skin_evenness if settings.skin_finishing_enabled else 0.0),
        "--skin-smoothing", str(settings.skin_smoothing if settings.skin_finishing_enabled else 0.0),
        "--skin-redness", str(settings.skin_redness if settings.skin_finishing_enabled else 0.0),
        "--skin-shine", str(settings.skin_shine if settings.skin_finishing_enabled else 0.0),
        "--blemish-mode", settings.blemish_mode if settings.skin_finishing_enabled else "off",
        "--grain-intensity", str(settings.grain_intensity if settings.grain_enabled else 0.0),
        "--grain-saturation", str(settings.grain_saturation),
    ]
    if settings.skin_finishing_enabled and settings.preserve_marks:
        common.append("--preserve-marks")
    return common


def postprocess_and_assemble(
    output: Path, source: Path, decoded_files: list[Path], settings: Any, child_env: dict[str, str],
    progress_callback: ProgressCallback | None, *, seam_mode: str | None = None, done_message: str = "Render complete",
    progress_base: float = 0.90, progress_span: float = 0.06,
) -> Path:
    """Run the optional post stage on decoded batches, then assemble the MP4 (TensorRT path)."""
    decoded_dir = output.parent / "tensorrt_decoded"
    decoded_dir.mkdir(parents=True, exist_ok=True)
    selected_files: list[Path] = []
    color_mode = str(getattr(settings, "color_correction", "none") or "none")
    face_model = str(getattr(settings, "face_model", "none") or "none")
    face_active = face_model in {"codeformer", "gfpgan"} and float(getattr(settings, "face_strength", 0.0)) > 0
    face_state = decoded_dir / "face-track-state.json"
    face_state.unlink(missing_ok=True)
    source_fps = resolve_frame_rate(getattr(settings, "source_fps", 0.0), probe(source).fps)
    target_width, target_height = _unpadded_output_size(source, settings.resolution, settings.max_resolution)
    wants_post = settings.sharpen_enabled or settings.grain_enabled or settings.microtexture_enabled or settings.skin_finishing_enabled or color_mode != "none" or face_active
    if wants_post:
        common = postprocess_effect_args(settings, source, source_fps, target_width, target_height, face_state)
        jobs = [{"input": str(decoded), "output": str(decoded_dir / f"processed_{index:03d}.pt"), "frame_start": (index - 1) * settings.batch_size}
                for index, decoded in enumerate(decoded_files, start=1)]
        run_postprocess_jobs(jobs, common, decoded_dir / "postprocess-jobs.json", child_env, progress_callback,
                             progress_base=progress_base, progress_span=progress_span, label="Post-processing")
        selected_files = [Path(job["output"]) for job in jobs]
    else:
        selected_files = list(decoded_files)

    assemble = [
        str(VENV_PYTHON), str(TRT_ASSEMBLER), *map(str, selected_files), "--output", str(output),
        "--audio", str(source), "--fps", f"{source_fps:.9g}", "--seam-mode", seam_mode or settings.seam_mode, "--seam-frames", str(settings.seam_frames),
        "--target-width", str(target_width), "--target-height", str(target_height),
    ]
    result = subprocess.run(
        assemble, cwd=ROOT, env=child_env, text=True, encoding="utf-8", errors="replace", capture_output=True
    )
    _safe_print(result.stdout, end="")
    if result.returncode:
        raise MediaError(f"TensorRT video assembly failed:\n{result.stderr[-4000:]}")
    if progress_callback:
        progress_callback(1.0, done_message)
    return output
