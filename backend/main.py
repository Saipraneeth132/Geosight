from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.inference import DamageONNXInference
from backend.spectral import analyze_spectral_pair
from ml.export_onnx import export_to_onnx

ROOT_DIR = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT_DIR / "samples"
WEIGHTS_DIR = ROOT_DIR / "weights"
DEFAULT_MODEL_PATH = WEIGHTS_DIR / "damage_unet.onnx"
EVAL_METRICS_PATH = ROOT_DIR / "eval" / "test_metrics.json"

app = FastAPI(title="GeoSight API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_damage_engine: DamageONNXInference | None = None


def _is_trained() -> bool:
    """Return True only when real trained weights + held-out eval metrics exist.

    Gate requires both:
      - weights/damage_unet.onnx (trained checkpoint exported to ONNX)
      - eval/test_metrics.json with is_smoke == False (held-out evaluation)
    """
    if not DEFAULT_MODEL_PATH.exists():
        return False
    if not EVAL_METRICS_PATH.exists():
        return False
    try:
        metrics = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return False
    return metrics.get("is_smoke") is False


def get_damage_engine() -> DamageONNXInference:
    global _damage_engine
    if _damage_engine is None:
        if not DEFAULT_MODEL_PATH.exists():
            export_to_onnx(DEFAULT_MODEL_PATH)
        _damage_engine = DamageONNXInference(DEFAULT_MODEL_PATH)
    return _damage_engine


def _safe_sample_path(filename: str) -> Path:
    # Prevent path traversal; only allow files directly in samples/.
    name = Path(filename).name
    path = (SAMPLES_DIR / name).resolve()
    if path.parent != SAMPLES_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid sample path.")
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail=f"Sample not found: {name}")
    return path


def _list_sample_pairs() -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    if not SAMPLES_DIR.exists():
        return pairs
    for pre in sorted(SAMPLES_DIR.glob("*_pre.tif")):
        suffix = pre.name[: -len("_pre.tif")]
        post = pre.with_name(f"{suffix}_post.tif")
        if post.exists():
            pairs.append(
                {
                    "id": suffix,
                    "pre": pre.name,
                    "post": post.name,
                }
            )
    # Fallback for non-standard naming: expose any .tif pair-like hint.
    return pairs


def _has_upload(upload: UploadFile | None) -> bool:
    """Return True when a real file upload was provided (not an empty form field)."""
    return bool(upload is not None and upload.filename)


def _resolve_inputs(
    pre_file: UploadFile | None,
    post_file: UploadFile | None,
    sample_id: Optional[str],
    pre_sample: Optional[str],
    post_sample: Optional[str],
) -> tuple[Path, Path, tempfile.TemporaryDirectory | None]:
    # Option 1: explicit sample names
    if pre_sample and post_sample:
        return _safe_sample_path(pre_sample), _safe_sample_path(post_sample), None

    # Option 2: sample_id like "sentinel" -> sentinel_pre.tif / sentinel_post.tif
    if sample_id:
        pre = _safe_sample_path(f"{sample_id}_pre.tif")
        post = _safe_sample_path(f"{sample_id}_post.tif")
        return pre, post, None

    # Option 3: uploaded files
    if not (_has_upload(pre_file) and _has_upload(post_file)):
        raise HTTPException(
            status_code=400,
            detail="Provide either sample_id/pre_sample+post_sample or both pre_file and post_file uploads.",
        )

    assert pre_file is not None and post_file is not None
    tmpdir = tempfile.TemporaryDirectory()
    tmp_path = Path(tmpdir.name)
    pre_path = tmp_path / Path(pre_file.filename or "pre.tif").name
    post_path = tmp_path / Path(post_file.filename or "post.tif").name
    with pre_path.open("wb") as f:
        shutil.copyfileobj(pre_file.file, f)
    with post_path.open("wb") as f:
        shutil.copyfileobj(post_file.file, f)
    return pre_path, post_path, tmpdir


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/samples")
def list_samples() -> dict[str, object]:
    return {
        "samples_dir": str(SAMPLES_DIR),
        "pairs": _list_sample_pairs(),
    }


@app.post("/api/analyze/spectral")
async def analyze_spectral(
    pre_file: UploadFile | None = File(default=None),
    post_file: UploadFile | None = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    pre_sample: Optional[str] = Form(default=None),
    post_sample: Optional[str] = Form(default=None),
) -> dict[str, object]:
    pre_path, post_path, tmpdir = _resolve_inputs(pre_file, post_file, sample_id, pre_sample, post_sample)
    try:
        result = analyze_spectral_pair(pre_path, post_path)
        # Remove numpy arrays from API response.
        result.pop("arrays", None)
        return {"status": "ok", "analysis": "spectral", "result": result}
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()


@app.post("/api/analyze/damage")
async def analyze_damage(
    pre_file: UploadFile | None = File(default=None),
    post_file: UploadFile | None = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    pre_sample: Optional[str] = Form(default=None),
    post_sample: Optional[str] = Form(default=None),
) -> dict[str, object]:
    pre_path, post_path, tmpdir = _resolve_inputs(pre_file, post_file, sample_id, pre_sample, post_sample)
    try:
        engine = get_damage_engine()
        result = engine.predict(pre_path, post_path)
        # Remove raw numpy mask from API response.
        result.pop("mask", None)
        if _is_trained():
            result["model_status"] = "trained"
            result["is_trained"] = True
            result["model_note"] = (
                "weights/damage_unet.onnx exported from trained checkpoint; "
                "held-out evaluation metrics in eval/test_metrics.json"
            )
        else:
            result["model_status"] = "untrained_architecture_demo"
            result["is_trained"] = False
            result["model_note"] = (
                "weights/damage_unet.onnx contains deterministic seeded (untrained) weights; "
                "outputs are placeholder inference, not trained damage detection"
            )
        return {"status": "ok", "analysis": "damage", "result": result}
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()
