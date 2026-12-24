from __future__ import annotations

import argparse
from pathlib import Path

import torch

try:
    from ml.damage_model import build_model
except ModuleNotFoundError:  # Allows `python ml/export_onnx.py` from repo root.
    from damage_model import build_model


DEFAULT_ONNX_PATH = Path(__file__).resolve().parents[1] / "weights" / "damage_unet.onnx"


def export_to_onnx(
    output_path: str | Path = DEFAULT_ONNX_PATH,
    checkpoint_path: str | Path | None = None,
    height: int = 256,
    width: int = 256,
    opset: int = 17,
    seed: int = 42,
) -> Path:
    """Export the Siamese U-Net to ONNX.

    If no checkpoint is provided, exports deterministic seeded (untrained) weights so
    the pipeline is runnable end-to-end without external assets. The exported model is
    an architecture demo only and is NOT trained or validated for damage detection.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = build_model(num_classes=5, base=32, seed=seed)
    if checkpoint_path:
        checkpoint_path = Path(checkpoint_path)
        state = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
    model.eval()

    pre = torch.randn(1, 3, height, width, dtype=torch.float32)
    post = torch.randn(1, 3, height, width, dtype=torch.float32)

    torch.onnx.export(
        model,
        (pre, post),
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["pre_image", "post_image"],
        output_names=["damage_logits"],
        dynamic_axes={
            "pre_image": {0: "batch", 2: "height", 3: "width"},
            "post_image": {0: "batch", 2: "height", 3: "width"},
            "damage_logits": {0: "batch", 2: "height", 3: "width"},
        },
        dynamo=False,
    )
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Siamese damage U-Net to ONNX.")
    parser.add_argument("--output", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional PyTorch checkpoint (.pt/.pth).")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = export_to_onnx(
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        height=args.height,
        width=args.width,
        opset=args.opset,
        seed=args.seed,
    )
    print(f"Exported ONNX model to: {out}")


if __name__ == "__main__":
    main()
