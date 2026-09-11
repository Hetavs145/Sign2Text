#!/usr/bin/env python3
"""
Exports best_model.pth to ONNX for the browser (web/public/asl_model.onnx),
so the web app can run real inference client-side via onnxruntime-web.

Important: use the legacy (non-dynamo) exporter at a conservative opset.
The default dynamo-based exporter in newer PyTorch versions produces graphs
that onnxruntime-web's WASM backend cannot always execute (it aborts with a
raw numeric WASM trap rather than a catchable error) even though the same
file loads fine in onnxruntime (Python) or onnxruntime-node - opset 12 with
dynamo=False is the well-tested, broadly-compatible combination.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.model import create_model

HERE = Path(__file__).parent
CHECKPOINT = HERE / "best_model.pth"
OUTPUT = HERE.parent / "web" / "public" / "asl_model.onnx"


def main():
    model = create_model(num_classes=29, model_name="mobilenet_v2", pretrained=False)
    state_dict = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    dummy = torch.randn(1, 3, 64, 64)
    torch.onnx.export(
        model,
        dummy,
        str(OUTPUT),
        input_names=["input"],
        output_names=["output"],
        opset_version=12,
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        dynamo=False,
    )
    print(f"Exported to {OUTPUT}")


if __name__ == "__main__":
    main()
