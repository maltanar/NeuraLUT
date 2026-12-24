#  This file is part of NeuraLUT / ConvLUT reproduction.
#  Licensed under the Apache License 2.0.

"""CLI script to export a trained ConvLUT checkpoint to LONNX and verify numerical equivalence."""

import json
import os
from argparse import ArgumentParser

import numpy as np
import onnx
import torch

import qonnx.core.onnx_exec as oxe
from neuralut.convlut_lonnx import LNN_DOMAIN, export_convlut_lonnx
from neuralut.convlut_models import CONVLUT_CONFIGS, ConvLUTModel


def main() -> None:
    parser = ArgumentParser(description="Export trained ConvLUT checkpoint to LONNX")
    parser.add_argument("--arch", type=str, required=True, choices=list(CONVLUT_CONFIGS.keys()))
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--width-n", type=int, default=16)
    parser.add_argument("--verify-samples", type=int, default=5)
    parser.add_argument("--manifest", type=str, default=None)
    args = parser.parse_args()

    model = ConvLUTModel(args.arch, width_n=args.width_n)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state_dict = ckpt["model_dict"] if "model_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    model.generate_truth_tables(verbose=True)
    model.lut_inference()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    lonnx_model = export_convlut_lonnx(model, output_path=args.output, batch_size=args.batch_size)
    onnx.checker.check_model(lonnx_model.model)

    lut_nodes = [n for n in lonnx_model.graph.node if n.domain == LNN_DOMAIN and n.op_type == "LookupTable"]
    print(f"Exported LONNX to {args.output} ({len(lonnx_model.graph.node)} total nodes, {len(lut_nodes)} LookupTable nodes)")

    max_diff = 0.0
    if args.verify_samples > 0:
        # onnxruntime 1.31 supports up to IR version 13 while onnx 1.23 defaults to 14
        orig_ir = onnx.IR_VERSION
        onnx.IR_VERSION = min(onnx.IR_VERSION, 10)
        try:
            rng = np.random.default_rng(42)
            c_in, h_in, w_in = model.cfg["input_shape"]
            for idx in range(args.verify_samples):
                x_np = rng.standard_normal((args.batch_size, c_in, h_in, w_in)).astype(np.float32)
                with torch.no_grad():
                    pt_out = model(torch.from_numpy(x_np)).numpy()
                ox_out = oxe.execute_onnx(lonnx_model, {"global_in": x_np})["global_out"]
                diff = float(np.max(np.abs(pt_out - ox_out)))
                max_diff = max(max_diff, diff)
                assert np.allclose(pt_out, ox_out, atol=1e-5), f"Mismatch on sample {idx}: max_diff={diff}"
        finally:
            onnx.IR_VERSION = orig_ir
        print(f"Verified {args.verify_samples} samples: max_diff={max_diff}")

    if args.manifest is not None:
        summary = {
            "arch": args.arch,
            "checkpoint": args.checkpoint,
            "lonnx_path": args.output,
            "file_size_kb": round(os.path.getsize(args.output) / 1024.0, 2),
            "total_nodes": len(lonnx_model.graph.node),
            "lookuptable_nodes": len(lut_nodes),
            "verified_samples": args.verify_samples,
            "max_diff": max_diff,
        }
        with open(args.manifest, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved manifest to {args.manifest}")


if __name__ == "__main__":
    main()
