"""Insert FP8 (E4M3) Q/DQ nodes into an exported SeedVR2 VAE decoder or encoder ONNX graph.

TensorRT then runs those convolutions on FP8 tensor cores (RTX 40/50 series), about 30% faster than the FP16
engine (decoder ~49 dB PSNR vs FP16; encoder round trip 37.1 vs 37.3 dB). Activations use one scale per tensor
from a calibrated table (`vae_decoder_fp8_amax.json` / `vae_encoder_fp8_amax.json`, already including 4x
headroom); weights use one scale per output channel, computed from the ONNX initializers. Convs missing from
the table (conv_in, conv_out) stay FP16.

ModelOpt's ONNX PTQ would calibrate through ONNX Runtime, which keeps every intermediate tensor of the 512 px
graph and runs out of VRAM, so the tables were measured with PyTorch forward hooks on real data instead
(decoder: latent tiles; encoder: 21-frame 512 px tiles of upscaled frames in [-1, 1]).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

FP8_MAX = 448.0  # largest finite E4M3 value
DEFAULT_TABLE = Path(__file__).resolve().with_name("vae_decoder_fp8_amax.json")


def module_key(node_name: str) -> str:
    """'/decoder/up_blocks.3/resnets.0/conv1/Conv' -> 'decoder.up_blocks.3.resnets.0.conv1'."""
    return node_name.strip("/").rsplit("/", 1)[0].replace("/", ".")


def quantize(source: Path, output: Path, table: Path) -> int:
    activation_amax: dict[str, float] = json.loads(table.read_text(encoding="utf-8"))["activation_amax"]
    model = onnx.load(str(source))
    graph = model.graph
    initializers = {init.name: init for init in graph.initializer}
    nodes = []
    quantized = 0
    for node in graph.node:
        key = module_key(node.name) if node.op_type == "Conv" else ""
        if key in activation_amax and node.input[1] in initializers:
            tag = key.replace(".", "_")
            weight = numpy_helper.to_array(initializers[node.input[1]]).astype(np.float32)
            weight_scale = np.maximum(np.abs(weight).reshape(weight.shape[0], -1).max(axis=1), 1e-8) / FP8_MAX
            input_scale = max(float(activation_amax[key]), 1e-6) / FP8_MAX
            channels = int(weight.shape[0])
            graph.initializer.extend([
                numpy_helper.from_array(np.array(input_scale, np.float16), f"{tag}_sx"),
                helper.make_tensor(f"{tag}_zx", TensorProto.FLOAT8E4M3FN, [], [0]),
                numpy_helper.from_array(weight_scale.astype(np.float16), f"{tag}_sw"),
                helper.make_tensor(f"{tag}_zw", TensorProto.FLOAT8E4M3FN, [channels], [0] * channels),
            ])
            nodes += [
                helper.make_node("QuantizeLinear", [node.input[0], f"{tag}_sx", f"{tag}_zx"], [f"{tag}_xq"], name=f"{tag}_qx"),
                helper.make_node("DequantizeLinear", [f"{tag}_xq", f"{tag}_sx", f"{tag}_zx"], [f"{tag}_xd"], name=f"{tag}_dqx"),
                helper.make_node("QuantizeLinear", [node.input[1], f"{tag}_sw", f"{tag}_zw"], [f"{tag}_wq"], name=f"{tag}_qw", axis=0),
                helper.make_node("DequantizeLinear", [f"{tag}_wq", f"{tag}_sw", f"{tag}_zw"], [f"{tag}_wd"], name=f"{tag}_dqw", axis=0),
            ]
            node.input[0], node.input[1] = f"{tag}_xd", f"{tag}_wd"
            quantized += 1
        nodes.append(node)
    if quantized == 0:
        raise RuntimeError(f"No Conv node of {source} matched the FP8 calibration table {table}")
    del graph.node[:]
    graph.node.extend(nodes)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output), save_as_external_data=True, all_tensors_to_one_file=True, location=output.name + ".data")
    return quantized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path, help="FP16 ONNX from export_vae_decoder.py / export_vae_encoder.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    args = parser.parse_args()
    count = quantize(args.onnx, args.output, args.table)
    print(f"FP8 Q/DQ inserted for {count} convolutions -> {args.output}")


if __name__ == "__main__":
    main()
