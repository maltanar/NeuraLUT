#  This file is part of NeuraLUT / ConvLUT reproduction.
#  Licensed under the Apache License 2.0.

"""LONNX (QONNX + ``qonnx.custom_op.lnn``) exporter for ConvLUT models."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from onnx import TensorProto, helper

from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import qonnx_make_model

from .convlut import (
    ChannelPartitionedPoolingNeq,
    MaskedNeqBase,
    SparseConv2dNeq,
    SparseLinearNeqV2,
)
from .convlut_models import ConvLUTModel
from .quant import QuantBrevitasActivation

LNN_DOMAIN = "qonnx.custom_op.lnn"
GENERAL_DOMAIN = "qonnx.custom_op.general"


def _extract_input_quant_thresholds(
    input_quant: QuantBrevitasActivation,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold input BatchNorm2d + ScalarBiasScale + QuantHardTanh into MultiThreshold thresholds.

    Returns:
        thresholds: float32 array of shape (C, 2**b_in - 1) in ascending order.
        sign_flip: float32 array of shape (C,) with +1.0 or -1.0 if any BN channel has negative slope.
    """
    scale_t, bits_t = input_quant.get_scale_factor_bits(is_cuda=False)
    scale = float(scale_t.detach().cpu().item())
    bits = int(bits_t.detach().cpu().item())

    bin_space = input_quant.get_bin_state_space(is_cuda=False).detach().cpu().numpy().astype(np.float64)
    # Decision boundaries in pre-quant space between consecutive integer bins q_i and q_i + 1
    midpoints = (bin_space[:-1] + 0.5) * scale  # shape: (2**bits - 1,)

    # Extract affine transform from pre_transforms: [BatchNorm2d, ScalarBiasScale]
    bn = None
    extra_bias = 0.0
    for mod in input_quant.pre_transforms:
        if isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
            bn = mod
        elif hasattr(mod, "bias"):
            extra_bias += float(mod.bias.detach().cpu().reshape(-1)[0].item())

    if bn is not None:
        gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
        beta = bn.bias.detach().cpu().numpy().astype(np.float64)
        mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
        var = bn.running_var.detach().cpu().numpy().astype(np.float64)
        eps = float(bn.eps)
        alpha = gamma / np.sqrt(var + eps)
        offset = beta - alpha * mean + extra_bias
    else:
        raise ValueError("Expected BatchNorm in input_quant.pre_transforms")

    sign_flip = np.where(alpha < 0.0, -1.0, 1.0).astype(np.float32)
    abs_alpha = np.abs(alpha)
    # Prevent division by zero if a channel has zero scale
    abs_alpha = np.where(abs_alpha < 1e-12, 1e-12, abs_alpha)

    # MultiThreshold checks: x_pos >= threshold
    # Original condition: alpha * x + offset >= midpoints
    # With x_pos = sign_flip * x: abs_alpha * x_pos >= midpoints - offset
    thresholds = (midpoints[None, :] - offset[:, None]) / abs_alpha[:, None]
    return thresholds.astype(np.float32), sign_flip


def _get_quant_bin_range(quant: QuantBrevitasActivation) -> Tuple[int, int]:
    """Return (bin_min, bits) for a QuantBrevitasActivation."""
    _, bits_t = quant.get_scale_factor_bits(is_cuda=False)
    bits = int(bits_t.detach().cpu().item())
    bin_space = quant.get_bin_state_space(is_cuda=False)
    bin_min = int(round(float(bin_space.min().item())))
    return bin_min, bits


def _build_layer_lut_tensors(
    layer: MaskedNeqBase,
) -> Tuple[np.ndarray, int, int, int]:
    """Extract unsigned uint8 LUT table and quantization metadata from a MaskedNeqBase layer.

    Returns:
        table_u8: uint8 array of shape (out_features, 2**(fan_in * in_bits))
        in_bin_min: minimum integer bin of layer.input_quant
        in_bits: input bitwidth
        out_bits: output bitwidth
    """
    if not hasattr(layer, "_fast_lut_table"):
        layer.calculate_truth_tables()

    in_bin_min, in_bits = _get_quant_bin_range(layer.input_quant)
    out_bin_min, out_bits = _get_quant_bin_range(layer.output_quant)

    raw_table = layer._fast_lut_table.detach().cpu().numpy().astype(np.int64)
    unsigned_table = raw_table - out_bin_min
    assert unsigned_table.min() >= 0 and unsigned_table.max() < (1 << out_bits), (
        f"Table values out of range [0, {1 << out_bits}): "
        f"[{unsigned_table.min()}, {unsigned_table.max()}]"
    )
    return unsigned_table.astype(np.uint8), in_bin_min, in_bits, out_bits


def _remap_conv_indices_to_im2col(
    imask: np.ndarray,
    in_channels: int,
    kh: int,
    kw: int,
) -> np.ndarray:
    """Convert SparseConv2dNeq imask (c_in, kh, kw) to Im2Col NHWC order (kh, kw, c_in)."""
    hw = kh * kw
    c_in = imask // hw
    rem = imask % hw
    kh_idx = rem // kw
    kw_idx = rem % kw
    return (kh_idx * kw + kw_idx) * in_channels + c_in


def _remap_pool_indices_to_nhwc(
    imask: np.ndarray,
    in_channels: int,
    spatial_size: int,
) -> np.ndarray:
    """Convert ChannelPartitionedPoolingNeq imask (c, h*w) to flattened NHWC order (h*w, c)."""
    c = imask // spatial_size
    s = imask % spatial_size
    return s * in_channels + c


def export_convlut_lonnx(
    model: ConvLUTModel,
    output_path: Optional[str] = None,
    batch_size: int = 1,
    opset_version: int = 17,
) -> ModelWrapper:
    """Export a ConvLUTModel to LONNX (QONNX + ``qonnx.custom_op.lnn::LookupTable``).

    Args:
        model: Trained (or initialized) ConvLUTModel. Truth tables will be generated if needed.
        output_path: Optional file path to save the exported ``.onnx`` model.
        batch_size: Static batch size for the exported ONNX graph input/output.
        opset_version: Standard ONNX opset version (default 17).

    Returns:
        ModelWrapper containing the exported LONNX graph after shape and datatype inference.
    """
    if batch_size != 1:
        raise ValueError(
            f"ConvLUT LONNX export currently requires batch_size=1 (QONNX Im2Col only supports N=1), got {batch_size}"
        )
    was_training = model.training
    model.eval()
    # Ensure truth tables are populated on CPU
    orig_device = next(model.parameters()).device
    if orig_device.type != "cpu":
        model = model.cpu()

    for layer in model.neq_layers:
        if not hasattr(layer, "_fast_lut_table") or layer.neuron_truth_tables is None:
            layer.calculate_truth_tables()

    c_in, h_in, w_in = model.cfg["input_shape"]
    num_classes = int(model.cfg["num_classes"])

    nodes: List[Any] = []
    initializers: List[Any] = []
    value_infos: List[Any] = []
    tensor_datatypes: Dict[str, DataType] = {}

    # 1. Input quantization (BatchNorm2d + ScalarBiasScale + QuantHardTanh -> MultiThreshold)
    layer0 = model.neq_layers[0]
    thresholds, sign_flip = _extract_input_quant_thresholds(layer0.input_quant)
    _, b_in = _get_quant_bin_range(layer0.input_quant)

    curr_float = "global_in"
    if np.any(sign_flip < 0):
        initializers.append(
            helper.make_tensor(
                "input_sign_flip",
                TensorProto.FLOAT,
                [1, c_in, 1, 1],
                sign_flip.tolist(),
            )
        )
        nodes.append(
            helper.make_node(
                "Mul",
                inputs=[curr_float, "input_sign_flip"],
                outputs=["input_pos"],
                name="InputSignFlip",
            )
        )
        curr_float = "input_pos"

    initializers.append(
        helper.make_tensor(
            "input_thresholds",
            TensorProto.FLOAT,
            list(thresholds.shape),
            thresholds.flatten().tolist(),
        )
    )
    nodes.append(
        helper.make_node(
            "MultiThreshold",
            inputs=[curr_float, "input_thresholds"],
            outputs=["input_mt_out"],
            domain=GENERAL_DOMAIN,
            out_dtype=f"UINT{b_in}",
            out_scale=1.0,
            out_bias=0.0,
            name="InputMultiThreshold",
        )
    )
    value_infos.append(helper.make_tensor_value_info("input_mt_out", TensorProto.FLOAT, [batch_size, c_in, h_in, w_in]))
    tensor_datatypes["input_mt_out"] = DataType[f"UINT{b_in}"]

    nodes.append(
        helper.make_node(
            "Cast",
            inputs=["input_mt_out"],
            outputs=["input_u8_nchw"],
            to=TensorProto.UINT8,
            name="InputCastUint8",
        )
    )
    value_infos.append(helper.make_tensor_value_info("input_u8_nchw", TensorProto.UINT8, [batch_size, c_in, h_in, w_in]))
    tensor_datatypes["input_u8_nchw"] = DataType[f"UINT{b_in}"]

    # Transpose NCHW -> NHWC for Im2Col / LookupTable
    nodes.append(
        helper.make_node(
            "Transpose",
            inputs=["input_u8_nchw"],
            outputs=["curr_nhwc"],
            perm=[0, 2, 3, 1],
            name="InputTransposeNHWC",
        )
    )
    value_infos.append(helper.make_tensor_value_info("curr_nhwc", TensorProto.UINT8, [batch_size, h_in, w_in, c_in]))
    tensor_datatypes["curr_nhwc"] = DataType[f"UINT{b_in}"]

    curr_tensor = "curr_nhwc"
    curr_h, curr_w, curr_c = h_in, w_in, c_in
    is_2d = True

    # 2. Iterate through ConvLUT layers
    for idx, layer in enumerate(model.neq_layers):
        lname = f"L{idx:02d}"
        table_u8, in_bin_min, in_bits, out_bits = _build_layer_lut_tensors(layer)
        imask = layer.imask.detach().cpu().numpy().astype(np.int64)

        if isinstance(layer, SparseConv2dNeq):
            kh, kw = layer.kernel_size
            sh, sw = layer.stride
            ph, pw = layer.padding
            out_h = (curr_h + 2 * ph - kh) // sh + 1
            out_w = (curr_w + 2 * pw - kw) // sw + 1

            if kh == 1 and kw == 1 and sh == 1 and sw == 1 and ph == 0 and pw == 0:
                lut_in = curr_tensor
                lut_indices = imask[:, ::-1].copy()
            else:
                im2col_out = f"{lname}_im2col"
                pad_val = int(0 - in_bin_min)
                nodes.append(
                    helper.make_node(
                        "Im2Col",
                        inputs=[curr_tensor],
                        outputs=[im2col_out],
                        domain=GENERAL_DOMAIN,
                        stride=[sh, sw],
                        kernel_size=[kh, kw],
                        pad_amount=[ph, pw, ph, pw],
                        pad_value=pad_val,
                        input_shape=f"(1,{curr_h},{curr_w},{curr_c})",
                        depthwise=0,
                        name=f"{lname}_Im2Col",
                    )
                )
                value_infos.append(
                    helper.make_tensor_value_info(
                        im2col_out, TensorProto.UINT8, [batch_size, out_h, out_w, kh * kw * curr_c]
                    )
                )
                tensor_datatypes[im2col_out] = DataType[f"UINT{in_bits}"]
                lut_in = im2col_out
                lut_indices = _remap_conv_indices_to_im2col(imask, curr_c, kh, kw)[:, ::-1].copy()

            curr_h, curr_w, curr_c = out_h, out_w, layer.out_channels
            out_shape = [batch_size, curr_h, curr_w, curr_c]

        elif isinstance(layer, (ChannelPartitionedPoolingNeq, SparseLinearNeqV2)):
            if is_2d:
                flat_name = f"{lname}_flatten"
                flat_shape_name = f"{lname}_flatten_shape"
                flat_dim = curr_h * curr_w * curr_c
                initializers.append(
                    helper.make_tensor(flat_shape_name, TensorProto.INT64, [2], [batch_size, flat_dim])
                )
                nodes.append(
                    helper.make_node(
                        "Reshape",
                        inputs=[curr_tensor, flat_shape_name],
                        outputs=[flat_name],
                        name=f"{lname}_ReshapeFlat",
                    )
                )
                value_infos.append(helper.make_tensor_value_info(flat_name, TensorProto.UINT8, [batch_size, flat_dim]))
                tensor_datatypes[flat_name] = DataType[f"UINT{in_bits}"]
                lut_in = flat_name
                is_2d = False
            else:
                lut_in = curr_tensor

            if isinstance(layer, ChannelPartitionedPoolingNeq):
                lut_indices = _remap_pool_indices_to_nhwc(imask, layer.in_channels, layer.spatial_size)[:, ::-1].copy()
            else:
                lut_indices = imask[:, ::-1].copy()
            curr_c = layer.out_features
            out_shape = [batch_size, curr_c]
        else:
            raise TypeError(f"Unsupported ConvLUT layer type: {type(layer)}")

        idx_name = f"{lname}_indices"
        tbl_name = f"{lname}_table"
        out_name = f"{lname}_out"

        initializers.append(
            helper.make_tensor(
                idx_name, TensorProto.INT64, list(lut_indices.shape), lut_indices.flatten().tolist()
            )
        )
        initializers.append(
            helper.make_tensor(
                tbl_name, TensorProto.UINT8, list(table_u8.shape), table_u8.flatten().tolist()
            )
        )
        nodes.append(
            helper.make_node(
                "LookupTable",
                inputs=[lut_in, idx_name, tbl_name],
                outputs=[out_name],
                domain=LNN_DOMAIN,
                input_bits=in_bits,
                out_bits=out_bits,
                name=f"{lname}_LookupTable",
            )
        )
        value_infos.append(helper.make_tensor_value_info(out_name, TensorProto.UINT8, out_shape))
        tensor_datatypes[out_name] = DataType[f"UINT{out_bits}"]
        curr_tensor = out_name

    # 3. GroupSum head (supports both 2D FC tail [1, C*G] and 4D spatial conv head [1, H, W, C*G])
    assert curr_c % num_classes == 0, f"Final features ({curr_c}) must be divisible by num_classes ({num_classes})"
    group_size = curr_c // num_classes
    tau = float(model.group_sum.tau)

    nodes.append(
        helper.make_node(
            "Cast",
            inputs=[curr_tensor],
            outputs=["groupsum_float"],
            to=TensorProto.FLOAT,
            name="GroupSumCastFloat",
        )
    )
    if is_2d:
        spatial_n = curr_h * curr_w
        value_infos.append(
            helper.make_tensor_value_info("groupsum_float", TensorProto.FLOAT, [batch_size, curr_h, curr_w, curr_c])
        )
        initializers.append(
            helper.make_tensor(
                "groupsum_shape", TensorProto.INT64, [4], [batch_size, spatial_n, num_classes, group_size]
            )
        )
        nodes.append(
            helper.make_node(
                "Reshape",
                inputs=["groupsum_float", "groupsum_shape"],
                outputs=["groupsum_grouped"],
                name="GroupSumReshape",
            )
        )
        value_infos.append(
            helper.make_tensor_value_info(
                "groupsum_grouped", TensorProto.FLOAT, [batch_size, spatial_n, num_classes, group_size]
            )
        )
        initializers.append(helper.make_tensor("groupsum_axes", TensorProto.INT64, [2], [1, 3]))
    else:
        value_infos.append(helper.make_tensor_value_info("groupsum_float", TensorProto.FLOAT, [batch_size, curr_c]))
        initializers.append(
            helper.make_tensor("groupsum_shape", TensorProto.INT64, [3], [batch_size, num_classes, group_size])
        )
        nodes.append(
            helper.make_node(
                "Reshape",
                inputs=["groupsum_float", "groupsum_shape"],
                outputs=["groupsum_grouped"],
                name="GroupSumReshape",
            )
        )
        value_infos.append(
            helper.make_tensor_value_info("groupsum_grouped", TensorProto.FLOAT, [batch_size, num_classes, group_size])
        )
        initializers.append(helper.make_tensor("groupsum_axes", TensorProto.INT64, [1], [-1]))

    sum_out = "groupsum_sum" if tau != 1.0 else "global_out"
    nodes.append(
        helper.make_node(
            "ReduceSum",
            inputs=["groupsum_grouped", "groupsum_axes"],
            outputs=[sum_out],
            keepdims=0,
            name="GroupSumReduceSum",
        )
    )

    if tau != 1.0:
        value_infos.append(helper.make_tensor_value_info(sum_out, TensorProto.FLOAT, [batch_size, num_classes]))
        initializers.append(helper.make_tensor("groupsum_inv_tau", TensorProto.FLOAT, [1], [1.0 / tau]))
        nodes.append(
            helper.make_node(
                "Mul",
                inputs=[sum_out, "groupsum_inv_tau"],
                outputs=["global_out"],
                name="GroupSumScale",
            )
        )

    graph_in = helper.make_tensor_value_info("global_in", TensorProto.FLOAT, [batch_size, c_in, h_in, w_in])
    graph_out = helper.make_tensor_value_info("global_out", TensorProto.FLOAT, [batch_size, num_classes])

    graph = helper.make_graph(
        nodes=nodes,
        name=f"ConvLUT_{model.arch_name.replace('-', '_')}_LONNX",
        inputs=[graph_in],
        outputs=[graph_out],
        initializer=initializers,
        value_info=value_infos,
    )

    onnx_model = qonnx_make_model(
        graph,
        producer_name="neuralut-convlut-lonnx",
        opset_imports=[
            helper.make_opsetid("", opset_version),
            helper.make_opsetid(GENERAL_DOMAIN, 1),
            helper.make_opsetid(LNN_DOMAIN, 3),
        ],
    )
    onnx_model.ir_version = min(onnx_model.ir_version, 10)

    qonnx_model = ModelWrapper(onnx_model)
    for t_name, dt in tensor_datatypes.items():
        qonnx_model.set_tensor_datatype(t_name, dt)

    qonnx_model = qonnx_model.transform(InferShapes())
    qonnx_model = qonnx_model.transform(InferDataTypes())

    if output_path is not None:
        qonnx_model.save(output_path)

    model.train(was_training)
    return qonnx_model
