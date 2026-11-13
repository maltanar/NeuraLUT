#  This file is part of NeuraLUT / ConvLUT reproduction.
#  Licensed under the Apache License 2.0.

import os
import json
from argparse import ArgumentParser
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from neuralut.convlut import (
    ChannelPartitionedPoolingNeq,
    MaskedNeqBase,
    SparseConv2dNeq,
    SparseLinearNeqV2,
)
from neuralut.convlut_models import CONVLUT_CONFIGS, ConvLUTModel
from neuralut.verilog import (
    generate_logicnets_verilog,
    generate_lut_verilog,
    generate_neuron_connection_verilog,
    generate_register_verilog,
    layer_connection_verilog,
)


def _build_layer_rom_helpers(layer: MaskedNeqBase, is_cuda: bool = False):
    """Precomputes binary string tables once per layer to avoid millions of redundant Brevitas calls."""
    _, input_bitwidth = layer.input_quant.get_scale_factor_bits(is_cuda)
    _, output_bitwidth = layer.output_quant.get_scale_factor_bits(is_cuda)
    input_bitwidth, output_bitwidth = int(input_bitwidth), int(output_bitwidth)

    in_space = layer.input_quant.get_bin_state_space(is_cuda).cpu().tolist()
    out_space = layer.output_quant.get_bin_state_space(is_cuda).cpu().tolist()
    in_bin_map = {int(round(v)): layer.input_quant.get_bin_str_from_int(int(round(v)), is_cuda=is_cuda) for v in in_space}
    out_bin_map = {int(round(v)): layer.output_quant.get_bin_str_from_int(int(round(v)), is_cuda=is_cuda) for v in out_space}

    _, input_perm_matrix, _, _ = layer.neuron_truth_tables[0]
    perm_list = input_perm_matrix.cpu().tolist()
    cat_input_bitwidth = layer.fan_in * input_bitwidth
    entry_prefixes = [
        f"\t\t\t{cat_input_bitwidth}'b" + "".join(in_bin_map[int(round(v))] for v in row) + f": M1r = {output_bitwidth}'b"
        for row in perm_list
    ]
    return input_bitwidth, output_bitwidth, cat_input_bitwidth, in_bin_map, out_bin_map, entry_prefixes


def _gen_neuron_rom_verilog_fast(
    module_name: str,
    cat_input_bitwidth: int,
    output_bitwidth: int,
    entry_prefixes: List[str],
    out_bin_map: dict,
    bin_output_states: torch.Tensor,
) -> str:
    out_list = bin_output_states.cpu().tolist()
    lut_lines = [
        f"{prefix}{out_bin_map[int(round(val))]};"
        for prefix, val in zip(entry_prefixes, out_list)
    ]
    return generate_lut_verilog(
        module_name,
        cat_input_bitwidth,
        output_bitwidth,
        "\n".join(lut_lines) + "\n",
    )


def _gen_conv_layer_verilog(
    layer: SparseConv2dNeq,
    module_prefix: str,
    directory: str,
    in_h: int,
    in_w: int,
    is_cuda: bool = False,
) -> Tuple[int, int, int, int]:
    """Generates fully-unrolled Verilog for a SparseConv2dNeq layer in a single `{module_prefix}.v` file."""
    (
        input_bitwidth,
        output_bitwidth,
        cat_input_bitwidth,
        in_bin_map,
        out_bin_map,
        entry_prefixes,
    ) = _build_layer_rom_helpers(layer, is_cuda=is_cuda)

    in_c = layer.in_channels
    out_c = layer.out_channels
    kh, kw = layer.kernel_size
    sh, sw = layer.stride
    ph, pw = layer.padding
    out_h = (in_h + 2 * ph - kh) // sh + 1
    out_w = (in_w + 2 * pw - kw) // sw + 1

    total_input_bits = in_c * in_h * in_w * input_bitwidth
    total_output_bits = out_c * out_h * out_w * output_bitwidth

    rom_blocks = []
    for c_out in range(out_c):
        rom_name = f"{module_prefix}_N{c_out}"
        _, _, _, bin_output_states = layer.neuron_truth_tables[c_out]
        rom_blocks.append(
            _gen_neuron_rom_verilog_fast(
                rom_name,
                cat_input_bitwidth,
                output_bitwidth,
                entry_prefixes,
                out_bin_map,
                bin_output_states,
            )
        )

    zero_bin_val = int(round(layer.input_quant.get_bin_state_space(is_cuda)[0].item()))
    zero_bin_str = f"{input_bitwidth}'b" + in_bin_map[zero_bin_val]

    lines = rom_blocks + [
        f"module {module_prefix} (input [{total_input_bits-1}:0] M0, output [{total_output_bits-1}:0] M1);\n"
    ]
    fanin_bits = layer.fan_in * input_bitwidth

    for c_out in range(out_c):
        rom_name = f"{module_prefix}_N{c_out}"
        indices = layer.neuron_truth_tables[c_out][0].cpu().tolist()
        for oh in range(out_h):
            for ow in range(out_w):
                out_elem_idx = (c_out * out_h + oh) * out_w + ow
                out_lsb = out_elem_idx * output_bitwidth
                out_msb = out_lsb + output_bitwidth - 1

                wire_parts = []
                for patch_idx in indices:
                    c_in = patch_idx // (kh * kw)
                    rem = patch_idx % (kh * kw)
                    kh_idx = rem // kw
                    kw_idx = rem % kw
                    ih = oh * sh - ph + kh_idx
                    iw = ow * sw - pw + kw_idx
                    if 0 <= ih < in_h and 0 <= iw < in_w:
                        in_elem_idx = (c_in * in_h + ih) * in_w + iw
                        in_lsb = in_elem_idx * input_bitwidth
                        in_msb = in_lsb + input_bitwidth - 1
                        wire_parts.append(f"M0[{in_msb}:{in_lsb}]")
                    else:
                        wire_parts.append(zero_bin_str)

                wire_name = f"{rom_name}_w_{oh}_{ow}"
                concat_str = ", ".join(wire_parts)
                lines.append(f"wire [{fanin_bits-1}:0] {wire_name} = {{{concat_str}}};")
                lines.append(f"{rom_name} {rom_name}_inst_{oh}_{ow} (.M0({wire_name}), .M1(M1[{out_msb}:{out_lsb}]));")

    lines.append("endmodule\n")
    with open(os.path.join(directory, f"{module_prefix}.v"), "w") as f:
        f.write("\n".join(lines))

    return total_input_bits, total_output_bits, out_h, out_w


def _gen_fc_layer_verilog(
    layer: MaskedNeqBase,
    module_prefix: str,
    directory: str,
    is_cuda: bool = False,
) -> Tuple[int, int]:
    (
        input_bitwidth,
        output_bitwidth,
        cat_input_bitwidth,
        _,
        out_bin_map,
        entry_prefixes,
    ) = _build_layer_rom_helpers(layer, is_cuda=is_cuda)
    total_input_bits = layer.in_features * input_bitwidth
    total_output_bits = layer.out_features * output_bitwidth

    rom_blocks = []
    inst_lines = [
        f"module {module_prefix} (input [{total_input_bits-1}:0] M0, output [{total_output_bits-1}:0] M1);\n"
    ]
    output_offset = 0
    for index in range(layer.out_features):
        module_name = f"{module_prefix}_N{index}"
        indices_t, _, _, bin_output_states = layer.neuron_truth_tables[index]
        indices = indices_t.cpu().tolist()
        rom_blocks.append(
            _gen_neuron_rom_verilog_fast(
                module_name,
                cat_input_bitwidth,
                output_bitwidth,
                entry_prefixes,
                out_bin_map,
                bin_output_states,
            )
        )

        conn_str = generate_neuron_connection_verilog(indices, input_bitwidth)
        wire_name = f"{module_name}_wire"
        inst_lines.append(f"wire [{len(indices)*input_bitwidth-1}:0] {wire_name} = {{{conn_str}}};")
        inst_lines.append(
            f"{module_name} {module_name}_inst (.M0({wire_name}), .M1(M1[{output_offset+output_bitwidth-1}:{output_offset}]));\n"
        )
        output_offset += output_bitwidth

    inst_lines.append("endmodule\n")
    with open(os.path.join(directory, f"{module_prefix}.v"), "w") as f:
        f.write("\n".join(rom_blocks + inst_lines))
    return total_input_bits, total_output_bits


def _gen_groupsum_verilog(
    module_prefix: str,
    directory: str,
    num_inputs: int,
    input_bitwidth: int,
    num_classes: int,
) -> Tuple[int, int, int]:
    """Generates adder-tree GroupSum Verilog module summing `num_inputs // num_classes` unsigned values per class."""
    import math
    group_size = num_inputs // num_classes
    extra_bits = int(math.ceil(math.log2(max(2, group_size))))
    out_elem_bits = input_bitwidth + extra_bits
    total_in_bits = num_inputs * input_bitwidth
    total_out_bits = num_classes * out_elem_bits

    lines = [
        f"module {module_prefix} (input [{total_in_bits-1}:0] M0, output [{total_out_bits-1}:0] M1);\n"
    ]
    for c in range(num_classes):
        terms = []
        for k in range(group_size):
            idx = c * group_size + k
            lsb = idx * input_bitwidth
            msb = lsb + input_bitwidth - 1
            terms.append(f"M0[{msb}:{lsb}]")
        out_lsb = c * out_elem_bits
        out_msb = out_lsb + out_elem_bits - 1
        sum_expr = " + ".join(terms)
        lines.append(f"assign M1[{out_msb}:{out_lsb}] = {sum_expr};")
    lines.append("endmodule\n")

    with open(os.path.join(directory, f"{module_prefix}.v"), "w") as f:
        f.write("\n".join(lines))
    return total_in_bits, total_out_bits, out_elem_bits


def export_convlut_verilog(
    model: ConvLUTModel,
    output_dir: str,
    top_name: str = "convlut_top",
    pipeline_mode: str = "full",  # "full" (register every layer) or "minimal" (input/output registers only, 2-3 cycles)
) -> dict:
    """Exports a trained ConvLUTModel to synthesizable Verilog + Vivado OOC TCL script."""
    os.makedirs(output_dir, exist_ok=True)
    is_cuda = next(model.parameters()).is_cuda
    if model.neq_layers[0].neuron_truth_tables is None:
        model.generate_truth_tables(verbose=True)

    _, cur_h, cur_w = model.cfg["input_shape"]
    num_layers = len(model.neq_layers)
    module_contents = ""
    first_in_bits = None

    for i, layer in enumerate(model.neq_layers):
        prefix = f"layer{i}"
        if isinstance(layer, SparseConv2dNeq):
            in_bits, out_bits, cur_h, cur_w = _gen_conv_layer_verilog(
                layer, prefix, output_dir, cur_h, cur_w, is_cuda=is_cuda
            )
        else:
            in_bits, out_bits = _gen_fc_layer_verilog(
                layer, prefix, output_dir, is_cuda=is_cuda
            )
        if i == 0:
            first_in_bits = in_bits

        if pipeline_mode == "full":
            add_reg = True
        else:
            # Minimal pipelining: 2 cycles (input reg at layer 0 + output reg after GroupSum) for all models except DS-CNN-D (3 cycles)
            add_reg = (i == 0) or (model.arch_name == "DS-CNN-D" and i == num_layers // 2)

        module_contents += layer_connection_verilog(
            prefix,
            input_string=f"M{i}",
            input_bits=in_bits,
            output_string=f"M{i+1}",
            output_bits=out_bits,
            output_wire=True,
            register=add_reg,
        )

    # Final GroupSum + output register
    last_layer = model.neq_layers[-1]
    _, last_out_bw = last_layer.output_quant.get_scale_factor_bits(is_cuda)
    gs_prefix = f"layer{num_layers}_groupsum"
    gs_in_bits, gs_out_bits, _ = _gen_groupsum_verilog(
        gs_prefix,
        output_dir,
        num_inputs=last_layer.out_features,
        input_bitwidth=int(last_out_bw),
        num_classes=model.cfg["num_classes"],
    )
    module_contents += layer_connection_verilog(
        gs_prefix,
        input_string=f"M{num_layers}",
        input_bits=gs_in_bits,
        output_string=f"M{num_layers+1}_unreg",
        output_bits=gs_out_bits,
        output_wire=True,
        register=(pipeline_mode == "full"),
    )
    module_contents += (
        f"myreg #(.DataWidth({gs_out_bits})) out_reg "
        f"(.data_in(M{num_layers+1}_unreg), .clk(clk), .rst(rst), .data_out(M{num_layers+1}));\n"
    )

    top_v = generate_logicnets_verilog(
        module_name=top_name,
        input_name="M0",
        input_bits=first_in_bits,
        output_name=f"M{num_layers+1}",
        output_bits=gs_out_bits,
        module_contents=module_contents,
    )
    with open(os.path.join(output_dir, "myreg.v"), "w") as f:
        f.write(generate_register_verilog())
    with open(os.path.join(output_dir, f"{top_name}.v"), "w") as f:
        f.write(top_v)

    # Target FPGA part per Table 3, 4, 5
    if model.arch_name in ("CNN-M", "CNN-L", "DS-CNN-D"):
        fpga_part = "xcvu440-flga2892-2-i"
    else:
        fpga_part = "xcvu9p-flgb2104-2-i"

    # Target clock period (ns) matching Tables 3, 4, 5 operating points
    clk_targets = {
        "CNN-S": (4.5, 2.9),
        "CNN-M": (9.5, 5.8),
        "CNN-L": (15.5, 12.5),
        "DS-CNN-A": (4.5, 2.0),
        "DS-CNN-B": (5.5, 2.8),
        "DS-CNN-C": (3.2, 2.1),
        "DS-CNN-D": (7.5, 3.8),
    }
    min_clk, full_clk = clk_targets.get(model.arch_name, (5.0, 3.0))
    clk_period_ns = full_clk if pipeline_mode == "full" else min_clk
    num_cycles = (num_layers + 1) if pipeline_mode == "full" else (3 if model.arch_name == "DS-CNN-D" else 2)

    # Write standalone Vivado OOC synthesis + PnR script (Section 4.0.3: PerformanceOptimized, Out-Of-Context)
    xdc_path = os.path.join(output_dir, "ooc_clock.xdc")
    with open(xdc_path, "w") as f:
        f.write(f"create_clock -period {clk_period_ns:.3f} -name clk [get_ports clk]\n")

    tcl_path = os.path.join(output_dir, "run_vivado_ooc.tcl")
    tcl_script = f"""\
# Vivado Out-Of-Context Synthesis & Implementation for ConvLUT ({model.arch_name}, {pipeline_mode})
set top_module "{top_name}"
set part_name "{fpga_part}"
set clk_period {clk_period_ns:.3f}

read_verilog [glob ./layer*.v ./myreg.v ./${{top_module}}.v]
read_xdc ./ooc_clock.xdc

synth_design -top $top_module -part $part_name -mode out_of_context -directive PerformanceOptimized
report_utilization -file utilization_synth.rpt
report_timing_summary -file timing_synth.rpt

opt_design -directive Explore
place_design -directive ExtraNetDelay_high
phys_opt_design -directive AggressiveExplore
route_design -directive NoTimingRelaxation

report_utilization -file utilization_impl.rpt
report_utilization -hierarchical -file utilization_hier_impl.rpt
report_timing_summary -file timing_impl.rpt

set wns "N/A"
catch {{set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]}}

set fp [open "vivado_summary.txt" w]
puts $fp "ARCH={model.arch_name}"
puts $fp "PIPELINE={pipeline_mode}"
puts $fp "CYCLES={num_cycles}"
puts $fp "PART=$part_name"
puts $fp "CLK_PERIOD_NS=$clk_period"
puts $fp "WNS=$wns"
close $fp
exit
"""
    with open(tcl_path, "w") as f:
        f.write(tcl_script)

    return {
        "arch": model.arch_name,
        "pipeline_mode": pipeline_mode,
        "num_cycles": num_cycles,
        "fpga_part": fpga_part,
        "clk_period_ns": clk_period_ns,
        "output_dir": output_dir,
        "tcl_path": tcl_path,
    }


def main() -> None:
    parser = ArgumentParser(description="Export trained ConvLUT checkpoint to Verilog and Vivado OOC TCL")
    parser.add_argument("--arch", type=str, required=True, choices=list(CONVLUT_CONFIGS.keys()))
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="/cluster/work/yamanu/project-odin-sparse/convlut-data")
    parser.add_argument("--pipeline-mode", type=str, default="both", choices=["minimal", "full", "both"])
    parser.add_argument("--width-n", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvLUTModel(args.arch, width_n=args.width_n).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_dict"])
    model.eval()
    model.generate_truth_tables(verbose=True)

    summary_path = os.path.join(args.output_dir, "summary.json")
    if not os.path.exists(summary_path) and os.path.exists(args.data_dir):
        from torch.utils.data import DataLoader
        from neuralut.convlut_datasets import get_cifar10_datasets, get_kws_datasets, get_vww_datasets

        ds_name = model.cfg["dataset"]
        if ds_name == "cifar10":
            ds_dict = get_cifar10_datasets(args.data_dir)
        elif ds_name == "kws":
            ds_dict = get_kws_datasets(args.data_dir)
        else:
            ds_dict = get_vww_datasets(args.data_dir)
        test_loader = DataLoader(ds_dict["test"], batch_size=256, shuffle=False, num_workers=2)

        def _eval_acc(m: ConvLUTModel) -> float:
            correct, total = 0, 0
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    preds = m(data).argmax(dim=-1)
                    correct += preds.eq(target).sum().item()
                    total += target.size(0)
            return 100.0 * float(correct) / max(1, total)

        model.neq_inference()
        neq_test_acc = _eval_acc(model)
        model.lut_inference()
        lut_test_acc = _eval_acc(model)
        paper_accs = {
            "CNN-S": 70.78,
            "CNN-M": 75.86,
            "CNN-L": 80.08,
            "DS-CNN-A": 88.99,
            "DS-CNN-B": 91.53,
            "DS-CNN-C": 76.70,
            "DS-CNN-D": 80.01,
        }
        summary = {
            "arch": args.arch,
            "best_val_acc": round(float(ckpt.get("val_acc", 0.0)), 2),
            "neq_test_acc": round(neq_test_acc, 2),
            "lut_test_acc": round(lut_test_acc, 2),
            "paper_target_acc": paper_accs.get(args.arch, 0.0),
            "theoretical_6luts": model.theoretical_6lut_count(),
        }
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved L-LUT verification summary to {summary_path}: {json.dumps(summary)}")

    modes = ["minimal", "full"] if args.pipeline_mode == "both" else [args.pipeline_mode]
    for mode in modes:
        sub_dir = os.path.join(args.output_dir, f"verilog_{mode}")
        info = export_convlut_verilog(model, sub_dir, top_name=f"convlut_{args.arch.lower().replace('-', '_')}", pipeline_mode=mode)
        print(f"Exported {args.arch} ({mode}, {info['num_cycles']} cycles) Verilog & Vivado OOC script to: {info['output_dir']}")


if __name__ == "__main__":
    main()
