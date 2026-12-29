#  This file is part of NeuraLUT / ConvLUT reproduction.
#  Licensed under the Apache License 2.0.

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from torch import Tensor

from .convlut import (
    ChannelPartitionedPoolingNeq,
    GroupSum,
    MaskedNeqBase,
    SparseConv2dNeq,
    SparseLinearNeqV2,
    make_hidden_quant,
    make_input_quant,
)


CONVLUT_CONFIGS: Dict[str, dict] = {
    "CNN-S": {
        "dataset": "cifar10",
        "in_channels": 3,
        "input_shape": (3, 32, 32),
        "num_classes": 10,
        "input_bitwidth": 4,
        "hidden_bitwidth": 2,
        "output_bitwidth": 3,
        "input_fanin": 2,
        "conv_fanin": 4,
        "fc_fanin": 4,
        "width_n": 16,
        # Unrolling factor x (channels per layer): 256x(14+56+14); 64x(112+28); 16x(224+56)
        "conv_layers": [
            # (conv_type, out_ch, kernel, stride, pad)
            ("standard", 14, 3, 2, 1),   # 32x32 -> 16x16 (256)
            ("standard", 56, 3, 1, 1),   # 16x16 -> 16x16 (256)
            ("tree_pw",  14, 1, 1, 0),   # 16x16 -> 16x16 (256), G=4
            ("standard", 112, 3, 2, 1),  # 16x16 -> 8x8 (64)
            ("tree_pw",  28, 1, 1, 0),   # 8x8 -> 8x8 (64), G=4
            ("standard", 224, 3, 2, 1),  # 8x8 -> 4x4 (16)
            ("tree_pw",  56, 1, 1, 0),   # 4x4 -> 4x4 (16), G=4
        ],
        "final_spatial": 16,  # 4x4
        "pool_neurons": 2240,
        "fc_layers": [2240],
    },
    "CNN-M": {
        "dataset": "cifar10",
        "in_channels": 3,
        "input_shape": (3, 32, 32),
        "num_classes": 10,
        "input_bitwidth": 4,
        "hidden_bitwidth": 2,
        "output_bitwidth": 3,
        "input_fanin": 2,
        "conv_fanin": 4,
        "fc_fanin": 4,
        "width_n": 16,
        # 256x(28+224+56+14); 64x(448+112+28); 16x(896+224+56)
        "conv_layers": [
            ("standard", 28,  3, 2, 1),  # 256
            ("standard", 224, 3, 1, 1),  # 256
            ("tree_pw",  56,  1, 1, 0),  # 256
            ("tree_pw",  14,  1, 1, 0),  # 256
            ("standard", 448, 3, 2, 1),  # 64
            ("tree_pw",  112, 1, 1, 0),  # 64
            ("tree_pw",  28,  1, 1, 0),  # 64
            ("standard", 896, 3, 2, 1),  # 16
            ("tree_pw",  224, 1, 1, 0),  # 16
            ("tree_pw",  56,  1, 1, 0),  # 16
        ],
        "final_spatial": 16,
        "pool_neurons": 2240,
        "fc_layers": [2240],
    },
    "CNN-L": {
        "dataset": "cifar10",
        "in_channels": 3,
        "input_shape": (3, 32, 32),
        "num_classes": 10,
        "input_bitwidth": 4,
        "hidden_bitwidth": 2,
        "output_bitwidth": 3,
        "input_fanin": 2,
        "conv_fanin": 4,
        "fc_fanin": 5,
        "width_n": 16,
        # 256x(50+400+100+25); 64x(800+200+50); 16x(1600+400+100)
        "conv_layers": [
            ("standard", 50,   3, 2, 1),  # 256
            ("standard", 400,  3, 1, 1),  # 256
            ("tree_pw",  100,  1, 1, 0),  # 256
            ("tree_pw",  25,   1, 1, 0),  # 256
            ("standard", 800,  3, 2, 1),  # 64
            ("tree_pw",  200,  1, 1, 0),  # 64
            ("tree_pw",  50,   1, 1, 0),  # 64
            ("standard", 1600, 3, 2, 1),  # 16
            ("tree_pw",  400,  1, 1, 0),  # 16
            ("tree_pw",  100,  1, 1, 0),  # 16
        ],
        "final_spatial": 16,
        "pool_neurons": 4000,
        "fc_layers": [4000, 4000],
    },
    "DS-CNN-A": {
        "dataset": "kws",
        "in_channels": 1,
        "input_shape": (1, 49, 10),
        "num_classes": 12,
        "input_bitwidth": 4,
        "hidden_bitwidth": 2,
        "output_bitwidth": 4,
        "input_fanin": 2,
        "conv_fanin": 4,
        "fc_fanin": 4,
        "width_n": 16,
        # 80x(32+32+64); 20x(64+128); 10x(128+256)
        # Input (1, 49, 10) with kernel (40, 4), stride (2, 2), pad=(15, 0) -> (20, 4) = 80 windows
        # Next: 3x3 s=2, pad=1 on (20, 4) -> (10, 2) = 20 windows
        # Next: 3x3 s=(2, 1), pad=(1, 1) on (10, 2) -> (5, 2) = 10 windows
        "conv_layers": [
            ("standard",  32,  (40, 4), (2, 2), (15, 0)),  # (49, 10) -> (20, 4) = 80 windows
            ("depthwise", 32,  (3, 3),  (1, 1), (1, 1)),   # (20, 4)  -> (20, 4) = 80 windows
            ("pointwise", 64,  (1, 1),  (1, 1), (0, 0)),   # (20, 4)  -> (20, 4) = 80 windows
            ("depthwise", 64,  (3, 3),  (2, 2), (1, 1)),   # (20, 4)  -> (10, 2) = 20 windows
            ("pointwise", 128, (1, 1),  (1, 1), (0, 0)),   # (10, 2)  -> (10, 2) = 20 windows
            ("depthwise", 128, (3, 3),  (2, 1), (1, 1)),   # (10, 2)  -> (5, 2)  = 10 windows
            ("pointwise", 256, (1, 1),  (1, 1), (0, 0)),   # (5, 2)   -> (5, 2)  = 10 windows
        ],
        "final_spatial": 10,
        "pool_neurons": 1536,
        "fc_layers": [1536],
    },
    "DS-CNN-B": {
        "dataset": "kws",
        "in_channels": 1,
        "input_shape": (1, 49, 10),
        "num_classes": 12,
        "input_bitwidth": 4,
        "hidden_bitwidth": 2,
        "output_bitwidth": 4,
        "input_fanin": 2,
        "conv_fanin": 4,
        "fc_fanin": 4,
        "width_n": 16,
        # 80x(64+64+128); 20x(128+256); 10x(256+512)
        "conv_layers": [
            ("standard",  64,  (40, 4), (2, 2), (15, 0)),  # 80 windows
            ("depthwise", 64,  (3, 3),  (1, 1), (1, 1)),   # 80 windows
            ("pointwise", 128, (1, 1),  (1, 1), (0, 0)),   # 80 windows
            ("depthwise", 128, (3, 3),  (2, 2), (1, 1)),   # 20 windows
            ("pointwise", 256, (1, 1),  (1, 1), (0, 0)),   # 20 windows
            ("depthwise", 256, (3, 3),  (2, 1), (1, 1)),   # 10 windows
            ("pointwise", 512, (1, 1),  (1, 1), (0, 0)),   # 10 windows
        ],
        "final_spatial": 10,
        "pool_neurons": 3072,
        "fc_layers": [3072],
    },
    "DS-CNN-C": {
        "dataset": "vww",
        "in_channels": 3,
        "input_shape": (3, 96, 96),
        "num_classes": 2,
        "input_bitwidth": 3,
        "hidden_bitwidth": 2,
        "output_bitwidth": 3,
        "input_fanin": 2,
        "conv_fanin": 3,
        "fc_fanin": 3,
        "width_n": 16,
        # 2304x(8+8+16); 576x(16+32); 144x(32+64); 36x(64+128)
        "conv_layers": [
            ("standard",  8,   3, 2, 1),  # 96x96 -> 48x48 (2304)
            ("depthwise", 8,   3, 1, 1),  # 48x48 (2304)
            ("pointwise", 16,  1, 1, 0),  # 48x48 (2304)
            ("depthwise", 16,  3, 2, 1),  # 24x24 (576)
            ("pointwise", 32,  1, 1, 0),  # 24x24 (576)
            ("depthwise", 32,  3, 2, 1),  # 12x12 (144)
            ("pointwise", 64,  1, 1, 0),  # 12x12 (144)
            ("depthwise", 64,  3, 2, 1),  # 6x6 (36)
            ("pointwise", 128, 1, 1, 0),  # 6x6 (36)
        ],
        "final_spatial": 36,
        "pool_neurons": 3840,
        "fc_layers": [3840],
    },
    "DS-CNN-D": {
        "dataset": "vww",
        "in_channels": 3,
        "input_shape": (3, 96, 96),
        "num_classes": 2,
        "input_bitwidth": 4,
        "hidden_bitwidth": 2,
        "output_bitwidth": 2,
        "input_fanin": 2,
        "conv_fanin": 4,
        "fc_fanin": 4,
        "width_n": 16,
        # 2304x(8+8+16); 576x(16+32); 144x((32)*3+64); 36x((64)*3+128)
        "conv_layers": [
            ("standard",  8,   3, 2, 1),  # 48x48 (2304)
            ("depthwise", 8,   3, 1, 1),  # 48x48 (2304)
            ("pointwise", 16,  1, 1, 0),  # 48x48 (2304)
            ("depthwise", 16,  3, 2, 1),  # 24x24 (576)
            ("pointwise", 32,  1, 1, 0),  # 24x24 (576)
            ("depthwise", 32,  3, 2, 1),  # 12x12 (144)
            ("depthwise", 32,  3, 1, 1),  # 12x12 (144)
            ("depthwise", 32,  3, 1, 1),  # 12x12 (144)
            ("pointwise", 64,  1, 1, 0),  # 12x12 (144)
            ("depthwise", 64,  3, 2, 1),  # 6x6 (36)
            ("depthwise", 64,  3, 1, 1),  # 6x6 (36)
            ("depthwise", 64,  3, 1, 1),  # 6x6 (36)
            ("pointwise", 128, 1, 1, 0),  # 6x6 (36)
        ],
        "final_spatial": 36,
        "pool_neurons": 3840,
        "fc_layers": [3840],
    },
    # -----------------------------------------------------------------------
    # M2.4 Co-Designed Pixel-Streaming ConvLUT Variants (Foldable Spatial Head)
    # -----------------------------------------------------------------------
    "CNN-Fold": {
        "dataset": "cifar10",
        "in_channels": 3,
        "input_shape": (3, 32, 32),
        "num_classes": 10,
        "input_bitwidth": 4,
        "hidden_bitwidth": 2,
        "output_bitwidth": 3,
        "input_fanin": 2,
        "conv_fanin": 4,
        "fc_fanin": 4,
        "width_n": 16,
        "head_type": "spatial_groupsum",
        # Pad=0 stem (II=1024), keep Stage 3 at 8x8 (64px) for 4x higher duty cycle & RF=26x26,
        # replace non-weight-shared Pool+FC tail with 1x1 conv head (10x8=80 ch -> 512 votes/class).
        "conv_layers": [
            ("standard",  48,  2, 2, 0),  # 32x32 -> 16x16 (256)
            ("standard",  256, 3, 1, 1),  # 16x16 (256)
            ("tree_pw",   64,  1, 1, 0),  # 16x16 (256)
            ("tree_pw",   16,  1, 1, 0),  # 16x16 (256)
            ("standard",  384, 3, 2, 1),  # 16x16 -> 8x8 (64)
            ("tree_pw",   96,  1, 1, 0),  # 8x8 (64)
            ("tree_pw",   24,  1, 1, 0),  # 8x8 (64)
            ("standard",  256, 3, 1, 1),  # 8x8 (64)
            ("tree_pw",   64,  1, 1, 0),  # 8x8 (64)
            ("standard",  256, 3, 1, 1),  # 8x8 (64)
            ("tree_pw",   64,  1, 1, 0),  # 8x8 (64)
            ("pointwise", 80,  1, 1, 0),  # 8x8 (64), 10 classes x 8 groups -> 512 votes/class
        ],
        "final_spatial": 64,
        "pool_neurons": None,
        "fc_layers": [],
    },
    "DS-CNN-Fold-KWS": {
        "dataset": "kws",
        "in_channels": 1,
        "input_shape": (1, 49, 10),
        "num_classes": 12,
        "input_bitwidth": 4,
        "hidden_bitwidth": 2,
        "output_bitwidth": 4,
        "input_fanin": 2,
        "conv_fanin": 4,
        "fc_fanin": 4,
        "width_n": 16,
        "head_type": "spatial_groupsum",
        # Compact (10, 4) pad=(0, 0) stem eliminates 30 rows of zero-padding (II: 790 -> 490, 1.61x FPS)
        # and shrinks SWG_0 line buffer 4x; 1x1 conv head (12x8=96 ch -> 160 votes/class).
        "conv_layers": [
            ("standard",  64,  (10, 4), (2, 1), (0, 0)),  # (49, 10) -> (20, 7) = 140
            ("depthwise", 64,  (3, 3),  (1, 1), (1, 1)),  # (20, 7) = 140
            ("pointwise", 128, (1, 1),  (1, 1), (0, 0)),  # (20, 7) = 140
            ("depthwise", 128, (3, 3),  (2, 2), (1, 1)),  # (20, 7) -> (10, 4) = 40
            ("pointwise", 256, (1, 1),  (1, 1), (0, 0)),  # (10, 4) = 40
            ("depthwise", 256, (3, 3),  (2, 1), (1, 1)),  # (10, 4) -> (5, 4) = 20
            ("pointwise", 256, (1, 1),  (1, 1), (0, 0)),  # (5, 4) = 20
            ("pointwise", 96,  (1, 1),  (1, 1), (0, 0)),  # (5, 4) = 20, 12 classes x 8 groups -> 160 votes/class
        ],
        "final_spatial": 20,
        "pool_neurons": None,
        "fc_layers": [],
    },
    "DS-CNN-Fold-VWW": {
        "dataset": "vww",
        "in_channels": 3,
        "input_shape": (3, 96, 96),
        "num_classes": 2,
        "input_bitwidth": 4,
        "hidden_bitwidth": 2,
        "output_bitwidth": 3,
        "input_fanin": 2,
        "conv_fanin": 4,
        "fc_fanin": 4,
        "width_n": 16,
        "head_type": "spatial_groupsum",
        # Pad=0 stem (II: 9604 -> 9216), richer early/mid conv capacity (24/48/64/128) at X=8,
        # 1x1 conv head (2x16=32 ch -> 576 votes/class, DWC_1 shrunk ~100x).
        "conv_layers": [
            ("standard",  24,  2, 2, 0),  # 96x96 -> 48x48 (2304)
            ("depthwise", 24,  3, 1, 1),  # 48x48 (2304)
            ("pointwise", 48,  1, 1, 0),  # 48x48 (2304)
            ("depthwise", 48,  3, 2, 1),  # 48x48 -> 24x24 (576)
            ("pointwise", 64,  1, 1, 0),  # 24x24 (576)
            ("depthwise", 64,  3, 2, 1),  # 24x24 -> 12x12 (144)
            ("depthwise", 64,  3, 1, 1),  # 12x12 (144)
            ("pointwise", 128, 1, 1, 0),  # 12x12 (144)
            ("depthwise", 128, 3, 2, 1),  # 12x12 -> 6x6 (36)
            ("pointwise", 128, 1, 1, 0),  # 6x6 (36)
            ("pointwise", 32,  1, 1, 0),  # 6x6 (36), 2 classes x 16 groups -> 576 votes/class
        ],
        "final_spatial": 36,
        "pool_neurons": None,
        "fc_layers": [],
    },
    "CNN-Iso": {
        "dataset": "cifar10",
        "in_channels": 3,
        "input_shape": (3, 32, 32),
        "num_classes": 10,
        "input_bitwidth": 4,
        "hidden_bitwidth": 2,
        "output_bitwidth": 3,
        "input_fanin": 2,
        "conv_fanin": 4,
        "fc_fanin": 4,
        "width_n": 16,
        "head_type": "spatial_groupsum",
        # Isotropic constant-resolution (32x32 everywhere, stride=1) for ~88.6% compute utilization
        # at P=1 (1024/1156 on every layer), G=1 spatial GroupSum head (1024 votes/class, 0 DWC).
        "conv_layers": [
            ("standard",  64,  3, 1, 1),  # 32x32 (1024), RF=3
            ("tree_pw",   16,  1, 1, 0),  # 32x32
            ("standard",  192, 3, 1, 1),  # 32x32, RF=5
            ("tree_pw",   48,  1, 1, 0),  # 32x32
            ("standard",  256, 3, 1, 1),  # 32x32, RF=7
            ("tree_pw",   64,  1, 1, 0),  # 32x32
            ("standard",  256, 3, 1, 1),  # 32x32, RF=9
            ("tree_pw",   64,  1, 1, 0),  # 32x32
            ("standard",  256, 3, 1, 1),  # 32x32, RF=11
            ("tree_pw",   64,  1, 1, 0),  # 32x32
            ("standard",  256, 3, 1, 1),  # 32x32, RF=13
            ("tree_pw",   64,  1, 1, 0),  # 32x32
            ("pointwise", 10,  1, 1, 0),  # 32x32, 10 classes x 1 group -> 1024 votes/class, 0 DWC
        ],
        "final_spatial": 1024,
        "pool_neurons": None,
        "fc_layers": [],
    },
}


class ConvLUTModel(nn.Module):
    """Complete ConvLUT architecture (Backbone + Channel-Partitioned LUT Pooling + FC L-LUTs + GroupSum)."""

    def __init__(self, arch_name: str, width_n: Optional[int] = None, tau: float = 1.0) -> None:
        super().__init__()
        if arch_name not in CONVLUT_CONFIGS:
            raise ValueError(f"Unknown ConvLUT architecture '{arch_name}'. Valid: {list(CONVLUT_CONFIGS.keys())}")
        cfg = dict(CONVLUT_CONFIGS[arch_name])
        if width_n is not None:
            cfg["width_n"] = width_n
        self.arch_name = arch_name
        self.cfg = cfg

        b_in = cfg["input_bitwidth"]
        b_h = cfg["hidden_bitwidth"]
        b_out = cfg["output_bitwidth"]
        f_in = cfg["input_fanin"]
        f_conv = cfg["conv_fanin"]
        f_fc = cfg["fc_fanin"]
        wn = cfg["width_n"]

        layers: List[MaskedNeqBase] = []
        in_ch = cfg["in_channels"]
        prev_quant = make_input_quant(in_ch, b_in, is_2d=True)

        conv_specs = cfg["conv_layers"]
        is_spatial_head = cfg.get("head_type", "fc") == "spatial_groupsum"
        for idx, (c_type, out_ch, k_size, stride, pad) in enumerate(conv_specs):
            # Determine if the next layer is a fixed LUT-tree support layer
            next_is_tree = (idx + 1 < len(conv_specs)) and (conv_specs[idx + 1][0] == "tree_pw")
            is_last_spatial_head = is_spatial_head and (idx == len(conv_specs) - 1)
            out_quant = make_hidden_quant(
                out_ch,
                b_out if is_last_spatial_head else b_h,
                is_support=next_is_tree,
                is_output=is_last_spatial_head,
                is_2d=True,
            )
            fan_in = f_in if idx == 0 else f_conv
            layer = SparseConv2dNeq(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=k_size,
                stride=stride,
                padding=pad,
                conv_type=c_type,
                input_quant=prev_quant,
                output_quant=out_quant,
                fan_in=fan_in,
                width_n=wn,
                apply_input_quant=(idx == 0),
                apply_output_quant=True,
            )
            layers.append(layer)
            prev_quant = out_quant
            in_ch = out_ch

        # Optional Channel-Partitioned LUT Spatial Pooling Layer
        pool_out = cfg.get("pool_neurons")
        in_feat = in_ch
        if pool_out is not None:
            pool_quant = make_hidden_quant(pool_out, b_h, is_support=False, is_output=False, is_2d=False)
            pool_layer = ChannelPartitionedPoolingNeq(
                in_channels=in_ch,
                spatial_size=cfg["final_spatial"],
                out_features=pool_out,
                input_quant=prev_quant,
                output_quant=pool_quant,
                fan_in=f_fc,
                width_n=wn,
                apply_input_quant=False,
                apply_output_quant=True,
            )
            layers.append(pool_layer)
            prev_quant = pool_quant
            in_feat = pool_out

        # Optional Fully Connected L-LUT layer(s)
        fc_specs = cfg.get("fc_layers", [])
        for fc_idx, fc_out in enumerate(fc_specs):
            is_last_fc = fc_idx == len(fc_specs) - 1
            fc_quant = make_hidden_quant(
                fc_out,
                b_out if is_last_fc else b_h,
                is_support=False,
                is_output=is_last_fc,
                is_2d=False,
            )
            fc_layer = SparseLinearNeqV2(
                in_features=in_feat,
                out_features=fc_out,
                input_quant=prev_quant,
                output_quant=fc_quant,
                fan_in=f_fc,
                width_n=wn,
                apply_input_quant=False,
                apply_output_quant=True,
            )
            layers.append(fc_layer)
            prev_quant = fc_quant
            in_feat = fc_out

        self.neq_layers = nn.ModuleList(layers)
        self.group_sum = GroupSum(num_classes=cfg["num_classes"], tau=tau)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.neq_layers:
            x = layer(x)
        return self.group_sum(x)

    def poly_regularizer(self, wd: float, wd1: float) -> Tensor:
        reg = torch.tensor(0.0, device=next(self.parameters()).device)
        for layer in self.neq_layers:
            if layer.prunable:
                reg = reg + layer.poly_regularizer(wd, wd1)
        return reg

    def generate_truth_tables(self, verbose: bool = False) -> None:
        was_training = self.training
        self.eval()
        for idx, layer in enumerate(self.neq_layers):
            if verbose:
                print(f"Generating truth tables for layer {idx} ({layer.__class__.__name__}, out={layer.out_features}, fan_in={layer.fan_in})...")
            layer.calculate_truth_tables()
        self.train(was_training)

    def lut_inference(self) -> None:
        for layer in self.neq_layers:
            layer.lut_inference()

    def neq_inference(self) -> None:
        for layer in self.neq_layers:
            layer.neq_inference()

    def build_pruning_schedule(
        self,
        num_stages: int = 15,
        early_epochs: int = 40,
        mid_epochs: int = 10,
        late_epochs: int = 20,
    ) -> List[Tuple[List[int], int]]:
        """Constructs Algorithm 1's per-layer fan-in schedule across T stages.
        Follows Section 6.2 non-uniform epoch schedule:
        40 epochs for first 5 stages, 10 for intermediate stages, 20 for final 5 stages.
        Uses geometric progression from initial available fan-in down to target F*.
        """
        schedule = []
        for s in range(num_stages):
            frac = float(s + 1) / float(num_stages)
            stage_fanins = []
            for layer in self.neq_layers:
                if not layer.prunable:
                    stage_fanins.append(layer.fan_in)
                else:
                    f_init = layer.get_max_fanin()
                    f_star = layer.fan_in
                    if s == num_stages - 1:
                        f_t = f_star
                    else:
                        # Geometric interpolation ensures largest fan-in reductions happen in early stages
                        f_t = int(round((f_init ** (1.0 - frac)) * (f_star ** frac)))
                        f_t = max(f_star, min(f_init, f_t))
                    stage_fanins.append(f_t)
            if s < 5:
                e_t = early_epochs
            elif s >= num_stages - 5:
                e_t = late_epochs
            else:
                e_t = mid_epochs
            schedule.append((stage_fanins, e_t))
        return schedule

    def apply_pruning_stage(self, stage_fanins: List[int]) -> None:
        assert len(stage_fanins) == len(self.neq_layers)
        for layer, f_t in zip(self.neq_layers, stage_fanins):
            if layer.prunable:
                layer.prune_to_fanin(f_t)

    def theoretical_6lut_count(self) -> int:
        """Calculates theoretical 6-LUT count using Table 2 formula: Y/3 * (2^(X-4) - (-1)^X)."""
        def luts_for_xy(x_bits: int, y_bits: int) -> float:
            if x_bits <= 6:
                return float(y_bits)
            return (y_bits / 3.0) * (2 ** (x_bits - 4) - ((-1) ** x_bits))

        b_in = self.cfg["input_bitwidth"]
        b_h = self.cfg["hidden_bitwidth"]
        b_out = self.cfg["output_bitwidth"]
        total_6luts = 0.0
        # Trace spatial shapes
        h, w = self.cfg["input_shape"][1], self.cfg["input_shape"][2]
        for idx, layer in enumerate(self.neq_layers):
            is_last = idx == len(self.neq_layers) - 1
            if isinstance(layer, SparseConv2dNeq):
                kh, kw = layer.kernel_size
                sh, sw = layer.stride
                ph, pw = layer.padding
                h = (h + 2 * ph - kh) // sh + 1
                w = (w + 2 * pw - kw) // sw + 1
                unroll = h * w
                x_bits = (b_in if idx == 0 else b_h) * layer.fan_in
                y_bits = b_out if is_last else b_h
                total_6luts += unroll * layer.out_features * luts_for_xy(x_bits, y_bits)
            else:
                x_bits = b_h * layer.fan_in
                y_bits = b_out if is_last else b_h
                total_6luts += layer.out_features * luts_for_xy(x_bits, y_bits)
        return int(round(total_6luts))
