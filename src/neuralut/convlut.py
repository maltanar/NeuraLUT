#  This file is part of NeuraLUT / ConvLUT reproduction.
#  Licensed under the Apache License 2.0.

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from brevitas.core.quant import QuantType
from brevitas.core.scaling import ParameterScaling
from brevitas.nn import QuantHardTanh, QuantIdentity, QuantReLU

from .nn import ScalarBiasScale, SparseLinear, generate_permutation_matrix
from .quant import QuantBrevitasActivation


def make_input_quant(in_channels: int, bit_width: int, initial_value: float = 1.33, is_2d: bool = True) -> QuantBrevitasActivation:
    bn_in = nn.BatchNorm2d(in_channels) if is_2d else nn.BatchNorm1d(in_channels)
    nn.init.constant_(bn_in.weight.data, 1.0)
    nn.init.constant_(bn_in.bias.data, 0.0)
    input_bias = ScalarBiasScale(scale=False, bias_init=-0.25)
    return QuantBrevitasActivation(
        QuantHardTanh(
            bit_width=bit_width,
            max_val=1.0,
            min_val=-1.0,
            act_scaling_impl=ParameterScaling(initial_value),
            quant_type=QuantType.INT,
            return_quant_tensor=False,
        ),
        pre_transforms=[bn_in, input_bias],
    )


def make_hidden_quant(
    out_channels: int,
    bit_width: int,
    is_support: bool = False,
    is_output: bool = False,
    initial_value: float = 1.33,
    is_2d: bool = True,
) -> QuantBrevitasActivation:
    bn = nn.BatchNorm2d(out_channels) if is_2d else nn.BatchNorm1d(out_channels)
    nn.init.constant_(bn.weight.data, 1.0)
    nn.init.constant_(bn.bias.data, 0.0)
    post_transforms = []
    if is_output:
        post_transforms.append(ScalarBiasScale(bias_init=0.0 if is_support else 0.33))
    if is_support:
        q_mod = QuantIdentity(
            bit_width=bit_width,
            quant_type=QuantType.INT,
            scaling_impl=ParameterScaling(initial_value),
            return_quant_tensor=False,
        )
    else:
        q_mod = QuantReLU(
            bit_width=bit_width,
            quant_type=QuantType.INT,
            scaling_impl=ParameterScaling(initial_value),
            return_quant_tensor=False,
        )
    return QuantBrevitasActivation(
        q_mod,
        pre_transforms=[bn],
        post_transforms=post_transforms,
    )


class MaskedNeqBase(nn.Module):
    """Base class for NeuraLUT layers supporting iterative hardware-aware pruning and truth-table generation."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        input_quant: QuantBrevitasActivation,
        output_quant: QuantBrevitasActivation,
        fan_in: int,
        width_n: int = 16,
        prunable: bool = True,
        apply_input_quant: bool = False,
        apply_output_quant: bool = True,
        init_mask: Optional[Tensor] = None,
        fixed_imask: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.input_quant = input_quant
        self.output_quant = output_quant
        self.fan_in = fan_in
        self.width_n = width_n
        self.prunable = prunable
        self.apply_input_quant = apply_input_quant
        self.apply_output_quant = apply_output_quant
        self.is_lut_inference = False
        self.neuron_truth_tables = None

        if prunable:
            # Dense surrogate weights with binary mask buffer for iterative magnitude pruning
            self.fc1_dense = nn.Linear(in_features, out_features * width_n, bias=True)
            self.res2_dense = nn.Linear(in_features, out_features, bias=True)
            nn.init.kaiming_uniform_(self.fc1_dense.weight, nonlinearity="relu")
            nn.init.kaiming_uniform_(self.res2_dense.weight, nonlinearity="relu")
            self.fc4 = SparseLinear(width_n, out_features)
            if init_mask is not None:
                assert init_mask.shape == (out_features, in_features)
                self.register_buffer("mask", init_mask.float().clone())
                self.register_buffer("base_mask", init_mask.float().clone())
            else:
                self.register_buffer("mask", torch.ones(out_features, in_features, dtype=torch.float32))
                self.register_buffer("base_mask", torch.ones(out_features, in_features, dtype=torch.float32))
            self.register_buffer("imask", torch.zeros(out_features, fan_in, dtype=torch.long))
        else:
            # Fixed connectivity (e.g. LUT Tree pointwise layer) using sparse parameters directly
            assert fixed_imask is not None, "Non-prunable layer requires fixed_imask of shape (out_features, fan_in)"
            assert fixed_imask.shape == (out_features, fan_in)
            self.register_buffer("imask", fixed_imask.long().clone())
            self.fc1 = SparseLinear(fan_in, out_features * width_n)
            self.fc4 = SparseLinear(width_n, out_features)
            self.res2 = SparseLinear(fan_in, out_features)

        self.relu = nn.ReLU(inplace=True)

    def get_max_fanin(self) -> int:
        if not self.prunable:
            return self.fan_in
        return int(self.base_mask[0].sum().item())

    def current_active_fanin(self) -> int:
        if not self.prunable:
            return self.fan_in
        return int(self.mask.sum(dim=1).max().item())

    @torch.no_grad()
    def prune_to_fanin(self, target_fanin: int) -> None:
        """Algorithm 1: M_n^(l) <- TopK(|w_n^(l) * M_n^(l)|, F_t)."""
        if not self.prunable:
            return
        max_avail = self.get_max_fanin()
        k = min(max(target_fanin, self.fan_in), max_avail)
        # Importance score per (neuron, input_feature): combine res2_dense and fc1_dense magnitudes
        w_res = self.res2_dense.weight.abs()  # (out_features, in_features)
        w_fc1 = self.fc1_dense.weight.view(self.out_features, self.width_n, self.in_features).abs().mean(dim=1)
        score = (w_res + w_fc1) * self.mask
        # Add tiny epsilon inside active mask so ties inside the active set still beat masked-out zeros
        active_score = torch.where(self.mask > 0.5, score + 1e-12, torch.full_like(score, -1.0))
        topk_indices = torch.topk(active_score, k=k, dim=1).indices  # (out_features, k)
        new_mask = torch.zeros_like(self.mask)
        new_mask.scatter_(1, topk_indices, 1.0)
        self.mask.copy_(new_mask)
        # Zero out pruned weights in place
        self.res2_dense.weight.mul_(self.mask)
        mask_fc1 = self.mask.unsqueeze(1).expand(-1, self.width_n, -1).reshape(self.out_features * self.width_n, self.in_features)
        self.fc1_dense.weight.mul_(mask_fc1)
        if k == self.fan_in:
            self.imask.copy_(topk_indices.sort(dim=1).values)

    def poly_regularizer(self, wd: float, wd1: float) -> Tensor:
        """PolyLUT exponential regularizer Omega(W) applied to currently active weights."""
        if not self.prunable:
            return torch.tensor(0.0, device=self.imask.device)
        mask_fc1 = self.mask.unsqueeze(1).expand(-1, self.width_n, -1).reshape(self.out_features * self.width_n, self.in_features)
        w1 = (self.res2_dense.weight * self.mask).abs().sum(dim=-1)
        w2 = (self.fc1_dense.weight * mask_fc1).abs().sum(dim=-1)
        l1 = torch.cat([w1, w2], dim=0)
        # Clamp exponent for numerical stability during early training
        exp_arg = torch.clamp(wd1 * l1, max=15.0)
        return wd * (torch.pow(2.0, exp_arg) - 1.0).sum()

    def _eval_subnetwork_flat(self, x_flat: Tensor) -> Tensor:
        """Evaluate the MLP surrogate on a 2D tensor of shape (B_total, in_features)."""
        if self.prunable:
            w_res = self.res2_dense.weight * self.mask
            mask_fc1 = self.mask.unsqueeze(1).expand(-1, self.width_n, -1).reshape(self.out_features * self.width_n, self.in_features)
            w_fc1 = self.fc1_dense.weight * mask_fc1
            residual1 = F.linear(x_flat, w_res, self.res2_dense.bias)
            h = F.linear(x_flat, w_fc1, self.fc1_dense.bias)
            h = self.relu(h)
            h = h.view(x_flat.size(0), self.out_features, self.width_n)
            out = self.fc4(h) + residual1
        else:
            # Gather fan_in inputs per output neuron: (B_total, out_features, fan_in)
            x_gathered = x_flat[:, self.imask]
            residual1 = self.res2(x_gathered)
            h = x_gathered.unsqueeze(2).expand(-1, -1, self.width_n, -1).reshape(
                x_flat.size(0), self.out_features * self.width_n, self.fan_in
            )
            h = self.fc1(h)
            h = self.relu(h)
            h = h.view(x_flat.size(0), self.out_features, self.width_n)
            out = self.fc4(h) + residual1
        return out

    def forward_to_fill_luts(self, x_perm: Tensor) -> Tensor:
        """Evaluate all neurons on exhaustive (num_perms, fan_in) input combinations."""
        ref_w = self.res2_dense.weight if self.prunable else self.res2.weight
        x_perm = x_perm.to(device=ref_w.device, dtype=ref_w.dtype)
        num_perms = x_perm.shape[0]
        if self.prunable:
            # Ensure imask is synchronized with final mask
            if (self.imask == 0).all():
                self.prune_to_fanin(self.fan_in)
            # Construct a full (num_perms, out_features, in_features) or gather weights along imask
            # Gathering active weights along self.imask is O(fan_in) and exact!
            w_res_sparse = torch.gather(self.res2_dense.weight, 1, self.imask)  # (out_features, fan_in)
            w_fc1_3d = self.fc1_dense.weight.view(self.out_features, self.width_n, self.in_features)
            imask_fc1 = self.imask.unsqueeze(1).expand(-1, self.width_n, -1)
            w_fc1_sparse = torch.gather(w_fc1_3d, 2, imask_fc1).reshape(self.out_features * self.width_n, self.fan_in)

            # x_perm is (num_perms, fan_in)
            residual1 = (x_perm.unsqueeze(1) * w_res_sparse.unsqueeze(0)).sum(dim=-1) + self.res2_dense.bias
            h = (x_perm.unsqueeze(1) * w_fc1_sparse.unsqueeze(0)).sum(dim=-1) + self.fc1_dense.bias
            h = self.relu(h)
            h = h.view(num_perms, self.out_features, self.width_n)
            out = self.fc4(h) + residual1
            return out
        else:
            x_rep = x_perm.unsqueeze(1).expand(num_perms, self.out_features, self.fan_in)
            residual1 = self.res2(x_rep)
            h = x_rep.unsqueeze(2).expand(-1, -1, self.width_n, -1).reshape(
                num_perms, self.out_features * self.width_n, self.fan_in
            )
            h = self.fc1(h)
            h = self.relu(h)
            h = h.view(num_perms, self.out_features, self.width_n)
            out = self.fc4(h) + residual1
            return out

    def _quantize_from_flat_4d_aware(self, out_flat: Tensor, quant_mod: QuantBrevitasActivation) -> Tensor:
        """Apply output_quant (whose BatchNorm may be BatchNorm2d or BatchNorm1d) to (S, out_features)."""
        first_pre = quant_mod.pre_transforms[0] if len(quant_mod.pre_transforms) > 0 else None
        if isinstance(first_pre, nn.BatchNorm2d):
            out_4d = out_flat.unsqueeze(-1).unsqueeze(-1)
            q_4d = quant_mod(out_4d)
            return q_4d.squeeze(-1).squeeze(-1)
        return quant_mod(out_flat)

    @torch.no_grad()
    def calculate_truth_tables(self) -> None:
        ref_w = self.res2_dense.weight if self.prunable else self.res2.weight
        device = ref_w.device
        dtype = ref_w.dtype
        is_cuda = ref_w.is_cuda
        if self.prunable:
            self.prune_to_fanin(self.fan_in)
        neuron_state_space = self.input_quant.get_state_space(is_cuda=is_cuda)
        bin_space = self.input_quant.get_bin_state_space(is_cuda=is_cuda)

        connected_state_space = [neuron_state_space for _ in range(self.fan_in)]
        bin_connected_state_space = [bin_space for _ in range(self.fan_in)]

        input_perm_matrix = generate_permutation_matrix(connected_state_space, is_cuda).to(device=device, dtype=dtype)
        bin_input_perm_matrix = generate_permutation_matrix(bin_connected_state_space, is_cuda).to(device=device)

        is_bin_output = self.output_quant.is_bin_output
        raw_out = self.forward_to_fill_luts(input_perm_matrix)

        self.output_quant.float_output()
        float_output_states = self._quantize_from_flat_4d_aware(raw_out, self.output_quant)

        self.output_quant.bin_output()
        bin_output_states = self._quantize_from_flat_4d_aware(raw_out, self.output_quant)

        self.output_quant.is_bin_output = is_bin_output

        # Build fast O(1) radix lookup vector alongside standard NeuraLUT tuple
        bin_min = int(bin_space.min().item())
        radix = int(bin_space.numel())
        self._lut_bin_min = bin_min
        self._lut_radix = radix
        # Compute address of each row in bin_input_perm_matrix
        weights = (radix ** torch.arange(self.fan_in - 1, -1, -1, device=bin_input_perm_matrix.device)).long()
        addrs = ((bin_input_perm_matrix.long() - bin_min) * weights.unsqueeze(0)).sum(dim=-1)
        # Reorder bin_output_states so table[n, addr] gives exact output
        sorted_table = torch.zeros((self.out_features, input_perm_matrix.shape[0]), dtype=bin_output_states.dtype, device=bin_output_states.device)
        sorted_table[:, addrs] = bin_output_states.t()
        self.register_buffer("_fast_lut_table", sorted_table, persistent=False)

        neuron_truth_tables = []
        for n in range(self.out_features):
            neuron_truth_tables.append(
                (
                    self.imask[n],
                    bin_input_perm_matrix,
                    float_output_states[:, n],
                    bin_output_states[:, n],
                )
            )
        self.neuron_truth_tables = neuron_truth_tables

    def lut_inference(self) -> None:
        self.is_lut_inference = True
        self.input_quant.bin_output()
        self.output_quant.bin_output()

    def neq_inference(self) -> None:
        self.is_lut_inference = False
        self.input_quant.float_output()
        self.output_quant.float_output()

    def _lut_forward_flat(self, x_flat: Tensor) -> Tensor:
        """Vectorized O(1) table lookup on 2D integer tensor (B_total, in_features)."""
        gathered = x_flat[:, self.imask].long() - self._lut_bin_min  # (B_total, out_features, fan_in)
        weights = (self._lut_radix ** torch.arange(self.fan_in - 1, -1, -1, device=x_flat.device)).long()
        addrs = (gathered * weights.view(1, 1, -1)).sum(dim=-1)  # (B_total, out_features)
        out = torch.gather(self._fast_lut_table.unsqueeze(0).expand(x_flat.size(0), -1, -1), 2, addrs.unsqueeze(-1)).squeeze(-1)
        return out.to(x_flat.dtype)


class SparseConv2dNeq(MaskedNeqBase):
    """Unified L-LUT 2D Convolutional layer supporting standard, depthwise, pointwise, and LUT-tree aggregation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        conv_type: str = "standard",  # "standard" | "depthwise" | "pointwise" | "tree_pw"
        input_quant: QuantBrevitasActivation = None,
        output_quant: QuantBrevitasActivation = None,
        fan_in: int = 4,
        width_n: int = 16,
        apply_input_quant: bool = False,
        apply_output_quant: bool = True,
    ) -> None:
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.conv_type = conv_type

        kh, kw = kernel_size
        patch_dim = in_channels * kh * kw

        init_mask = None
        fixed_imask = None
        prunable = True

        if conv_type == "standard":
            assert fan_in <= patch_dim
        elif conv_type == "pointwise":
            assert kh == 1 and kw == 1, "Pointwise conv requires 1x1 kernel"
            assert fan_in <= in_channels
        elif conv_type == "depthwise":
            # Each output channel n is restricted to input channel (n % in_channels)
            init_mask = torch.zeros(out_channels, patch_dim, dtype=torch.float32)
            spatial_size = kh * kw
            for n in range(out_channels):
                c = n % in_channels
                init_mask[n, c * spatial_size : (c + 1) * spatial_size] = 1.0
        elif conv_type == "tree_pw":
            # Fixed LUT-tree pointwise aggregation: groups G = fan_in channels into 1 output channel
            assert kh == 1 and kw == 1, "LUT tree pointwise layer requires 1x1 kernel"
            assert out_channels * fan_in == in_channels, (
                f"tree_pw requires in_channels ({in_channels}) == out_channels ({out_channels}) * fan_in ({fan_in})"
            )
            prunable = False
            fixed_imask = torch.arange(in_channels, dtype=torch.long).view(out_channels, fan_in)
        else:
            raise ValueError(f"Unknown conv_type: {conv_type}")

        super().__init__(
            in_features=patch_dim,
            out_features=out_channels,
            input_quant=input_quant,
            output_quant=output_quant,
            fan_in=fan_in,
            width_n=width_n,
            prunable=prunable,
            apply_input_quant=apply_input_quant,
            apply_output_quant=apply_output_quant,
            init_mask=init_mask,
            fixed_imask=fixed_imask,
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, C, H, W)
        if self.apply_input_quant:
            x = self.input_quant(x)

        B, C, H, W = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        out_h = (H + 2 * ph - kh) // sh + 1
        out_w = (W + 2 * pw - kw) // sw + 1

        if kh == 1 and kw == 1 and sh == 1 and sw == 1 and ph == 0 and pw == 0:
            # Fast path for 1x1 pointwise layers without unfold allocation
            patches = x.permute(0, 2, 3, 1).reshape(B * out_h * out_w, C)
        else:
            # F.unfold returns (B, C * kh * kw, L) where L = out_h * out_w
            patches = F.unfold(x.float(), kernel_size=self.kernel_size, padding=self.padding, stride=self.stride).to(x.dtype)
            patches = patches.transpose(1, 2).reshape(B * out_h * out_w, -1)

        if self.is_lut_inference:
            out_flat = self._lut_forward_flat(patches)
            out_4d = out_flat.view(B, out_h, out_w, self.out_channels).permute(0, 3, 1, 2).contiguous()
            return out_4d

        out_flat = self._eval_subnetwork_flat(patches)  # (B * out_h * out_w, out_channels)
        out_4d = out_flat.view(B, out_h, out_w, self.out_channels).permute(0, 3, 1, 2).contiguous()
        if self.apply_output_quant:
            out_4d = self.output_quant(out_4d)
        return out_4d


class ChannelPartitionedPoolingNeq(MaskedNeqBase):
    """Section 3.3: Channel-partitioned LUT spatial pooling layer.
    Replaces spatial pooling with a structured sparse FC L-LUT layer where neuron i is
    restricted to channel (i mod c)'s P = h * w spatial positions.
    """

    def __init__(
        self,
        in_channels: int,
        spatial_size: int,
        out_features: int,
        input_quant: QuantBrevitasActivation,
        output_quant: QuantBrevitasActivation,
        fan_in: int = 4,
        width_n: int = 16,
        apply_input_quant: bool = False,
        apply_output_quant: bool = True,
    ) -> None:
        assert out_features % in_channels == 0, (
            f"in_channels ({in_channels}) must divide out_features ({out_features})"
        )
        self.in_channels = in_channels
        self.spatial_size = spatial_size
        in_features = in_channels * spatial_size

        # Eq. (1): M_{i,j} = 1 if floor(j / P) == (i mod c) else 0
        init_mask = torch.zeros(out_features, in_features, dtype=torch.float32)
        for i in range(out_features):
            c_i = i % in_channels
            init_mask[i, c_i * spatial_size : (c_i + 1) * spatial_size] = 1.0

        super().__init__(
            in_features=in_features,
            out_features=out_features,
            input_quant=input_quant,
            output_quant=output_quant,
            fan_in=fan_in,
            width_n=width_n,
            prunable=True,
            apply_input_quant=apply_input_quant,
            apply_output_quant=apply_output_quant,
            init_mask=init_mask,
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() > 2:
            x = x.flatten(1)
        if self.apply_input_quant:
            x = self.input_quant(x)
        if self.is_lut_inference:
            return self._lut_forward_flat(x)
        out = self._eval_subnetwork_flat(x)
        if self.apply_output_quant:
            out = self.output_quant(out)
        return out


class SparseLinearNeqV2(MaskedNeqBase):
    """Fully-connected L-LUT layer supporting iterative pruning."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        input_quant: QuantBrevitasActivation,
        output_quant: QuantBrevitasActivation,
        fan_in: int = 4,
        width_n: int = 16,
        apply_input_quant: bool = False,
        apply_output_quant: bool = True,
    ) -> None:
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            input_quant=input_quant,
            output_quant=output_quant,
            fan_in=fan_in,
            width_n=width_n,
            prunable=True,
            apply_input_quant=apply_input_quant,
            apply_output_quant=apply_output_quant,
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() > 2:
            x = x.flatten(1)
        if self.apply_input_quant:
            x = self.input_quant(x)
        if self.is_lut_inference:
            return self._lut_forward_flat(x)
        out = self._eval_subnetwork_flat(x)
        if self.apply_output_quant:
            out = self.output_quant(out)
        return out


class GroupSum(nn.Module):
    """Sums groups of output neurons into final class scores (1 group per class)."""

    def __init__(self, num_classes: int, tau: float = 1.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.tau = tau

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() == 4:
            B, C_out, H, W = x.shape
            assert C_out % self.num_classes == 0, (
                f"Output channels ({C_out}) must be divisible by num_classes ({self.num_classes})"
            )
            return x.view(B, self.num_classes, C_out // self.num_classes, H, W).sum(dim=(2, 3, 4)) / self.tau
        B, N = x.shape
        assert N % self.num_classes == 0, f"Output neurons ({N}) must be divisible by num_classes ({self.num_classes})"
        return x.view(B, self.num_classes, N // self.num_classes).sum(dim=-1) / self.tau
