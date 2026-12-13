from typing import Optional

try:
    from .attn import TransformerEncoder, TransformerEncoderLayer
except ImportError:
    from attn import TransformerEncoder, TransformerEncoderLayer

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Transpose(nn.Module):
    def __init__(self):
        super(Transpose, self).__init__()

    def forward(self, x):
        return torch.transpose(x, -1, -2)


# reference: https://discuss.pytorch.org/t/solved-reverse-gradients-in-backward-pass/3589/4
class GradientReverse(torch.autograd.Function):
    scale = 5
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return GradientReverse.scale * grad_output.neg()
    
def grad_reverse(x, scale=5):
    GradientReverse.scale = scale
    return GradientReverse.apply(x)


class DomainClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, 50))
        self.layers.append(nn.Linear(50, 50))
        self.layers.append(nn.Linear(50, 3))


    def forward(self,x):
        out = grad_reverse(x)
        for layer in self.layers:
            out = layer(out)
        out = nn.Softmax(dim = -1)(out)
        out = out.permute(0, 2, 1)

        return out


class MaskedBatchNorm1d(nn.Module):
    """Batch normalization over (batch, seq) strictly restricted to unmasked positions."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if key_padding_mask is None:
            xt = x.transpose(-1, -2)
            mean = xt.mean(dim=(0, 2), keepdim=True)
            var = xt.var(dim=(0, 2), unbiased=False, keepdim=True)
            out = (xt - mean) / torch.sqrt(var + self.eps)
            if self.affine:
                out = out * self.weight.view(1, -1, 1) + self.bias.view(1, -1, 1)
            return out.transpose(-1, -2)

        valid = (~key_padding_mask.to(dtype=torch.bool)).unsqueeze(-1)
        x_clean = x.masked_fill(~valid, 0.0)
        denom = valid.sum(dim=(0, 1)).clamp(min=1).to(dtype=x.dtype)
        mean = x_clean.sum(dim=(0, 1), keepdim=True) / denom.view(1, 1, 1)
        diff = (x_clean - mean).masked_fill(~valid, 0.0)
        var = (diff * diff).sum(dim=(0, 1), keepdim=True) / denom.view(1, 1, 1)
        out = diff / torch.sqrt(var + self.eps)
        if self.affine:
            out = out * self.weight.view(1, 1, -1) + self.bias.view(1, 1, -1)
        return out.masked_fill(~valid, 0.0)


class PrepNet(nn.Module):
    """
    The data processing subnetwork for each data modality

    Args:
        input_dim: the expected dimension of the input feature vector
        hidden_dim: the number of hidden units in each layer
        num_layers: the number of hidden layers
        dropout: the dropout rate

    """
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):

        super().__init__()
        self.linears = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.acts = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        in_dim = input_dim
        for _ in range(num_layers):
            self.linears.append(nn.Linear(in_dim, hidden_dim))
            self.norms.append(MaskedBatchNorm1d(hidden_dim))
            self.acts.append(nn.ReLU())
            self.dropouts.append(nn.Dropout(dropout))
            in_dim = hidden_dim

        self.output = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, key_padding_mask: Optional[torch.Tensor] = None):
        out = x
        if key_padding_mask is not None:
            pad_mask = key_padding_mask.to(dtype=torch.bool).unsqueeze(-1)
            out = out.masked_fill(pad_mask, 0.0)
        else:
            pad_mask = None

        for linear, norm, act, drop in zip(self.linears, self.norms, self.acts, self.dropouts):
            out = linear(out)
            out = norm(out, key_padding_mask=key_padding_mask)
            out = act(out)
            out = drop(out)
            if pad_mask is not None:
                out = out.masked_fill(pad_mask, 0.0)

        out = self.output(out)
        if pad_mask is not None:
            out = out.masked_fill(pad_mask, 0.0)
        return out


class UNADON(nn.Module):
    """
    The main UNADON neural network based on transformer

    Args:
        input_dim: the expected dimension of the input feature vector
        seq_end: the end position of the sequence features
        dense_dim: the number of hidden units in the dense layer for the data processing subnetwork
        dense_num_layers: the number of dense layers for the data processing subnetwork
        nhead: the number of heads in the multi-head attention layer
        attn_hidden_dim: the hidden dimension for the transformer encoder module
        attn_num_layers: the number of transformer encoder layers
        dropout: the dropout rate
        num_outputs: number of output prediction heads (1 for single-head, n_contexts for multi-head)
        mode: "legacy" (tanh scalar), "dna_multihead" (seq-only multi-head linear), or
              "standard_singlehead" (seq+epi single-head linear)
        use_tanh: optional override for final tanh activation
    """
    def __init__(self, input_dim, seq_end, dense_dim, dense_num_layers, nhead,
        attn_hidden_dim, attn_num_layers, dropout,
        num_outputs: int = 1, mode: str = "legacy", use_tanh: Optional[bool] = None):
        super().__init__()

        if mode not in ("legacy", "dna_multihead", "standard_singlehead"):
            raise ValueError(f"Unsupported UNADON mode: {mode!r}")
        if mode == "dna_multihead" and input_dim != seq_end:
            raise ValueError(f"dna_multihead requires input_dim == seq_end, got {input_dim} vs {seq_end}")
        if mode == "standard_singlehead":
            if input_dim <= seq_end:
                raise ValueError(f"standard_singlehead requires input_dim > seq_end, got {input_dim} vs {seq_end}")
            if num_outputs != 1:
                raise ValueError(f"standard_singlehead requires num_outputs == 1, got {num_outputs}")

        self.mode = mode
        self.num_outputs = int(num_outputs)
        self.use_tanh = (mode == "legacy") if use_tanh is None else bool(use_tanh)

        # Define where to split the two features
        self.seq_end = seq_end

        # If both seq and epi are included
        if input_dim > seq_end:
            self.seqNet = PrepNet(seq_end, dense_dim, dense_num_layers, dropout)
            self.histNet = PrepNet(input_dim - seq_end, dense_dim, dense_num_layers, dropout)
        # For sequence-only model
        elif input_dim == seq_end:
            self.seqNet = PrepNet(seq_end, 2 * dense_dim, dense_num_layers, dropout)
            self.histNet = None 
        # For histone-only model
        else:
            self.seqNet = None
            self.seq_end = 0
            self.histNet = PrepNet(input_dim - self.seq_end, 2 * dense_dim, dense_num_layers, dropout)

        # Domain classifier for cross-cell-type training only
        self.domain_clf = DomainClassifier(16)
        self.FC_merge = nn.Linear(2 * dense_dim, 2 * dense_dim)
        self.FC1 = nn.Linear(2 * dense_dim, 16)

        self.encoder_layer = TransformerEncoderLayer(
            d_model=2 * dense_dim,
            nhead=nhead,
            dim_feedforward=attn_hidden_dim,
            dropout=dropout,
            activation='relu',
        )

        self.transformer = TransformerEncoder(self.encoder_layer, attn_num_layers)
        
        self.output = nn.Linear(16, self.num_outputs)

    def forward(self, x, src_key_padding_mask: Optional[torch.Tensor] = None):
        if src_key_padding_mask is not None:
            pad_mask = src_key_padding_mask.to(dtype=torch.bool)
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        else:
            pad_mask = None

        seq = x[:, :, :self.seq_end]
        hist = x[:, :, self.seq_end:]
        if self.histNet is None: # Sequence-only
            out = self.seqNet(seq, key_padding_mask=pad_mask)
        elif self.seqNet is None: # Histone-only
            out = self.histNet(hist, key_padding_mask=pad_mask)
        else:
            seq_out = self.seqNet(seq, key_padding_mask=pad_mask)
            hist_out = self.histNet(hist, key_padding_mask=pad_mask)
            out = torch.cat((seq_out, hist_out), dim=-1)
            out = self.FC_merge(out)
            if pad_mask is not None:
                out = out.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        # (batch, seq, feature) to (seq, batch, feature)
        out = torch.transpose(out, 0, 1)
        out, _ = self.transformer(out, src_key_padding_mask=pad_mask, need_weights=False)

        # (seq, batch, feature) to (batch, seq, feature) 
        out = torch.transpose(out, 0, 1)
        out = self.FC1(out)
        out = F.relu(out)
        domain = self.domain_clf(out)
        out = self.output(out)

        if self.num_outputs == 1:
            out = out.squeeze(-1)
        if self.use_tanh:
            out = torch.tanh(out)
        return (out, domain)


def masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked MSE averaged equally across valid entries (or valid contexts equally)."""
    mask_f = valid_mask.to(dtype=pred.dtype)
    diff = torch.where(valid_mask, pred - target, torch.zeros_like(pred))
    sq = diff * diff
    if pred.ndim == 3:
        # Equal weight per context (average per-context MSE over active contexts in batch)
        ctx_counts = mask_f.sum(dim=(0, 1))
        active = ctx_counts > 0
        if not torch.any(active):
            return pred.sum() * 0.0
        ctx_mse = sq.sum(dim=(0, 1))[active] / ctx_counts[active]
        return ctx_mse.mean()
    denom = mask_f.sum().clamp(min=1.0)
    return sq.sum() / denom

    # For absolute positional encoding only. Not used in this work.
    # def get_positional_encoding(self, shape, device):
    #     pos = torch.arange(shape[1])
    #     pe1 = torch.sin(torch.einsum('i,j->ij', pos, self.pe_base))
    #     pe2 = torch.cos(torch.einsum('i,j->ij', pos, self.pe_base))
    #     pe = torch.cat((pe1[:,:,None],pe2[:,:,None]), axis = -1)
    #     pe = pe.reshape((pe.shape[0],pe.shape[1] * 2)) 
    #     pe_all = pe.unsqueeze(0).repeat((shape[0],1,1)) 
    #     # pe_all = torch.rand((shape[0],shape[1],shape[2]))
    #     return pe_all.to(device)