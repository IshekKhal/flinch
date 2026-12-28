"""Stage 3: 2D Layout-Aware Cross-Line Privacy Transformer with Character-Span Head."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_CHARS = 128


class CharEncoder(nn.Module):
    """Lightweight multi-scale 1D CNN returning pooled [N, D] and per-char [N, D, L] features."""

    def __init__(self, vocab_size: int = 256, d_char: int = 128, d_model: int = 128) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_char, padding_idx=0)
        self.conv1 = nn.Conv1d(d_char, 192, kernel_size=3, padding=1)
        self.norm1 = nn.BatchNorm1d(192)
        self.conv2 = nn.Conv1d(192, 192, kernel_size=5, padding=2)
        self.norm2 = nn.BatchNorm1d(192)
        self.conv3 = nn.Conv1d(192, 192, kernel_size=3, padding=1)
        self.norm3 = nn.BatchNorm1d(192)
        self.seq_proj = nn.Conv1d(192, d_model, kernel_size=1)
        self.proj = nn.Linear(d_model * 2, d_model)

    def forward(self, char_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [N, L] active box character IDs -> (pooled [N, d_model], char_seq [N, d_model, L])."""
        pad_mask = (char_ids != 0).unsqueeze(1).to(dtype=torch.float32)  # [N, 1, L]
        h = self.emb(char_ids).transpose(1, 2)  # [N, d_char, L]
        h = F.gelu(self.norm1(self.conv1(h)))
        h = h + F.gelu(self.norm2(self.conv2(h)))
        h = F.gelu(self.norm3(self.conv3(h)))
        char_seq = F.gelu(self.seq_proj(h))    # [N, d_model, L]

        denom = pad_mask.sum(dim=-1).clamp_min(1.0)
        mean_pool = (char_seq * pad_mask).sum(dim=-1) / denom
        h_masked = char_seq + (1.0 - pad_mask) * (-1e4)
        max_pool = h_masked.max(dim=-1).values
        pooled = self.proj(torch.cat([mean_pool, max_pool], dim=-1))
        return pooled, char_seq


class CrossLineBlock(nn.Module):
    """Explicit multi-head self-attention + FFN block (clean ONNX export)."""

    def __init__(self, d_model: int = 128, nhead: int = 4, dim_ff: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, dim_ff)
        self.ff2 = nn.Linear(dim_ff, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias
        attn = self.drop1(F.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.drop1(self.out_proj(ctx))

        h2 = self.norm2(x)
        ff = self.ff2(self.drop2(F.gelu(self.ff1(h2))))
        return x + self.drop2(ff)


class LayoutPrivacyTransformer(nn.Module):
    """2D Layout-Aware Transformer predicting box-level + char-level secret logits."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_ff: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.char_enc = CharEncoder(vocab_size=vocab_size, d_char=128, d_model=d_model)
        self.geom_proj = nn.Sequential(
            nn.Linear(6, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.layers = nn.ModuleList(
            [CrossLineBlock(d_model=d_model, nhead=nhead, dim_ff=dim_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.box_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.char_head = nn.Conv1d(d_model, 1, kernel_size=1)

    def forward(self, char_ids: torch.Tensor, geom: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Unbatched ONNX signature: [N, 128], [N, 6] -> (box_logits [N], char_logits [N, 128])."""
        text_feat, char_seq = self.char_enc(char_ids)
        geom_feat = self.geom_proj(geom)
        x = self.fuse(torch.cat([text_feat, geom_feat], dim=-1)).unsqueeze(0)  # [1, N, D]
        for layer in self.layers:
            x = layer(x, None)
        ctx = self.final_norm(x).squeeze(0)  # [N, D]
        box_logits = self.box_head(ctx).squeeze(-1)  # [N]
        char_logits = self.char_head(F.gelu(char_seq + ctx.unsqueeze(-1))).squeeze(1)  # [N, 128]
        return box_logits, char_logits

    def forward_batched(
        self, char_ids: torch.Tensor, geom: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched training forward: [B, N, 128], [B, N, 6], [B, N] -> (box_logits [B, N], char_logits [B, N, 128])."""
        b, n, seq_len = char_ids.shape
        valid_flat = mask.reshape(-1)
        text_flat = torch.zeros((b * n, self.d_model), device=geom.device, dtype=geom.dtype)
        seq_flat = torch.zeros((b * n, self.d_model, seq_len), device=geom.device, dtype=geom.dtype)
        if bool(valid_flat.any()):
            active_chars = char_ids.reshape(-1, seq_len)[valid_flat]
            pooled_act, seq_act = self.char_enc(active_chars)
            text_flat[valid_flat] = pooled_act.to(dtype=text_flat.dtype)
            seq_flat[valid_flat] = seq_act.to(dtype=seq_flat.dtype)

        text_feat = text_flat.reshape(b, n, self.d_model)
        geom_feat = self.geom_proj(geom)
        x = self.fuse(torch.cat([text_feat, geom_feat], dim=-1))

        attn_bias = (1.0 - mask.to(dtype=geom.dtype)).unsqueeze(1).unsqueeze(2) * (-1e4)
        for layer in self.layers:
            x = layer(x, attn_bias)
        ctx = self.final_norm(x)
        box_logits = self.box_head(ctx).squeeze(-1)

        ctx_flat = ctx.reshape(b * n, self.d_model, 1)
        char_logits_flat = self.char_head(F.gelu(seq_flat + ctx_flat)).squeeze(1)
        char_logits = char_logits_flat.reshape(b, n, seq_len)
        return box_logits, char_logits


class LayoutPrivacyTransformerV11(nn.Module):
    """4-layer 2D Relative Spatial Bias Transformer (v11), geom[:, 5] = 0.0 (no bip39_density)."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 160,
        nhead: int = 4,
        num_layers: int = 4,
        dim_ff: int = 384,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.char_enc = CharEncoder(vocab_size=vocab_size, d_char=128, d_model=d_model)
        # geom channels: [x, y, w, h, aspect_norm, 0.0] (no bip39_density)
        self.geom_proj = nn.Sequential(
            nn.Linear(6, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # 2D Relative Spatial Attention Bias MLP:
        # [dx, dy, abs_dx, abs_dy, same_row, same_col] -> [nhead]
        self.spatial_bias = nn.Sequential(
            nn.Linear(6, 16),
            nn.GELU(),
            nn.Linear(16, nhead),
        )
        self.layers = nn.ModuleList(
            [CrossLineBlock(d_model=d_model, nhead=nhead, dim_ff=dim_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.box_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.char_head = nn.Conv1d(d_model, 1, kernel_size=1)

    def _compute_spatial_bias(self, geom: torch.Tensor) -> torch.Tensor:
        """Compute additive 2D pairwise attention bias [B, nhead, N, N] from geom [B, N, 6]."""
        x = geom[..., 0]
        y = geom[..., 1]
        w = geom[..., 2]
        h = geom[..., 3]
        cx = x + 0.5 * w
        cy = y + 0.5 * h
        dx = cx.unsqueeze(1) - cx.unsqueeze(2)
        dy = cy.unsqueeze(1) - cy.unsqueeze(2)
        abs_dx = dx.abs()
        abs_dy = dy.abs()
        max_h = torch.maximum(h.unsqueeze(2), h.unsqueeze(1))
        max_w = torch.maximum(w.unsqueeze(2), w.unsqueeze(1))
        same_row = (abs_dy < max_h * 0.8).to(dtype=geom.dtype)
        same_col = (abs_dx < max_w * 0.8).to(dtype=geom.dtype)
        pair_feat = torch.stack([dx, dy, abs_dx, abs_dy, same_row, same_col], dim=-1)
        return self.spatial_bias(pair_feat).permute(0, 3, 1, 2)

    def forward(self, char_ids: torch.Tensor, geom: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Unbatched ONNX signature: [N, 128], [N, 6] -> (box_logits [N], char_logits [N, 128])."""
        text_feat, char_seq = self.char_enc(char_ids)
        geom_feat = self.geom_proj(geom)
        x = self.fuse(torch.cat([text_feat, geom_feat], dim=-1)).unsqueeze(0)  # [1, N, D]
        attn_bias = self._compute_spatial_bias(geom.unsqueeze(0))  # [1, nhead, N, N]
        for layer in self.layers:
            x = layer(x, attn_bias)
        ctx = self.final_norm(x).squeeze(0)  # [N, D]
        box_logits = self.box_head(ctx).squeeze(-1)  # [N]
        char_logits = self.char_head(F.gelu(char_seq + ctx.unsqueeze(-1))).squeeze(1)  # [N, 128]
        return box_logits, char_logits

    def forward_batched(
        self, char_ids: torch.Tensor, geom: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched training forward: [B, N, 128], [B, N, 6], [B, N] -> (box_logits [B, N], char_logits [B, N, 128])."""
        b, n, seq_len = char_ids.shape
        valid_flat = mask.reshape(-1)
        text_flat = torch.zeros((b * n, self.d_model), device=geom.device, dtype=geom.dtype)
        has_active = bool(valid_flat.any())
        if has_active:
            active_chars = char_ids.reshape(-1, seq_len)[valid_flat]
            pooled_act, seq_act = self.char_enc(active_chars)
            text_flat[valid_flat] = pooled_act.to(dtype=text_flat.dtype)

        text_feat = text_flat.reshape(b, n, self.d_model)
        geom_feat = self.geom_proj(geom)
        x = self.fuse(torch.cat([text_feat, geom_feat], dim=-1))

        spatial_bias = self._compute_spatial_bias(geom)
        mask_bias = (1.0 - mask.to(dtype=geom.dtype)).unsqueeze(1).unsqueeze(2) * (-1e4)
        attn_bias = spatial_bias + mask_bias
        for layer in self.layers:
            x = layer(x, attn_bias)
        ctx = self.final_norm(x)
        box_logits = self.box_head(ctx).squeeze(-1)

        if has_active:
            ctx_act = ctx.reshape(b * n, self.d_model)[valid_flat].unsqueeze(-1)
            char_logits_act = self.char_head(F.gelu(seq_act + ctx_act.to(dtype=seq_act.dtype))).squeeze(1)
            char_logits_flat = torch.zeros((b * n, seq_len), device=geom.device, dtype=char_logits_act.dtype)
            char_logits_flat[valid_flat] = char_logits_act
            char_logits = char_logits_flat.reshape(b, n, seq_len)
        else:
            char_logits = torch.zeros((b, n, seq_len), device=geom.device, dtype=box_logits.dtype)
        return box_logits, char_logits
