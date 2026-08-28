from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
from torch import nn
from torch.utils.data import Sampler

from .bam_v2_models import BandEncoderV2, SequenceEncoder, SlowEncoder
from .config import BAMV2Config, BAMV3Config
from .constants import N_CLASSES


EXPERT_NAMES = ("low", "mid", "high", "peak", "slow", "auxiliary")


class FullEpochRandomSampler(Sampler[int]):
    """Deterministic no-replacement sampler that visits every index once per epoch."""

    def __init__(self, size: int, seed: int) -> None:
        if size <= 0:
            raise ValueError("Sampler size must be positive")
        self.size = int(size)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(self.size, generator=generator).tolist())

    def __len__(self) -> int:
        return self.size


def class_balanced_weights(
    labels: np.ndarray,
    *,
    minimum: float,
    maximum: float,
) -> torch.Tensor:
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("Every class must occur in the training partition")
    values = np.sqrt(labels.size / (N_CLASSES * counts))
    return torch.as_tensor(np.clip(values, minimum, maximum), dtype=torch.float32)


class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, gamma: float) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights.float())
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(
            logits,
            target,
            weight=self.class_weights,
            reduction="none",
        )
        pt = torch.exp(-ce)
        return ((1.0 - pt).pow(self.gamma) * ce).mean()


def _confidence_features(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    probability = torch.softmax(logits, dim=-1)
    entropy = -(probability * probability.clamp_min(1e-8).log()).sum(dim=-1)
    entropy = entropy / math.log(logits.shape[-1])
    top = probability.topk(k=min(2, probability.shape[-1]), dim=-1).values
    margin = top[..., 0] - top[..., 1] if top.shape[-1] > 1 else top[..., 0]
    return 1.0 - entropy, margin


class BAMCWTNetV3(nn.Module):
    """Six-expert reliability hierarchy with class-query cross attention."""

    def __init__(self, aux_dim: int, v2: BAMV2Config, v3: BAMV3Config) -> None:
        super().__init__()
        token_dim = v3.token_dim
        band_dim = v2.branch_embedding_dim
        peak_dim = v2.peak_embedding_dim
        slow_dim = v2.slow_embedding_dim

        self.low_encoder = BandEncoderV2(band_dim, v2.dropout)
        self.mid_encoder = BandEncoderV2(band_dim, v2.dropout)
        self.high_encoder = BandEncoderV2(band_dim, v2.dropout)
        self.peak_encoder = SequenceEncoder(3, peak_dim, v2.dropout)
        self.slow_encoder = SlowEncoder(slow_dim, v2.dropout)

        raw_dims = (band_dim, band_dim, band_dim, peak_dim, slow_dim, aux_dim)
        self.token_projects = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(raw_dim, token_dim),
                    nn.LayerNorm(token_dim),
                    nn.GELU(),
                    nn.Dropout(v3.dropout),
                )
                for raw_dim in raw_dims
            ]
        )
        self.cwt_heads = nn.ModuleList([nn.Linear(band_dim, N_CLASSES) for _ in range(3)])
        self.peak_head = nn.Linear(peak_dim, 2)
        self.slow_head = nn.Linear(slow_dim, 3)
        self.aux_head = nn.Linear(aux_dim, N_CLASSES)
        self.quality_head = nn.Linear(aux_dim, len(EXPERT_NAMES))
        self.reliability_heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1)) for _ in EXPERT_NAMES]
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=v3.attention_heads,
            dim_feedforward=token_dim * 2,
            dropout=v3.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=v3.transformer_layers)
        self.class_queries = nn.Parameter(torch.randn(N_CLASSES, token_dim) * 0.02)
        self.class_attention = nn.MultiheadAttention(
            token_dim,
            v3.attention_heads,
            dropout=v3.dropout,
            batch_first=True,
        )
        self.query_norm = nn.LayerNorm(token_dim)
        self.class_weights = nn.Parameter(torch.randn(N_CLASSES, token_dim) / math.sqrt(token_dim))
        self.class_bias = nn.Parameter(torch.zeros(N_CLASSES))
        self.embedding = nn.Sequential(nn.LayerNorm(token_dim), nn.GELU())

    def forward(
        self,
        low: torch.Tensor,
        mid: torch.Tensor,
        high: torch.Tensor,
        peak: torch.Tensor,
        slow: torch.Tensor,
        auxiliary: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        raw = (
            self.low_encoder(low),
            self.mid_encoder(mid),
            self.high_encoder(high),
            self.peak_encoder(peak),
            self.slow_encoder(slow),
            auxiliary,
        )
        expert_logits = (
            self.cwt_heads[0](raw[0]),
            self.cwt_heads[1](raw[1]),
            self.cwt_heads[2](raw[2]),
            self.peak_head(raw[3]),
            self.slow_head(raw[4]),
            self.aux_head(raw[5]),
        )
        quality = torch.sigmoid(self.quality_head(auxiliary))
        reliabilities: list[torch.Tensor] = []
        for index, logits in enumerate(expert_logits):
            inverse_entropy, margin = _confidence_features(logits)
            reliability_input = torch.stack((inverse_entropy, margin, quality[:, index]), dim=1)
            reliabilities.append(0.5 + torch.sigmoid(self.reliability_heads[index](reliability_input)))
        reliability = torch.cat(reliabilities, dim=1)
        tokens = torch.stack(
            [project(value) for project, value in zip(self.token_projects, raw)],
            dim=1,
        )
        tokens = self.transformer(tokens * reliability.unsqueeze(-1))
        queries = self.class_queries.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        contexts, attention = self.class_attention(
            queries,
            tokens,
            tokens,
            need_weights=True,
            average_attn_weights=True,
        )
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        contexts = self.query_norm(contexts + queries)
        logits = (contexts * self.class_weights.unsqueeze(0)).sum(dim=-1) + self.class_bias
        return {
            "logits": logits,
            "embedding": self.embedding(contexts.mean(dim=1)),
            "reliability": reliability,
            "attention": attention,
            "cwt_logits": torch.stack(expert_logits[:3], dim=1),
            "peak_logits": expert_logits[3],
            "slow_logits": expert_logits[4],
            "aux_logits": expert_logits[5],
        }


@dataclass(frozen=True)
class FusionInputs:
    stats_logits: torch.Tensor
    network_logits: torch.Tensor
    peak_logits: torch.Tensor
    slow_logits: torch.Tensor
    attention: torch.Tensor


def probability_to_logits(probability: np.ndarray, epsilon: float = 1e-7) -> np.ndarray:
    probability = np.asarray(probability, dtype=np.float64)
    logits = np.log(np.clip(probability, epsilon, 1.0))
    return (logits - logits.mean(axis=1, keepdims=True)).astype(np.float32)


class ReliabilityResidualFusion(nn.Module):
    """Low-capacity classwise probability fusion without learned embeddings."""

    def __init__(self, class_embedding_dim: int = 8) -> None:
        super().__init__()
        self.raw_stats_temperature = nn.Parameter(torch.tensor(0.54132485))
        self.raw_network_temperature = nn.Parameter(torch.tensor(0.54132485))
        self.class_embedding = nn.Parameter(torch.randn(N_CLASSES, class_embedding_dim) * 0.02)
        gate_input = 2 + 4 + len(EXPERT_NAMES) + class_embedding_dim
        self.gate = nn.Sequential(nn.Linear(gate_input, 16), nn.Tanh(), nn.Linear(16, 1))
        self.specialist_strength = nn.Parameter(torch.zeros(3))

    @staticmethod
    def _summary(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _confidence_features(logits)

    def forward(self, inputs: FusionInputs) -> dict[str, torch.Tensor]:
        stats_temperature = nn.functional.softplus(self.raw_stats_temperature) + 0.05
        network_temperature = nn.functional.softplus(self.raw_network_temperature) + 0.05
        stats = inputs.stats_logits / stats_temperature
        network = inputs.network_logits / network_temperature
        stats_confidence, stats_margin = self._summary(stats)
        network_confidence, network_margin = self._summary(network)
        batch = stats.shape[0]
        summaries = torch.stack(
            (stats_confidence, stats_margin, network_confidence, network_margin), dim=1
        )
        summaries = summaries[:, None, :].expand(-1, N_CLASSES, -1)
        class_embedding = self.class_embedding[None, :, :].expand(batch, -1, -1)
        gate_input = torch.cat(
            (stats.unsqueeze(-1), network.unsqueeze(-1), summaries, inputs.attention, class_embedding),
            dim=-1,
        )
        gates = 0.1 + 0.8 * torch.sigmoid(self.gate(gate_input).squeeze(-1))
        correction = torch.zeros_like(stats)
        peak_log_odds = inputs.peak_logits[:, 1] - inputs.peak_logits[:, 0]
        trend_log_odds = inputs.slow_logits[:, 1] - inputs.slow_logits[:, 0]
        drift_log_odds = inputs.slow_logits[:, 2] - inputs.slow_logits[:, 0]
        correction[:, 3] = self.specialist_strength[0] * peak_log_odds
        correction[:, 5] = self.specialist_strength[1] * trend_log_odds
        correction[:, 6] = self.specialist_strength[2] * drift_log_odds
        logits = (1.0 - gates) * stats + gates * network + correction
        return {
            "logits": logits,
            "gates": gates,
            "correction": correction,
            "stats_temperature": stats_temperature,
            "network_temperature": network_temperature,
        }
