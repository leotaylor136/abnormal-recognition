from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class CWTConfig:
    target_length: int = 8192
    n_scales: int = 48
    output_width: int = 256
    wavelet: str = "cmor1.5-1.0"
    upper_nyquist_fraction: float = 0.8
    quantile_low: float = 0.01
    quantile_high: float = 0.99
    cache: bool = True


@dataclass
class CWTChannelConfig:
    name: str
    frequency_hz: tuple[float, float]
    target_length: int


@dataclass
class ThreeChannelCWTConfig:
    output_width: int = 256
    scales_per_channel: int = 16
    wavelet: str = "cmor1.5-1.0"
    quantile_low: float = 0.01
    quantile_high: float = 0.99
    cache: bool = True
    channels: tuple[CWTChannelConfig, ...] = field(
        default_factory=lambda: (
            CWTChannelConfig("low", (1.0 / 3600.0, 0.1), 8192),
            CWTChannelConfig("mid", (0.1, 1.0), 9000),
            CWTChannelConfig("high", (1.0, 4.0), 36000),
        )
    )


@dataclass
class CNNConfig:
    embedding_dim: int = 64
    batch_size: int = 64
    epochs: int = 40
    patience: int = 7
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    dropout: float = 0.3
    num_workers: int = 0


@dataclass
class BAMConfig:
    branch_embedding_dim: int = 64
    fusion_embedding_dim: int = 128
    trend_embedding_dim: int = 32
    trend_length: int = 512
    batch_size: int = 32
    epochs: int = 60
    patience: int = 12
    learning_rate: float = 0.0003
    weight_decay: float = 0.0001
    dropout: float = 0.2
    label_smoothing: float = 0.05
    gradient_clip_norm: float = 5.0
    warmup_epochs: int = 2
    class_weight_min: float = 0.5
    class_weight_max: float = 3.0
    num_workers: int = 0


@dataclass
class BAMV2Config:
    low_frequency_hz: tuple[float, float] = (0.00027778, 0.1)
    low_target_length: int = 8192
    low_scales: int = 32
    low_output_width: int = 512
    peak_segments: int = 512
    slow_length: int = 1024
    branch_embedding_dim: int = 64
    peak_embedding_dim: int = 48
    slow_embedding_dim: int = 48
    fusion_hidden_dim: int = 256
    fusion_embedding_dim: int = 128
    batch_size: int = 32
    epochs: int = 50
    patience: int = 10
    learning_rate: float = 0.0003
    weight_decay: float = 0.0001
    dropout: float = 0.25
    focal_gamma: float = 1.5
    sampler_power: float = 0.5
    gradient_clip_norm: float = 5.0
    warmup_epochs: int = 2
    num_workers: int = 0
    split_search_iterations: int = 4096
    bootstrap_iterations: int = 10000


@dataclass
class BAMV3Config:
    token_dim: int = 128
    transformer_layers: int = 2
    attention_heads: int = 4
    batch_size: int = 32
    epochs: int = 40
    min_epochs: int = 10
    patience: int = 8
    learning_rate: float = 0.0003
    weight_decay: float = 0.0001
    dropout: float = 0.25
    focal_gamma: float = 1.0
    class_weight_min: float = 0.75
    class_weight_max: float = 2.5
    gradient_clip_norm: float = 5.0
    warmup_epochs: int = 2
    ema_decay: float = 0.999
    qualification_accuracy: float = 0.98
    qualification_outlier_recall: float = 0.85
    qualification_drift_recall: float = 0.85
    cwt_aux_loss_weight: float = 0.05
    aux_expert_loss_weight: float = 0.10
    peak_loss_weight: float = 0.15
    slow_loss_weight: float = 0.15
    num_workers: int = 0
    split_search_iterations: int = 8192
    validation_split_search_iterations: int = 4096
    validation_split_seed: int = 20261827
    fusion_max_iterations: int = 250
    fusion_l2: float = 0.001
    bootstrap_iterations: int = 10000


@dataclass
class SingleStackingConfig:
    temporal_length: int = 8192
    peak_segments: int = 512
    embedding_dim: int = 96
    batch_size: int = 64
    epochs: int = 40
    min_epochs: int = 10
    patience: int = 7
    learning_rate: float = 0.0003
    weight_decay: float = 0.0001
    dropout: float = 0.25
    class_weight_min: float = 0.75
    class_weight_max: float = 2.5
    gradient_clip_norm: float = 5.0
    num_workers: int = 0
    split_search_iterations: int = 8192
    validation_split_search_iterations: int = 4096
    validation_split_seed: int = 20261828
    oof_folds: int = 5
    scaler_sample_size: int = 512
    bootstrap_iterations: int = 10000
    correction_fraction_threshold: float = 0.20
    oracle_macro_f1_gain_threshold: float = 0.01
    difficult_correction_fraction_threshold: float = 0.10
    accuracy_gain_threshold: float = 0.003
    macro_f1_gain_threshold: float = 0.005
    maximum_recall_drop: float = 0.02
    stacking_n_estimators: int = 500
    stacking_max_depth: int = 3
    stacking_learning_rate: float = 0.03
    stacking_subsample: float = 0.8
    stacking_colsample_bytree: float = 0.8
    stacking_reg_alpha: float = 0.05
    stacking_reg_lambda: float = 2.0
    stacking_early_stopping_rounds: int = 30


@dataclass
class XGBConfig:
    n_estimators: int = 500
    max_depth: int = 6
    learning_rate: float = 0.05
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    reg_lambda: float = 1.0
    min_child_weight: float = 1.0
    early_stopping_rounds: int = 50


@dataclass
class HoldoutSplitConfig:
    train_fraction: float = 0.60
    validation_fraction: float = 0.20
    test_fraction: float = 0.20
    group_by: str = "hour"
    stratified: bool = True
    seed: int = 20260825


@dataclass
class EvaluationConfig:
    temporal_folds: int = 5
    sensor_folds: int = 4
    validation_fraction: float = 0.2
    bootstrap_iterations: int = 2000
    seed: int = 20260824
    practical_delta: float = 0.01


@dataclass
class RunConfig:
    sample_rate_hz: float = 20.0
    samples_per_hour: int = 72_000
    expected_hours: int = 744
    expected_sensors: int = 38
    cwt: CWTConfig = field(default_factory=CWTConfig)
    cwt_three_channel: ThreeChannelCWTConfig = field(default_factory=ThreeChannelCWTConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)
    bam: BAMConfig = field(default_factory=BAMConfig)
    bam_v2: BAMV2Config = field(default_factory=BAMV2Config)
    bam_v3: BAMV3Config = field(default_factory=BAMV3Config)
    single_stacking: SingleStackingConfig = field(default_factory=SingleStackingConfig)
    xgb: XGBConfig = field(default_factory=XGBConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    split: HoldoutSplitConfig = field(default_factory=HoldoutSplitConfig)
    run_sensor_stress_test: bool = True
    run_1d_cnn: bool = True
    run_unweighted_ablation: bool = True
    max_samples: int | None = None
    hard_timeout_hours: float = 24.0
    stall_minutes: float = 20.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    three_channel_raw = raw.get("cwt_three_channel", {})
    channel_rows = three_channel_raw.get("channels")
    if channel_rows is None:
        three_channel = ThreeChannelCWTConfig()
    else:
        channels = tuple(
            CWTChannelConfig(
                name=str(row["name"]),
                frequency_hz=(float(row["frequency_hz"][0]), float(row["frequency_hz"][1])),
                target_length=int(row["target_length"]),
            )
            for row in channel_rows
        )
        three_channel = ThreeChannelCWTConfig(
            output_width=int(three_channel_raw.get("output_width", 256)),
            scales_per_channel=int(three_channel_raw.get("scales_per_channel", 16)),
            wavelet=str(three_channel_raw.get("wavelet", "cmor1.5-1.0")),
            quantile_low=float(three_channel_raw.get("quantile_low", 0.01)),
            quantile_high=float(three_channel_raw.get("quantile_high", 0.99)),
            cache=bool(three_channel_raw.get("cache", True)),
            channels=channels,
        )
    bam_v2_raw = dict(raw.get("bam_v2", {}))
    if "low_frequency_hz" in bam_v2_raw:
        bam_v2_raw["low_frequency_hz"] = tuple(float(value) for value in bam_v2_raw["low_frequency_hz"])
    return RunConfig(
        sample_rate_hz=float(raw.get("sample_rate_hz", 20.0)),
        samples_per_hour=int(raw.get("samples_per_hour", 72_000)),
        expected_hours=int(raw.get("expected_hours", 744)),
        expected_sensors=int(raw.get("expected_sensors", 38)),
        cwt=CWTConfig(**raw.get("cwt", {})),
        cwt_three_channel=three_channel,
        cnn=CNNConfig(**raw.get("cnn", {})),
        bam=BAMConfig(**raw.get("bam", {})),
        bam_v2=BAMV2Config(**bam_v2_raw),
        bam_v3=BAMV3Config(**raw.get("bam_v3", {})),
        single_stacking=SingleStackingConfig(**raw.get("single_stacking", {})),
        xgb=XGBConfig(**raw.get("xgb", {})),
        evaluation=EvaluationConfig(**raw.get("evaluation", {})),
        split=HoldoutSplitConfig(**raw.get("split", {})),
        run_sensor_stress_test=bool(raw.get("run_sensor_stress_test", True)),
        run_1d_cnn=bool(raw.get("run_1d_cnn", True)),
        run_unweighted_ablation=bool(raw.get("run_unweighted_ablation", True)),
        max_samples=raw.get("max_samples"),
        hard_timeout_hours=float(raw.get("hard_timeout_hours", 24.0)),
        stall_minutes=float(raw.get("stall_minutes", 20.0)),
    )
