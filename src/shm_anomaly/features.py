from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pywt
from scipy import signal as scipy_signal
from scipy.stats import kurtosis, skew

from .config import BAMV2Config, CWTConfig, ThreeChannelCWTConfig
from .data import SignalDataset


STAT_FEATURE_NAMES = (
    "missing_rate",
    "zero_rate",
    "longest_zero_fraction",
    "mean",
    "std",
    "rms",
    "mad",
    "peak_to_peak",
    "skewness",
    "kurtosis",
    "crest_factor",
    "max_robust_z",
    "max_abs_difference",
    "trend_slope",
    "segment_slope_std",
    "spectral_entropy",
    "energy_0_0p1",
    "energy_0p1_0p5",
    "energy_0p5_2",
    "energy_2_5",
    "energy_5_nyquist",
)


def _longest_true_run(mask: np.ndarray) -> int:
    if not np.any(mask):
        return 0
    padded = np.pad(mask.astype(np.int8), (1, 1))
    changes = np.flatnonzero(np.diff(padded))
    return int(np.max(changes[1::2] - changes[::2]))


def extract_stat_features(values: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.isfinite(raw)
    missing_rate = 1.0 - float(np.mean(finite))
    x = raw.copy()
    fill = float(np.nanmedian(x[finite])) if np.any(finite) else 0.0
    x[~finite] = fill
    if x.size == 0:
        raise ValueError("Empty signal")
    median = float(np.median(x))
    abs_dev = np.abs(x - median)
    mad = float(np.median(abs_dev))
    robust_scale = max(1.4826 * mad, np.finfo(float).eps)
    rms = float(np.sqrt(np.mean(x * x)))
    std = float(np.std(x))
    zero_mask = np.isclose(x, 0.0, atol=max(1e-12, robust_scale * 1e-6))
    dx = np.diff(x)
    time_scaled = np.linspace(-1.0, 1.0, x.size)
    slope = float(np.polyfit(time_scaled, x, 1)[0]) if x.size >= 2 else 0.0
    segment_slopes: list[float] = []
    for part in np.array_split(x, 8):
        if part.size >= 2:
            segment_slopes.append(float(np.polyfit(np.linspace(-1.0, 1.0, part.size), part, 1)[0]))
    centered = x - np.mean(x)
    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    frequencies = np.fft.rfftfreq(x.size, d=1.0 / sample_rate_hz)
    total_energy = float(np.sum(spectrum))
    probabilities = spectrum / total_energy if total_energy > 0 else np.zeros_like(spectrum)
    nonzero = probabilities > 0
    entropy = float(-np.sum(probabilities[nonzero] * np.log(probabilities[nonzero])) / np.log(max(2, probabilities.size)))

    def band_energy(low: float, high: float) -> float:
        if total_energy <= 0:
            return 0.0
        mask = (frequencies >= low) & (frequencies < high)
        return float(np.sum(spectrum[mask]) / total_energy)

    nyquist = sample_rate_hz / 2.0 + np.finfo(float).eps
    result = np.asarray(
        (
            missing_rate,
            float(np.mean(zero_mask)),
            _longest_true_run(zero_mask) / x.size,
            float(np.mean(x)),
            std,
            rms,
            mad,
            float(np.ptp(x)),
            float(np.nan_to_num(skew(x, bias=False))),
            float(np.nan_to_num(kurtosis(x, fisher=True, bias=False))),
            float(np.max(np.abs(x)) / max(rms, np.finfo(float).eps)),
            float(np.max(abs_dev) / robust_scale),
            float(np.max(np.abs(dx))) if dx.size else 0.0,
            slope,
            float(np.std(segment_slopes)),
            entropy,
            band_energy(0.0, min(0.1, nyquist)),
            band_energy(0.1, min(0.5, nyquist)),
            band_energy(0.5, min(2.0, nyquist)),
            band_energy(2.0, min(5.0, nyquist)),
            band_energy(5.0, nyquist),
        ),
        dtype=np.float32,
    )
    return np.nan_to_num(result, nan=0.0, posinf=1e12, neginf=-1e12)


def compute_stat_matrix(dataset: SignalDataset, indices: np.ndarray) -> np.ndarray:
    return np.stack([extract_stat_features(dataset.load_signal(int(i)), dataset.sample_rate_hz) for i in indices])


@dataclass
class BaselineFeatureTransformer:
    sensor_baselines: dict[int, tuple[float, float]]
    direction_baselines: dict[str, tuple[float, float]]
    global_baseline: tuple[float, float]
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(
        cls,
        matrix: np.ndarray,
        indices: np.ndarray,
        dataset: SignalDataset,
    ) -> "BaselineFeatureTransformer":
        labels = np.asarray([dataset.records[int(i)].label for i in indices])
        normal = labels == 0
        reference = matrix[normal] if np.any(normal) else matrix
        rms_col = STAT_FEATURE_NAMES.index("rms")
        sensor: dict[int, tuple[float, float]] = {}
        direction: dict[str, tuple[float, float]] = {}
        for sensor_id in sorted({dataset.records[int(i)].sensor_id for i in indices}):
            mask = np.asarray([dataset.records[int(i)].sensor_id == sensor_id for i in indices]) & normal
            if np.any(mask):
                vals = matrix[mask, rms_col]
                sensor[sensor_id] = (float(np.median(vals)), float(max(np.subtract(*np.percentile(vals, [75, 25])), 1e-8)))
        for direction_name in ("x", "y", "z"):
            mask = np.asarray([dataset.records[int(i)].direction == direction_name for i in indices]) & normal
            if np.any(mask):
                vals = matrix[mask, rms_col]
                direction[direction_name] = (float(np.median(vals)), float(max(np.subtract(*np.percentile(vals, [75, 25])), 1e-8)))
        global_vals = reference[:, rms_col]
        global_base = (float(np.median(global_vals)), float(max(np.subtract(*np.percentile(global_vals, [75, 25])), 1e-8)))
        augmented = cls._augment_static(matrix, indices, dataset, sensor, direction, global_base)
        center = np.median(augmented, axis=0)
        scale = np.subtract(*np.percentile(augmented, [75, 25], axis=0))
        scale[scale < 1e-8] = 1.0
        return cls(sensor, direction, global_base, center.astype(np.float32), scale.astype(np.float32))

    @staticmethod
    def _augment_static(
        matrix: np.ndarray,
        indices: np.ndarray,
        dataset: SignalDataset,
        sensor: dict[int, tuple[float, float]],
        direction: dict[str, tuple[float, float]],
        global_base: tuple[float, float],
    ) -> np.ndarray:
        rms_col = STAT_FEATURE_NAMES.index("rms")
        relative = np.empty((len(indices), 2), dtype=np.float32)
        direction_onehot = np.zeros((len(indices), 3), dtype=np.float32)
        direction_map = {"x": 0, "y": 1, "z": 2}
        for row, index in enumerate(indices):
            rec = dataset.records[int(index)]
            base = sensor.get(rec.sensor_id, direction.get(rec.direction, global_base))
            relative[row, 0] = matrix[row, rms_col] / max(abs(base[0]), 1e-8)
            relative[row, 1] = (matrix[row, rms_col] - base[0]) / max(base[1], 1e-8)
            direction_onehot[row, direction_map[rec.direction]] = 1.0
        return np.concatenate((matrix, relative, direction_onehot), axis=1)

    def transform(self, matrix: np.ndarray, indices: np.ndarray, dataset: SignalDataset) -> np.ndarray:
        augmented = self._augment_static(
            matrix,
            indices,
            dataset,
            self.sensor_baselines,
            self.direction_baselines,
            self.global_baseline,
        )
        return ((augmented - self.center) / self.scale).astype(np.float32)

    @property
    def output_feature_names(self) -> tuple[str, ...]:
        return STAT_FEATURE_NAMES + ("rms_ratio_to_baseline", "rms_robust_z_to_baseline", "direction_x", "direction_y", "direction_z")


def _pool_time(values: np.ndarray, output_width: int) -> np.ndarray:
    if values.shape[1] == output_width:
        return values
    chunks = np.array_split(values, output_width, axis=1)
    return np.stack([chunk.mean(axis=1) for chunk in chunks], axis=1)


def cwt_scalogram(values: np.ndarray, sample_rate_hz: float, config: CWTConfig) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.isfinite(raw)
    fill = float(np.nanmedian(raw[finite])) if np.any(finite) else 0.0
    raw = np.where(finite, raw, fill)
    if raw.size != config.target_length:
        divisor = np.gcd(raw.size, config.target_length)
        raw = scipy_signal.resample_poly(raw, config.target_length // divisor, raw.size // divisor)
        if raw.size != config.target_length:
            raw = scipy_signal.resample(raw, config.target_length)
    duration = len(values) / sample_rate_hz
    resampled_fs = config.target_length / duration
    min_frequency = max(1.0 / duration, np.finfo(float).eps)
    max_frequency = max(min_frequency * 1.01, resampled_fs * 0.5 * config.upper_nyquist_fraction)
    frequencies = np.geomspace(min_frequency, max_frequency, config.n_scales)
    central = pywt.central_frequency(config.wavelet)
    scales = central * resampled_fs / frequencies
    coefficients, _ = pywt.cwt(raw, scales, config.wavelet, sampling_period=1.0 / resampled_fs, method="fft")
    mapped = np.log1p(np.abs(coefficients))
    return _pool_time(mapped, config.output_width).astype(np.float32)


class CWTCache:
    def __init__(self, root: str | Path, config: CWTConfig) -> None:
        digest = hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()[:12]
        self.root = Path(root) / f"cwt-{digest}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = config

    def get(self, dataset: SignalDataset, index: int) -> np.ndarray:
        path = self.root / f"{index:06d}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False)
        result = cwt_scalogram(dataset.load_signal(index), dataset.sample_rate_hz, self.config)
        if self.config.cache:
            np.save(path, result.astype(np.float16))
        return result


@dataclass
class CWTScaler:
    low: float
    high: float

    @classmethod
    def fit(cls, maps: list[np.ndarray], low_q: float, high_q: float, seed: int = 0) -> "CWTScaler":
        rng = np.random.default_rng(seed)
        sampled: list[np.ndarray] = []
        for image in maps:
            flat = image.reshape(-1)
            count = min(4096, flat.size)
            sampled.append(flat[rng.choice(flat.size, count, replace=False)])
        merged = np.concatenate(sampled)
        low, high = np.quantile(merged, (low_q, high_q))
        if high <= low:
            high = low + 1.0
        return cls(float(low), float(high))

    def transform(self, image: np.ndarray) -> np.ndarray:
        return np.clip((image.astype(np.float32) - self.low) / (self.high - self.low), 0.0, 1.0)[None, :, :]


def three_channel_cwt_scalogram(
    values: np.ndarray,
    sample_rate_hz: float,
    config: ThreeChannelCWTConfig,
) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.isfinite(raw)
    fill = float(np.nanmedian(raw[finite])) if np.any(finite) else 0.0
    raw = np.where(finite, raw, fill)
    duration = raw.size / sample_rate_hz
    result: list[np.ndarray] = []
    if len(config.channels) != 3:
        raise ValueError(f"Three-channel CWT requires exactly 3 channels, found {len(config.channels)}")
    for channel in config.channels:
        low, high = channel.frequency_hz
        if not 0 < low < high:
            raise ValueError(f"Invalid frequency range for {channel.name}: {channel.frequency_hz}")
        resampled_fs = channel.target_length / duration
        if high > resampled_fs * 0.5 + 1e-12:
            raise ValueError(
                f"Channel {channel.name} high frequency {high:g} Hz exceeds "
                f"Nyquist {resampled_fs * 0.5:g} Hz"
            )
        if raw.size == channel.target_length:
            resampled = raw
        else:
            divisor = np.gcd(raw.size, channel.target_length)
            resampled = scipy_signal.resample_poly(
                raw,
                channel.target_length // divisor,
                raw.size // divisor,
            )
            if resampled.size != channel.target_length:
                resampled = scipy_signal.resample(resampled, channel.target_length)
        frequencies = np.geomspace(low, high, config.scales_per_channel)
        central = pywt.central_frequency(config.wavelet)
        scales = central * resampled_fs / frequencies
        coefficients, _ = pywt.cwt(
            resampled,
            scales,
            config.wavelet,
            sampling_period=1.0 / resampled_fs,
            method="fft",
        )
        mapped = np.log1p(np.abs(coefficients))
        result.append(_pool_time(mapped, config.output_width).astype(np.float32))
    stacked = np.stack(result, axis=0)
    expected = (3, config.scales_per_channel, config.output_width)
    if stacked.shape != expected:
        raise AssertionError(f"Unexpected three-channel CWT shape {stacked.shape}; expected {expected}")
    return stacked


class ThreeChannelCWTCache:
    def __init__(self, root: str | Path, config: ThreeChannelCWTConfig) -> None:
        digest = hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()[:12]
        self.root = Path(root) / f"cwt-three-channel-{digest}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = config

    def get(self, dataset: SignalDataset, index: int) -> np.ndarray:
        path = self.root / f"{index:06d}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False)
        result = three_channel_cwt_scalogram(
            dataset.load_signal(index),
            dataset.sample_rate_hz,
            self.config,
        )
        if self.config.cache:
            np.save(path, result.astype(np.float16))
        return result


def fine_low_cwt_scalogram(
    values: np.ndarray,
    sample_rate_hz: float,
    config: BAMV2Config,
    wavelet: str = "cmor1.5-1.0",
) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.isfinite(raw)
    fill = float(np.nanmedian(raw[finite])) if np.any(finite) else 0.0
    raw = np.where(finite, raw, fill)
    duration = raw.size / sample_rate_hz
    target = int(config.low_target_length)
    if raw.size != target:
        divisor = np.gcd(raw.size, target)
        raw = scipy_signal.resample_poly(raw, target // divisor, raw.size // divisor)
        if raw.size != target:
            raw = scipy_signal.resample(raw, target)
    resampled_fs = target / duration
    low, high = config.low_frequency_hz
    if not 0 < low < high <= resampled_fs * 0.5 + 1e-12:
        raise ValueError(
            f"Invalid fine-low frequency range {config.low_frequency_hz}; "
            f"Nyquist is {resampled_fs * 0.5:g} Hz"
        )
    frequencies = np.geomspace(low, high, int(config.low_scales))
    central = pywt.central_frequency(wavelet)
    scales = central * resampled_fs / frequencies
    coefficients, _ = pywt.cwt(
        raw,
        scales,
        wavelet,
        sampling_period=1.0 / resampled_fs,
        method="fft",
    )
    mapped = np.log1p(np.abs(coefficients))
    result = _pool_time(mapped, int(config.low_output_width)).astype(np.float32)[None, :, :]
    expected = (1, int(config.low_scales), int(config.low_output_width))
    if result.shape != expected:
        raise AssertionError(f"Unexpected fine-low CWT shape {result.shape}; expected {expected}")
    return result


class FineLowCWTCache:
    def __init__(self, root: str | Path, config: BAMV2Config, wavelet: str = "cmor1.5-1.0") -> None:
        payload = {
            "frequency_hz": config.low_frequency_hz,
            "target_length": config.low_target_length,
            "scales": config.low_scales,
            "output_width": config.low_output_width,
            "wavelet": wavelet,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
        self.root = Path(root) / f"cwt-fine-low-{digest}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.wavelet = wavelet

    def get(self, dataset: SignalDataset, index: int) -> np.ndarray:
        path = self.root / f"{index:06d}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False).astype(np.float32)
        result = fine_low_cwt_scalogram(
            dataset.load_signal(index),
            dataset.sample_rate_hz,
            self.config,
            self.wavelet,
        )
        np.save(path, result.astype(np.float16))
        return result


@dataclass
class ThreeChannelCWTScaler:
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def fit(
        cls,
        maps: list[np.ndarray],
        low_q: float,
        high_q: float,
        seed: int = 0,
    ) -> "ThreeChannelCWTScaler":
        if not maps:
            raise ValueError("Cannot fit a CWT scaler without training maps")
        rng = np.random.default_rng(seed)
        lows: list[float] = []
        highs: list[float] = []
        for channel_index in range(3):
            sampled: list[np.ndarray] = []
            for image in maps:
                flat = image[channel_index].reshape(-1)
                count = min(4096, flat.size)
                sampled.append(flat[rng.choice(flat.size, count, replace=False)])
            merged = np.concatenate(sampled)
            low, high = np.quantile(merged, (low_q, high_q))
            if high <= low:
                high = low + 1.0
            lows.append(float(low))
            highs.append(float(high))
        return cls(np.asarray(lows, dtype=np.float32), np.asarray(highs, dtype=np.float32))

    def transform(self, image: np.ndarray) -> np.ndarray:
        values = image.astype(np.float32)
        low = self.low[:, None, None]
        high = self.high[:, None, None]
        return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)
