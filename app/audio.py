"""PCM16 WAV 读取与基于阶次的 FFT 能量占比计算。

约定（与核定口径一致）：

* JSON/base64 建单输入必须是 ≤10 s、16 kHz、单声道、PCM16 WAV；
* multipart 上传允许至多 20 分钟长录音，暂存磁盘后按需范围取样
  （见 :mod:`app.wav_source`），上传后实际读取的 PCM 合计 ≤ 1 MiB；
* 两个脉冲点之间的一个间隔视为一个“段”，若该间隔指派 r 转
  （r ∈ {1,2}），则用线性插值在该段内均匀重采样到 64·r 点
  （每转 64 点）；
* 重采样坐标取 ``t[k] = k·d/N``（``k=0..N-1``，半开区间 ``[0,d)``）。
  线性插值只取 ``floor(t)`` 与 ``floor(t)+1`` 两个本间隔内的样本；
  当插值点越过最后一个样本位置时钳到段尾样本，**绝不读取下一个脉冲
  点及其后的样本**；
* 去均值后做 FFT。长度 N=64r、目标阶次 h 对应 FFT 第 k=h·r 根谱线
  （k/r 的单位是“周/转”，即阶次）；
* 能量占比 = (P[k] + P[N-k]) / ΣP，同时计入共轭负频率谱线；
* 全段零能量时占比记 0。

全量内存解码与磁盘按需取样共用 :func:`resample_linear_64` 同一套
插值算式，因此两条路径得到的重采样序列逐位一致（已用数千组随机
间隔对照 ``numpy.interp`` 验证），得分上下界、判定与漏脉冲见证也
完全一致。
"""

from __future__ import annotations

import io
import wave
from typing import Callable

import numpy as np

SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH = 2  # bytes = PCM16
MAX_DURATION_SECONDS = 10.0
# base64/JSON 建单时长上限（秒）
BASE64_MAX_DURATION_SECONDS = 10.0
# multipart 上传时长上限：20 分钟
UPLOAD_MAX_DURATION_SECONDS = 20.0 * 60.0
MAX_SAMPLES = int(SAMPLE_RATE * MAX_DURATION_SECONDS)  # 160000
BASE64_MAX_SAMPLES = int(SAMPLE_RATE * BASE64_MAX_DURATION_SECONDS)
UPLOAD_MAX_SAMPLES = int(SAMPLE_RATE * UPLOAD_MAX_DURATION_SECONDS)  # 19_200_000
# 常见命名别名
MAX_UPLOAD_DURATION_SECONDS = UPLOAD_MAX_DURATION_SECONDS
MAX_UPLOAD_SAMPLES = UPLOAD_MAX_SAMPLES
MAX_BASE64_DURATION_SECONDS = BASE64_MAX_DURATION_SECONDS
POINTS_PER_REVOLUTION = 64
# 一次核定中，上传落盘后允许实际读取的 PCM 字节总上限：1 MiB
MAX_PCM_BYTES_READ = 1 << 20
MAX_PCM_FRAMES_READ = MAX_PCM_BYTES_READ // SAMPLE_WIDTH


class WavValidationError(ValueError):
    """WAV 不符合输入约定。带稳定错误码与可选详情。"""

    def __init__(self, code: str, message: str,
                 details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


def read_pcm16_wav(data: bytes, *,
                   max_samples: int = MAX_SAMPLES) -> np.ndarray:
    """读取并校验 WAV，返回 float64 单声道样本，幅度归一化到 [-1, 1]。

    ``max_samples`` 按时长渠道传入：base64 建单为
    :data:`BASE64_MAX_SAMPLES`（10 秒），上传为
    :data:`UPLOAD_MAX_SAMPLES`（20 分钟）。
    """
    if not data:
        raise WavValidationError("audio_empty", "未收到 WAV 内容。")
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            if wf.getcomptype() != "NONE":
                raise WavValidationError(
                    "wav_not_pcm",
                    f"仅支持未压缩 PCM WAV，当前压缩类型为 {wf.getcompname()!r}。")
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            frame_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except WavValidationError:
        raise
    except (wave.Error, EOFError, Exception) as exc:  # noqa: BLE001
        raise WavValidationError(
            "wav_unreadable", f"WAV 解析失败：{exc}") from exc

    if n_channels != CHANNELS:
        raise WavValidationError(
            "wav_not_mono",
            f"仅支持单声道 WAV，当前为 {n_channels} 声道。")
    if sample_width != SAMPLE_WIDTH:
        raise WavValidationError(
            "wav_not_pcm16",
            f"仅支持 PCM16（16-bit）WAV，当前采样位宽为 "
            f"{8 * sample_width}-bit。")
    if frame_rate != SAMPLE_RATE:
        raise WavValidationError(
            "wav_bad_sample_rate",
            f"仅支持 {SAMPLE_RATE} Hz 采样率，当前为 {frame_rate} Hz。")

    frame_size = n_channels * sample_width
    actual_frames = len(raw) // frame_size if frame_size else 0
    if actual_frames < n_frames:
        # 头部/data chunk 声明的帧数大于实际 PCM 负载：文件被截断。
        # 无论缺失部分是否落在本次取样范围内，都必须拒绝。
        missing = n_frames - actual_frames
        raise WavValidationError(
            "wav_truncated",
            "WAV 实际帧数少于头部声明：声明 "
            f"{n_frames} 帧，实际仅能读到约 {actual_frames} 帧，"
            f"缺少至少 {missing} 帧；请重新上传完整录音。",
            {"declared_frames": int(n_frames),
             "actual_frames": int(actual_frames),
             "missing_frames": int(missing)})

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if samples.size > max_samples:
        limit_seconds = max_samples / SAMPLE_RATE
        raise WavValidationError(
            "wav_too_long",
            f"音频至多 {limit_seconds:g} 秒（{max_samples} 个采样点），"
            f"实际约 {samples.size / SAMPLE_RATE:.2f} 秒"
            f"（{samples.size} 点）。",
            {"max_samples": int(max_samples),
             "limit_seconds": limit_seconds,
             "actual_samples": int(samples.size)})
    if samples.size == 0:
        raise WavValidationError("audio_empty", "WAV 中没有音频采样帧。")
    return samples


# ---------- 每转 64 点线性重采样（全量/按需共用的唯一算式） ----------

def resample_coordinates(d: int, revolutions: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 (目标位置 t, 下取整序号 j_clamped)。

    与旧实现 ``np.arange(N) * (d / N)`` 完全一致；``j`` 已钳到
    ``d-1``，保证段尾不越界取到下一个脉冲点。
    """
    n_out = POINTS_PER_REVOLUTION * revolutions
    target_pos = np.arange(n_out, dtype=np.float64) * (d / n_out)
    floor_idx = np.floor(target_pos).astype(np.int64)
    jc = np.minimum(floor_idx, d - 1)
    return target_pos, jc


def resample_linear_64(
        d: int,
        revolutions: int,
        get_samples: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """用线性插值把长度 ``d`` 的段重采样到 ``64*revolutions`` 点。

    ``get_samples(local_indices)`` 返回段内局部样点序号对应的 float
    样本值（全量解码时是 ndarray 花式索引，磁盘取样时是范围读取后的
    映射索引）。两条路径因此逐位一致。
    """
    if revolutions not in (1, 2):
        raise ValueError("revolutions 只能是 1 或 2")
    if d <= 0:
        return np.zeros(0, dtype=np.float64)

    target_pos, jc = resample_coordinates(d, revolutions)
    lo = np.asarray(get_samples(jc), dtype=np.float64)
    hi_idx = np.minimum(jc + 1, d - 1)
    hi = np.asarray(get_samples(hi_idx), dtype=np.float64)
    # 与 numpy.interp 内部相同的结合顺序：lo + (hi-lo) * (t - floor(t))。
    frac = target_pos - jc.astype(np.float64)
    return lo + (hi - lo) * frac


def energy_ratio_of_resampled(resampled: np.ndarray,
                              revolutions: int,
                              order: int) -> float:
    """对已重采样序列去均值、FFT，求目标阶次双谱线能量占比。"""
    n_out = POINTS_PER_REVOLUTION * revolutions
    if resampled.size == 0:
        return 0.0
    resampled = resampled.astype(np.float64, copy=False)
    resampled = resampled - resampled.mean()
    spectrum = np.fft.fft(resampled, n=n_out)
    power = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
    total_energy = float(power.sum())
    if total_energy <= 0.0:
        return 0.0

    target_bin = order * revolutions  # = order / (1/revs)，见模块说明
    target_energy = float(power[target_bin] + power[n_out - target_bin])
    ratio = target_energy / total_energy
    # 浮点误差可能产生 ±1e-16 级越界，夹回数学区间 [0, 1]。
    if ratio < 0.0:
        return 0.0
    if ratio > 1.0:
        return 1.0
    return ratio


def energy_ratio_for_revs(segment: np.ndarray,
                          revolutions: int,
                          order: int) -> float:
    """单个间隔段在指定转数假设下的目标阶次能量占比。

    零能量（如数字静音）返回 0.0。全量内存解码路径使用。
    """
    d = int(segment.shape[0])
    if d <= 0:
        return 0.0

    def _take(idx: np.ndarray) -> np.ndarray:
        return segment[idx]

    resampled = resample_linear_64(d, revolutions, _take)
    return energy_ratio_of_resampled(resampled, revolutions, order)


# 让 `from app.audio import PcmRangeReader` 等写法也可用，
# 同时避免 audio <-> wav_source 的顶层循环导入。
_LAZY_WAV_SOURCE_NAMES = {
    "PcmRangeReader", "WavPcmReader", "RangedWavReader", "WavReader",
    "WavHeader", "open_pcm_reader", "open_wav_reader",
    "coalesce_spans", "plan_sampling_reads", "execute_read_plan",
    "stencil_indices",
}


def __getattr__(name: str):
    if name in _LAZY_WAV_SOURCE_NAMES:
        from . import wav_source
        return getattr(wav_source, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
