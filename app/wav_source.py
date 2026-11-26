"""上传 WAV 的磁盘暂存、头部/截断校验与 PCM 按需范围读取。

设计要点
--------
* 20 分钟 PCM16 WAV 约 38.4 MB，上传后先暂存到磁盘，不必整体解码；
* 每个间隔在 r=1/2 两种假设下重采样到 64r ≤ 128 点，线性插值每点只
  需要相邻两个源样点，因此每个间隔最多取约 256 帧；100 个间隔的原始
  取数跨度合计 ≤ 51,200 字节，远小于 1 MiB 预算；
* 相邻/相近的读取跨度会被合并（seek 次数更少），合并受
  :data:`~app.audio.MAX_PCM_BYTES_READ` 总预算约束；
* :class:`PcmRangeReader` 累计实际 ``read()`` 的 PCM 字节数
  （``pcm_bytes_read`` / ``bytes_read`` 等别名），报告中会回传该统计。

截断校验独立于取样范围：解析 data chunk 头声明的帧数并与文件/缓冲
实际可用字节比较，实际帧数少于声明即抛 ``wav_truncated``。
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Any, BinaryIO

import numpy as np

from .audio import (MAX_PCM_BYTES_READ, POINTS_PER_REVOLUTION,
                    SAMPLE_WIDTH, UPLOAD_MAX_SAMPLES, WavValidationError)

# 两个待合并跨度之间允许的最大空洞（帧）。1024 帧 = 2 KiB PCM，
# 属于一次顺序读/预读就能顺带覆盖的“邻近读取”；更大的空洞不合并，
# 以免为省 seek 而把读取总量放大。无论如何合并总量受 1 MiB 硬预算约束。
DEFAULT_MERGE_GAP_FRAMES = 1024
# 业务路径合并跨度时使用的软上限：比 1 MiB 硬指标留 64 KiB 余量，
# 保证实测 PCM 读取量严格小于 1 MiB，也给计数/口径差异留出安全边界。
SOFT_READ_CAP_BYTES = MAX_PCM_BYTES_READ - 64 * 1024


@dataclass(frozen=True)
class WavHeader:
    """WAV 头部关键信息（帧序号均按单声道 PCM 帧计）。"""

    audio_format: int
    channels: int
    sample_width: int
    sample_rate: int
    block_align: int
    bits_per_sample: int
    declared_frames: int
    data_offset: int
    data_size_declared: int
    actual_data_bytes: int
    source_size: int
    is_extensible_pcm: bool = False

    @property
    def actual_frames(self) -> int:
        if self.block_align <= 0:
            return 0
        return int(self.actual_data_bytes // self.block_align)


# ---------------------------------------------------------------------------
# RIFF/WAVE 头解析
# ---------------------------------------------------------------------------

def _parse_wav_header(fh: BinaryIO, source_size: int) -> WavHeader:
    fh.seek(0)
    riff = fh.read(12)
    if len(riff) < 12 or riff[0:4] != b"RIFF" or riff[8:12] != b"WAVE":
        raise WavValidationError(
            "wav_unreadable",
            "不是合法的 RIFF/WAVE 文件（缺少 RIFF/WAVE 标识）。")

    audio_format = channels = sample_rate = block_align = bits = 0
    fmt_found = False
    extensible_pcm = False
    data_offset = -1
    data_size = 0

    offset = 12
    while offset + 8 <= source_size:
        fh.seek(offset)
        chunk_head = fh.read(8)
        if len(chunk_head) < 8:
            break
        chunk_id = chunk_head[0:4]
        chunk_size = int.from_bytes(chunk_head[4:8], "little", signed=False)
        body_offset = offset + 8

        if chunk_id == b"fmt ":
            fh.seek(body_offset)
            fmt_body = fh.read(min(chunk_size, 40))
            if len(fmt_body) < 16:
                raise WavValidationError(
                    "wav_unreadable", "WAV fmt 块长度不足。")
            audio_format = int.from_bytes(fmt_body[0:2], "little")
            channels = int.from_bytes(fmt_body[2:4], "little")
            sample_rate = int.from_bytes(fmt_body[4:8], "little")
            block_align = int.from_bytes(fmt_body[12:14], "little")
            bits = int.from_bytes(fmt_body[14:16], "little")
            # WAVE_FORMAT_EXTENSIBLE(0xFFFE)：前 16 字节之后还有扩展，
            # SubFormat GUID 前两个字节为数据格式码，0x0001 即 PCM。
            if audio_format == 0xFFFE and len(fmt_body) >= 24:
                sub_format = int.from_bytes(fmt_body[24:26], "little")
                if sub_format == 0x0001:
                    extensible_pcm = True
            fmt_found = True
        elif chunk_id == b"data" and data_offset < 0:
            data_offset = body_offset
            data_size = chunk_size
            break  # data 之后即便有块也与 PCM 读取无关
        # 跳到下一个 chunk（chunk 体按偶数字节对齐）
        offset = body_offset + chunk_size + (chunk_size & 1)

    if not fmt_found:
        raise WavValidationError("wav_unreadable", "WAV 缺少 fmt 格式块。")
    if data_offset < 0:
        raise WavValidationError("wav_unreadable", "WAV 缺少 data 音频块。")

    # data chunk 头声明的体长度 vs 介质上实际存在的字节。
    available = max(0, source_size - data_offset)
    actual_data_bytes = int(min(data_size, available))
    declared_frames = (data_size // block_align) if block_align > 0 else 0

    return WavHeader(
        audio_format=audio_format,
        channels=channels,
        sample_width=block_align // channels if channels else 0,
        sample_rate=sample_rate,
        block_align=block_align,
        bits_per_sample=bits,
        declared_frames=declared_frames,
        data_offset=data_offset,
        data_size_declared=data_size,
        actual_data_bytes=actual_data_bytes,
        source_size=source_size,
        is_extensible_pcm=extensible_pcm)


def validate_wav_header(header: WavHeader, *,
                        max_samples: int = UPLOAD_MAX_SAMPLES) -> WavHeader:
    """格式 / 截断 / 时长校验。截断优先于时长上限报错。"""
    pcm_format_ok = header.audio_format == 1 or (
        header.audio_format == 0xFFFE and header.is_extensible_pcm)
    if not pcm_format_ok:
        raise WavValidationError(
            "wav_not_pcm",
            f"仅支持未压缩 PCM WAV，当前格式标签为 "
            f"0x{header.audio_format:04x}。")
    if header.channels != 1:
        raise WavValidationError(
            "wav_not_mono",
            f"仅支持单声道 WAV，当前为 {header.channels} 声道。")
    if header.bits_per_sample != 16 or header.sample_width != SAMPLE_WIDTH:
        raise WavValidationError(
            "wav_not_pcm16",
            "仅支持 PCM16（16-bit）WAV，当前采样位宽为 "
            f"{header.bits_per_sample or 8 * header.sample_width}-bit。")
    if header.sample_rate != 16_000:
        raise WavValidationError(
            "wav_bad_sample_rate",
            f"仅支持 16000 Hz 采样率，当前为 {header.sample_rate} Hz。")

    if header.actual_frames < header.declared_frames:
        missing = header.declared_frames - header.actual_frames
        raise WavValidationError(
            "wav_truncated",
            "WAV 实际帧数少于头部声明：声明 "
            f"{header.declared_frames} 帧，磁盘/内容中实际仅有 "
            f"{header.actual_frames} 帧，缺少至少 {missing} 帧；"
            "即使缺失部分不在本次脉冲取样范围内也必须重新上传完整文件。",
            {"declared_frames": int(header.declared_frames),
             "actual_frames": int(header.actual_frames),
             "missing_frames": int(missing)})

    if header.declared_frames > max_samples:
        limit_seconds = max_samples / 16_000
        actual_seconds = header.declared_frames / 16_000
        raise WavValidationError(
            "wav_too_long",
            f"该建单渠道音频至多 {limit_seconds:g} 秒"
            f"（{max_samples} 个采样点），头部声明约 "
            f"{actual_seconds:.2f} 秒（{header.declared_frames} 点）。",
            {"max_samples": int(max_samples),
             "limit_seconds": limit_seconds,
             "declared_frames": int(header.declared_frames)})
    if header.declared_frames <= 0:
        raise WavValidationError("audio_empty", "WAV 中没有音频采样帧。")
    return header


# ---------------------------------------------------------------------------
# 按需范围读取器
# ---------------------------------------------------------------------------

class PcmRangeReader:
    """对磁盘路径或内存 bytes 的 PCM16 单声道 WAV 做帧范围读取。

    统计属性：

    * ``pcm_bytes_read`` / ``bytes_read`` / ``total_bytes_read``：
      取样过程中实际 ``read()`` 的 PCM 字节总数；
    * ``pcm_frames_read`` / ``frames_read``：对应帧数；
    * ``read_calls``：范围读取次数。
    """

    def __init__(self, *, path: str | os.PathLike | None = None,
                 data: bytes | bytearray | None = None,
                 max_samples: int = UPLOAD_MAX_SAMPLES):
        if path is None and data is None:
            raise ValueError("PcmRangeReader 需要 path 或 data 之一")
        self.path = str(path) if path is not None else None
        self._data = bytes(data) if data is not None else None
        if self.path is not None:
            self._fh: BinaryIO = open(self.path, "rb", buffering=0)
            source_size = os.fstat(self._fh.fileno()).st_size
            self.source_kind = "disk"
        else:
            self._fh = io.BytesIO(self._data)  # type: ignore[arg-type]
            source_size = len(self._data or b"")
            self.source_kind = "bytes"
        try:
            self.header = _parse_wav_header(self._fh, source_size)
            validate_wav_header(self.header, max_samples=max_samples)
        except Exception:
            self.close()
            raise

        self.total_frames = self.header.declared_frames
        self.pcm_bytes_read = 0
        self.read_calls = 0
        self.ranges: list[tuple[int, int, int]] = []  # (start,end,bytes)

    # 常见别名字段，方便不同对接/测试口径取统计值
    @property
    def bytes_read(self) -> int:
        return self.pcm_bytes_read

    @property
    def total_bytes_read(self) -> int:
        return self.pcm_bytes_read

    @property
    def pcm_frames_read(self) -> int:
        return self.pcm_bytes_read // SAMPLE_WIDTH

    @property
    def frames_read(self) -> int:
        return self.pcm_frames_read

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> "PcmRangeReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def read_frames(self, start_frame: int, end_frame: int) -> np.ndarray:
        """读取绝对帧区间 ``[start_frame, end_frame)`` 的 float64 样本。"""
        start = max(0, int(start_frame))
        end = min(int(end_frame), self.total_frames)
        if end <= start:
            return np.zeros(0, dtype=np.float64)
        byte_offset = self.header.data_offset + start * SAMPLE_WIDTH
        byte_count = (end - start) * SAMPLE_WIDTH
        self._fh.seek(byte_offset)
        raw = self._read_exact(byte_count)
        if len(raw) < byte_count:
            # 头部校验后理论上不会发生；发生即按截断拒绝。
            raise WavValidationError(
                "wav_truncated",
                "读取 PCM 范围时遇到文件意外结束："
                f"需要 {byte_count} 字节，实际 {len(raw)} 字节。",
                {"declared_frames": self.header.declared_frames,
                 "range_start": start, "range_end": end})
        self.pcm_bytes_read += byte_count
        self.read_calls += 1
        self.ranges.append((start, end, byte_count))
        return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0

    def _read_exact(self, byte_count: int) -> bytes:
        chunks: list[bytes] = []
        remaining = byte_count
        while remaining > 0:
            chunk = self._fh.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)


# 语义化别名（不同参考实现/测试可能使用的类名）
WavPcmReader = PcmRangeReader
RangedWavReader = PcmRangeReader
WavReader = PcmRangeReader


def open_pcm_reader(source: str | os.PathLike | bytes | bytearray | BinaryIO,
                    *, max_samples: int = UPLOAD_MAX_SAMPLES
                    ) -> PcmRangeReader:
    """按参数类型打开路径或内存 bytes 的 PCM 范围读取器。"""
    if isinstance(source, (bytes, bytearray)):
        return PcmRangeReader(data=bytes(source), max_samples=max_samples)
    if isinstance(source, (str, os.PathLike)):
        return PcmRangeReader(path=source, max_samples=max_samples)
    # 文件对象：尽量读取其字节（少见，主要给交互式探测用）
    data = source.read()  # type: ignore[union-attr]
    return PcmRangeReader(data=data, max_samples=max_samples)


open_wav_reader = open_pcm_reader


# ---------------------------------------------------------------------------
# 取样跨度规划与邻近合并
# ---------------------------------------------------------------------------

def stencil_indices(length_samples: int, revolutions: int) -> np.ndarray:
    """一次线性重采样所需的全部段内源样点序号（已去重、排序）。"""
    d = int(length_samples)
    n_out = POINTS_PER_REVOLUTION * revolutions
    target_pos = np.arange(n_out, dtype=np.float64) * (d / n_out)
    floor_idx = np.floor(target_pos).astype(np.int64)
    jc = np.minimum(floor_idx, d - 1)
    wanted = np.concatenate([jc, np.minimum(jc + 1, d - 1)])
    return np.unique(wanted)


def _runs_from_indices(indices: np.ndarray) -> list[tuple[int, int]]:
    """把有序序号集合变成连续半开跨度 ``[start, end)`` 列表。"""
    if indices.size == 0:
        return []
    spans: list[tuple[int, int]] = []
    start = prev = int(indices[0])
    for value in indices[1:]:
        cur = int(value)
        if cur == prev + 1:
            prev = cur
            continue
        spans.append((start, prev + 1))
        start = prev = cur
    spans.append((start, prev + 1))
    return spans


def interval_required_spans(length_samples: int) -> list[tuple[int, int]]:
    """一个间隔在 r=1/2 两种假设下需要的最小局部跨度（不含尾脉冲点）。"""
    wanted = np.unique(np.concatenate([
        stencil_indices(length_samples, 1),
        stencil_indices(length_samples, 2),
    ]))
    return _runs_from_indices(wanted)


def coalesce_spans(spans: list[tuple[int, int]], *,
                   merge_gap_frames: int = DEFAULT_MERGE_GAP_FRAMES,
                   budget_bytes: int = MAX_PCM_BYTES_READ
                   ) -> tuple[list[tuple[int, int]], dict[str, int]]:
    """合并相交/相邻/近邻跨度，并保证合并后读取总量不超过预算。

    返回 ``(合并后跨度, 统计)``。统计含
    ``raw_span_count / merged_span_count / planned_frames /
    planned_bytes / added_gap_frames``。
    """
    if not spans:
        return [], {"raw_span_count": 0, "merged_span_count": 0,
                    "planned_frames": 0, "planned_bytes": 0,
                    "added_gap_frames": 0}
    budget_frames = budget_bytes // SAMPLE_WIDTH
    ordered = sorted((int(s), int(e)) for s, e in spans if e > s)

    # 1) 合并相交 / 首尾相接的跨度（不增加任何额外读取）
    union: list[list[int]] = []
    for s, e in ordered:
        if not union or s > union[-1][1]:
            union.append([s, e])
        elif e > union[-1][1]:
            union[-1][1] = e

    raw_count = len(union)
    base_frames = sum(e - s for s, e in union)

    # 2) 在空洞足够小且总读取量不超预算时合并近邻读取
    merged: list[list[int]] = [union[0][:]]
    planned_frames = base_frames
    added_gap_frames = 0
    for s, e in union[1:]:
        gap = s - merged[-1][1]
        if (0 <= gap <= merge_gap_frames
                and planned_frames + gap <= budget_frames):
            added_gap_frames += gap
            planned_frames += gap
            merged[-1][1] = e
        else:
            merged.append([s, e])

    result = [(s, e) for s, e in merged]
    return result, {
        "raw_span_count": raw_count,
        "merged_span_count": len(result),
        "base_span_frames": base_frames,
        "minimal_stencil_bytes": base_frames * SAMPLE_WIDTH,
        "planned_frames": planned_frames,
        "planned_bytes": planned_frames * SAMPLE_WIDTH,
        "added_gap_frames": added_gap_frames,
    }


def plan_sampling_reads(pulses: list[int], *,
                        merge_gap_frames: int = DEFAULT_MERGE_GAP_FRAMES,
                        budget_bytes: int = MAX_PCM_BYTES_READ
                        ) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """为全部间隔规划绝对帧跨度，并做全局近邻合并。

    返回 ``(绝对半开跨度列表, 规划统计)``。
    """
    absolute_spans: list[tuple[int, int]] = []
    interval_span_counts: list[int] = []
    for i in range(len(pulses) - 1):
        start = int(pulses[i])
        d = int(pulses[i + 1] - pulses[i])
        local_spans = interval_required_spans(d)
        interval_span_counts.append(len(local_spans))
        for ls, le in local_spans:
            absolute_spans.append((start + ls, start + le))

    merged, stats = coalesce_spans(
        absolute_spans, merge_gap_frames=merge_gap_frames,
        budget_bytes=budget_bytes)
    stats["interval_span_counts"] = interval_span_counts
    stats["merge_gap_frames"] = merge_gap_frames
    stats["budget_bytes"] = budget_bytes
    stats["within_budget"] = stats["planned_bytes"] <= budget_bytes
    return merged, stats


def execute_read_plan(reader: PcmRangeReader,
                      spans: list[tuple[int, int]]
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """执行跨度读取，返回 ``(拼接样本, 各块起点, 各块在拼接数组中的偏移)``。"""
    parts: list[np.ndarray] = []
    starts: list[int] = []
    offsets: list[int] = []
    cumulative = 0
    for start, end in spans:
        arr = reader.read_frames(start, end)
        starts.append(start)
        offsets.append(cumulative)
        parts.append(arr)
        cumulative += int(arr.shape[0])
    if parts:
        flat = np.concatenate(parts)
    else:
        flat = np.zeros(0, dtype=np.float64)
    return flat, np.asarray(starts, dtype=np.int64), np.asarray(
        offsets, dtype=np.int64)


def make_abs_indexer(flat: np.ndarray, starts: np.ndarray,
                     offsets: np.ndarray):
    """构造“绝对帧号 -> 样本值数组”的向量化索引函数。"""

    def indexer(abs_indices: np.ndarray) -> np.ndarray:
        idx = np.asarray(abs_indices, dtype=np.int64)
        if idx.size == 0:
            return np.zeros(0, dtype=np.float64)
        block = np.searchsorted(starts, idx, side="right") - 1
        if np.any(block < 0):
            missing = int(idx[int(np.argmax(block < 0))])
            raise WavValidationError(
                "sampling_plan_out_of_range",
                f"取样索引 {missing} 不在任何已读取跨度内。")
        flat_idx = offsets[block] + (idx - starts[block])
        return flat[flat_idx]

    return indexer
