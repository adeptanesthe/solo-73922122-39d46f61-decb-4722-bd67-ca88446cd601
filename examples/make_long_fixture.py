#!/usr/bin/env python3
"""生成长录音尾段建单 + 截断拒绝演示所需的 WAV 与元数据。

产出（默认目录 examples/generated/）：

* ``long_tail_case.wav``   —— 默认完整 20 分钟 16k/单声道/PCM16 长录音，
  只有最尾部 6 个间隔（真值 [1,2,1,1,2,1]，总转数 8）含强 3 阶成分，
  脉冲样点号在 1900 万量级（原始 WAV 帧号，不重排）；
* ``long_tail_meta.json``  —— 脉冲点、请求参数、全量解码参考上下界；
* ``truncated_case.wav``   —— 头部声明 8 秒、文件尾部被砍 4 秒的截断 WAV，
  演示脉冲全在取样范围内、缺失在取样范围外仍被拒绝；
* ``truncated_meta.json``。

用法（仓库根目录）：
    .venv/bin/python examples/make_long_fixture.py
    LONG_DEMO_SECONDS=90 .venv/bin/python examples/make_long_fixture.py
"""

from __future__ import annotations

import json
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.audio import (SAMPLE_RATE, UPLOAD_MAX_DURATION_SECONDS,  # noqa: E402
                       energy_ratio_for_revs)
from app.solver import solve_bounds  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "generated")

TRUTH = [1, 2, 1, 1, 2, 1]
SAMPLES_PER_REV = 4000
ORDER = 3


def tail_audio():
    lengths = [r * SAMPLES_PER_REV for r in TRUTH]
    rng = np.random.default_rng(20261127)
    chunks = []
    for i, (rt, d) in enumerate(zip(TRUTH, lengths)):
        n = np.arange(d, dtype=np.float64)
        sig = 0.22 * np.sin(2 * np.pi * 1 * rt * n / d)
        amp = 0.9 if i in (1, 4) else 0.10
        sig += amp * np.sin(2 * np.pi * ORDER * rt * n / d + 0.7)
        sig += 0.02 * rng.standard_normal(d)
        sig /= max(1.0, np.max(np.abs(sig)) / 0.95)
        chunks.append(sig)
    return np.concatenate(chunks), lengths


def write_long_wav(path: str, total_frames: int, tail: np.ndarray) -> None:
    lead = total_frames - tail.shape[0]
    tail_pcm = (np.clip(tail, -1, 1) * 32767.0).astype("<i2").tobytes()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        chunk_frames = 1_000_000
        zero = np.zeros(chunk_frames, dtype="<i2").tobytes()
        remaining = lead
        while remaining > 0:
            take = min(remaining, chunk_frames)
            if take == chunk_frames:
                wf.writeframes(zero)
            else:
                wf.writeframes(np.zeros(take, dtype="<i2").tobytes())
            remaining -= take
        wf.writeframes(tail_pcm)


def write_pcm_wav(path: str, pcm: np.ndarray) -> None:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.astype("<i2").tobytes())


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    seconds = float(os.getenv(
        "LONG_DEMO_SECONDS", str(UPLOAD_MAX_DURATION_SECONDS)))
    total_frames = int(seconds * SAMPLE_RATE)
    tail, lengths = tail_audio()
    tail_len = tail.shape[0]
    if total_frames < tail_len + SAMPLE_RATE:
        total_frames = tail_len + SAMPLE_RATE

    long_path = os.path.join(OUT_DIR, "long_tail_case.wav")
    write_long_wav(long_path, total_frames, tail)

    lead = total_frames - tail_len
    pulses = [lead]
    for d in lengths:
        pulses.append(pulses[-1] + d)

    # 参考上下界：对尾段间隔做全量 FFT（与解码整个 WAV 后切片完全相同）
    ratios = [{1: energy_ratio_for_revs(
                    tail[sum(lengths[:i]):sum(lengths[:i + 1])], 1, ORDER),
               2: energy_ratio_for_revs(
                    tail[sum(lengths[:i]):sum(lengths[:i + 1])], 2, ORDER)}
              for i in range(len(lengths))]
    strict = solve_bounds(lengths=lengths, ratios=ratios,
                          total_revolutions=sum(TRUTH),
                          speed_diff_limit_rpm=30.0, locks={})
    loose = solve_bounds(lengths=lengths, ratios=ratios,
                         total_revolutions=sum(TRUTH),
                         speed_diff_limit_rpm=400.0, locks={})

    meta = {
        "wav_path": long_path,
        "duration_seconds": total_frames / SAMPLE_RATE,
        "total_frames": total_frames,
        "file_bytes": os.path.getsize(long_path),
        "pulse_samples": pulses,
        "total_revolutions": sum(TRUTH),
        "order": ORDER,
        "truth_assignment": TRUTH,
        "expected_strict": {
            "speed_diff_limit_rpm": 30.0,
            "threshold": 0.5,
            "score_lower": strict.lower_score,
            "score_upper": strict.upper_score,
            "missed": strict.lower_missed,
            "status": "recommend_investigate",
        },
        "expected_loose": {
            "speed_diff_limit_rpm": 400.0,
            "threshold": round((loose.lower_score + loose.upper_score) / 2, 4),
            "score_lower": loose.lower_score,
            "score_upper": loose.upper_score,
            "lower_missed": loose.lower_missed,
            "upper_missed": loose.upper_missed,
        },
    }
    with open(os.path.join(OUT_DIR, "long_tail_meta.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    # ---- 截断 WAV：完整 8s 写出后砍掉末尾 4s 的 PCM ----
    full_seconds = 8
    pcm = np.zeros(full_seconds * SAMPLE_RATE, dtype="<i2")
    trunc_path = os.path.join(OUT_DIR, "truncated_case.wav")
    buf_path = trunc_path + ".full.wav"
    write_pcm_wav(buf_path, pcm)
    raw = open(buf_path, "rb").read()
    chopped = raw[: len(raw) - 4 * SAMPLE_RATE * 2]  # 砍 4 秒 PCM
    with open(trunc_path, "wb") as fh:
        fh.write(chopped)
    os.unlink(buf_path)

    trunc_meta = {
        "wav_path": trunc_path,
        "declared_frames": full_seconds * SAMPLE_RATE,
        "chopped_to_bytes": len(chopped),
        "actual_frames_approx": (len(chopped) - 44) // 2,
        # 脉冲全在头 0.5s；缺失的 4~8s 在取样范围之外
        "pulse_samples": [0, 4000, 8000],
        "total_revolutions": 2,
        "speed_diff_limit_rpm": 100000,
        "order": 1,
        "threshold": 0.2,
        "expected_code": "wav_truncated",
    }
    with open(os.path.join(OUT_DIR, "truncated_meta.json"), "w",
              encoding="utf-8") as fh:
        json.dump(trunc_meta, fh, ensure_ascii=False, indent=2)

    print(f"长录音: {long_path}")
    print(f"  时长 {meta['duration_seconds']:.1f}s / "
          f"{total_frames} 帧 / {meta['file_bytes'] / 1048576:.1f} MiB")
    print(f"  尾段原始脉冲样点号: {pulses}")
    print(f"  严格 Δ=30 参考得分: {strict.lower_score:.15f}, "
          f"漏脉冲 {strict.lower_missed}")
    print(f"截断样本: {trunc_path} (声明 {full_seconds}s，实际约 4s)")


if __name__ == "__main__":
    main()
