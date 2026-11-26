"""新口径验收：

* multipart 可上传至多 20 分钟 16k/单声道/PCM16 WAV，base64 仍限 10 秒；
* 磁盘暂存 + 按需取数，上传后 PCM 读取合计 ≤ 1 MiB（含 100 间隔最坏布局）；
* 每转 64 点线性重采样、段尾不碰下一个脉冲点；
* 按需取样的得分上下界/判定/漏脉冲见证与全量解码完全一致；
* 报告沿用原始样点号；改锁仅凭报告重算；
* 实际帧数少于 WAV 声明时，即使缺在取样范围外也 422 且不落报告。
"""

from __future__ import annotations

import base64
import io
import json
import os
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio import (BASE64_MAX_SAMPLES, MAX_PCM_BYTES_READ,
                       UPLOAD_MAX_SAMPLES, energy_ratio_for_revs,
                       read_pcm16_wav)
from app.main import create_app
from app.service import AssessmentService
from app.solver import solve_bounds
from app.wav_source import (PcmRangeReader, coalesce_spans,
                            plan_sampling_reads, stencil_indices)

SR = 16_000
TWENTY_MIN_FRAMES = 20 * 60 * SR  # 19_200_000


# ---------------------------------------------------------------------------
# WAV 构造辅助
# ---------------------------------------------------------------------------

def wav_from_float(samples: np.ndarray, *, sample_rate: int = SR) -> bytes:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def write_long_tail_wav(path: str, total_frames: int = TWENTY_MIN_FRAMES
                        ) -> tuple[list[int], list[int]]:
    """写一个长 WAV，只在最尾部放 6 间隔、真值 [1,2,1,1,2,1] 的强 3 阶信号。"""
    truth = [1, 2, 1, 1, 2, 1]
    samples_per_rev = 4000
    lengths = [r * samples_per_rev for r in truth]
    tail_len = sum(lengths)
    assert tail_len <= total_frames
    lead = total_frames - tail_len

    rng = np.random.default_rng(424242)
    chunks = []
    for i, (rt, d) in enumerate(zip(truth, lengths)):
        n = np.arange(d)
        sig = 0.22 * np.sin(2 * np.pi * 1 * rt * n / d)
        amp = 0.9 if i in (1, 4) else 0.10
        sig += amp * np.sin(2 * np.pi * 3 * rt * n / d + 0.7)
        sig += 0.02 * rng.standard_normal(d)
        sig /= max(1.0, np.max(np.abs(sig)) / 0.95)
        chunks.append(sig.astype(np.float64))
    tail = np.concatenate(chunks)
    tail_pcm = (np.clip(tail, -1, 1) * 32767).astype("<i2").tobytes()

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        zero_chunk = np.zeros(1_000_000, dtype="<i2").tobytes()
        remaining = lead
        while remaining > 0:
            take = min(remaining, 1_000_000)
            if take == 1_000_000:
                wf.writeframes(zero_chunk)
            else:
                wf.writeframes(np.zeros(take, dtype="<i2").tobytes())
            remaining -= take
        wf.writeframes(tail_pcm)

    pulses = [lead]
    for d in lengths:
        pulses.append(pulses[-1] + d)
    return pulses, lengths


@pytest.fixture()
def client(tmp_path):
    app = create_app(data_dir=str(tmp_path / "data"),
                     staging_dir=str(tmp_path / "stage"))
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def long_wav_path(tmp_path_factory):
    d = tmp_path_factory.mktemp("longaudio")
    path = str(d / "twenty_min_tail.wav")
    write_long_tail_wav(path)
    return path


def _tail_form(pulses, **over):
    data = {"pulse_samples": json.dumps(pulses),
            "total_revolutions": "8",
            "speed_diff_limit_rpm": "30",
            "order": "3", "threshold": "0.5"}
    data.update(over)
    return data


# ---------------------------------------------------------------------------
# 1) 插值算式与全量 np.interp 参考逐位一致
# ---------------------------------------------------------------------------

def test_stencil_resample_matches_full_numpy_interp_bitwise():
    rng = np.random.default_rng(20261126)
    for _ in range(300):
        d = int(rng.integers(1, 120_000))
        seg = rng.standard_normal(d) * 0.4
        for revs in (1, 2):
            n = 64 * revs
            target = np.arange(n, dtype=np.float64) * (d / n)
            ref = np.interp(target, np.arange(d, dtype=np.float64), seg)
            got = energy_ratio_for_revs  # noqa: F841 (ensure import used)
            from app.audio import resample_linear_64
            out = resample_linear_64(d, revs, lambda idx, s=seg: s[idx])
            assert out.shape == ref.shape
            assert np.array_equal(out, ref)


@pytest.mark.parametrize("seed", range(20))
def test_sampled_disk_features_match_full_decode(seed, tmp_path):
    """随机多间隔 WAV：磁盘按需取数 vs 全量解码，得分/见证必须一致。"""
    rng = np.random.default_rng(seed)
    m = int(rng.integers(1, 9))
    lengths = [int(x) for x in rng.integers(200, 30_000, size=m)]
    pulses = [0]
    for d in lengths:
        pulses.append(pulses[-1] + d)
    total = pulses[-1]

    chunks = []
    for i, d in enumerate(lengths):
        n = np.arange(d)
        rt = int(rng.choice([1, 2]))
        sig = 0.3 * np.sin(2 * np.pi * rng.integers(1, 5) * rt * n / d)
        sig += 0.02 * rng.standard_normal(d)
        chunks.append(sig)
    samples = np.concatenate(chunks)
    wav = wav_from_float(samples)
    wav_path = tmp_path / "case.wav"
    wav_path.write_bytes(wav)

    order = int(rng.integers(1, 9))
    # 全量解码参考
    full = read_pcm16_wav(wav, max_samples=UPLOAD_MAX_SAMPLES)
    svc = AssessmentService(store=None)  # type: ignore[arg-type]
    _, ratios_full, _ = svc._compute_interval_features(full, pulses, order)

    # 磁盘按需路径
    with PcmRangeReader(path=str(wav_path)) as reader:
        spans, _ = plan_sampling_reads(pulses)
        from app.wav_source import execute_read_plan, make_abs_indexer
        flat, starts, offsets = execute_read_plan(reader, spans)
        indexer = make_abs_indexer(flat, starts, offsets)
        _, ratios_disk, _ = svc._compute_interval_features_sampled(
            indexer, pulses, order)
        assert reader.pcm_bytes_read <= MAX_PCM_BYTES_READ

    for a, b in zip(ratios_full, ratios_disk):
        assert a[1] == pytest.approx(b[1], abs=1e-14)
        assert a[2] == pytest.approx(b[2], abs=1e-14)

    R = int(rng.integers(m, 2 * m + 1))
    delta = float(rng.choice([0.0, 30.0, 400.0, 1e6]))
    ref = solve_bounds(lengths=lengths, ratios=ratios_full,
                       total_revolutions=R, speed_diff_limit_rpm=delta,
                       locks={})
    disk = solve_bounds(lengths=lengths, ratios=ratios_disk,
                        total_revolutions=R, speed_diff_limit_rpm=delta,
                        locks={})
    assert disk.feasible == ref.feasible
    if ref.feasible:
        assert disk.lower_score == pytest.approx(ref.lower_score, abs=1e-12)
        assert disk.upper_score == pytest.approx(ref.upper_score, abs=1e-12)
        assert disk.lower_missed == ref.lower_missed
        assert disk.upper_missed == ref.upper_missed


# ---------------------------------------------------------------------------
# 2) 100 间隔铺满 20 分钟：读取预算最坏布局
# ---------------------------------------------------------------------------

def test_hundred_intervals_across_twenty_min_read_budget(tmp_path):
    n_frames = UPLOAD_MAX_SAMPLES
    path = tmp_path / "zeros20m.wav"
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        # 分块写零，避免大数组
        chunk = np.zeros(1_000_000, dtype="<i2").tobytes()
        remaining = n_frames
        while remaining > 0:
            take = min(remaining, 1_000_000)
            wf.writeframes(chunk if take == 1_000_000
                           else np.zeros(take, dtype="<i2").tobytes())
            remaining -= take

    step = n_frames // 100  # 每间隔 192000 帧
    pulses = [i * step for i in range(101)]
    pulses[-1] = n_frames

    spans, plan = plan_sampling_reads(pulses)
    assert plan["within_budget"]
    assert plan["planned_bytes"] <= MAX_PCM_BYTES_READ

    with PcmRangeReader(path=str(path)) as reader:
        for s, e in spans:
            reader.read_frames(s, e)
        assert reader.pcm_bytes_read <= MAX_PCM_BYTES_READ
        assert reader.bytes_read == reader.pcm_bytes_read
        assert reader.pcm_frames_read <= MAX_PCM_BYTES_READ // 2


def test_coalesce_spans_hard_budget_never_exceeded():
    rng = np.random.default_rng(7)
    # 大量相距很远的小跨度 + 随机近邻
    spans = []
    pos = 0
    for _ in range(500):
        gap = int(rng.integers(0, 200_000))
        pos += gap
        width = int(rng.integers(1, 60))
        spans.append((pos, pos + width))
        pos += width
    merged, stats = coalesce_spans(spans, merge_gap_frames=4096)
    assert stats["planned_bytes"] <= MAX_PCM_BYTES_READ
    total = sum(e - s for s, e in merged) * 2
    assert total == stats["planned_bytes"]
    # 合并后跨度必须覆盖每个原始跨度
    for s, e in spans:
        assert any(ms <= s and e <= me for ms, me in merged)


# ---------------------------------------------------------------------------
# 3) API：20 分钟长录音尾段建单，且与全量解码一致
# ---------------------------------------------------------------------------

def test_api_long_recording_tail_order_matches_full_decode(
        client, long_wav_path):
    # 与 write_long_tail_wav 同一构造参数的脉冲几何
    truth = [1, 2, 1, 1, 2, 1]
    lengths = [r * 4000 for r in truth]
    lead = TWENTY_MIN_FRAMES - sum(lengths)
    pulses = [lead]
    for d in lengths:
        pulses.append(pulses[-1] + d)

    with open(long_wav_path, "rb") as fh:
        r = client.post(
            "/api/v1/assessments",
            files={"audio": ("twenty_min.wav", fh, "audio/wav")},
            data=_tail_form(pulses))
    assert r.status_code == 201, r.text
    body = r.json()

    # 报告沿用原始样点号（约 1916 万的大序号，而不是从 0 重排）
    assert body["pulse_samples"] == pulses
    assert body["interval_details"][0]["start_sample"] == lead
    assert body["audio"]["sample_count"] == TWENTY_MIN_FRAMES
    assert body["audio"]["sample_index_basis"] == \
        "original_wav_frame_numbers"

    # 读取预算与统计字段
    stats = body["sampling"]
    assert stats["pcm_bytes_read"] <= MAX_PCM_BYTES_READ
    assert stats["within_read_budget"] is True
    assert body["pcm_bytes_read"] <= MAX_PCM_BYTES_READ
    assert body["audio"]["pcm_bytes_read"] <= MAX_PCM_BYTES_READ

    # 见证与结论
    assert body["status"] == "recommend_investigate"
    assert body["lower_endpoint"]["assignment_revolutions"] == truth
    assert body["lower_endpoint"]["missed_pulse_intervals"] == [1, 4]

    # 与全量解码计算一致
    full = read_pcm16_wav(open(long_wav_path, "rb").read(),
                          max_samples=UPLOAD_MAX_SAMPLES)
    svc = client.app.state.service
    _, ratios, _ = svc._compute_interval_features(full, pulses, 3)
    expected = solve_bounds(
        lengths=lengths, ratios=ratios, total_revolutions=8,
        speed_diff_limit_rpm=30.0, locks={})
    assert body["score_lower"] == pytest.approx(expected.lower_score, abs=1e-12)
    assert body["score_upper"] == pytest.approx(expected.upper_score, abs=1e-12)
    assert body["lower_missed_pulse_intervals"] == expected.lower_missed
    assert body["upper_missed_pulse_intervals"] == expected.upper_missed

    # 暂存文件请求结束即清理
    stage = client.app.state.staging_dir
    leftovers = [f for f in os.listdir(stage) if f.endswith(".wav")]
    assert leftovers == []


def test_api_hundred_intervals_budget(client, long_wav_path):
    """100 间隔铺满 20 分钟也能建单且读取 ≤1MiB（总转数取 150 保证可行）。"""
    n = TWENTY_MIN_FRAMES
    step = n // 100
    pulses = [i * step for i in range(101)]
    pulses[-1] = n
    with open(long_wav_path, "rb") as fh:
        r = client.post(
            "/api/v1/assessments",
            files={"audio": ("long.wav", fh, "audio/wav")},
            data={"pulse_samples": json.dumps(pulses),
                  "total_revolutions": "150",
                  "speed_diff_limit_rpm": "1000000",
                  "order": "1", "threshold": "0.9"})
    assert r.status_code == 201, r.text
    b = r.json()
    assert b["interval_count"] == 100
    assert b["sampling"]["pcm_bytes_read"] < MAX_PCM_BYTES_READ
    assert b["sampling"]["within_read_budget"] is True


# ---------------------------------------------------------------------------
# 4) 截断拒绝：缺在取样范围外也拒绝，且不生成报告
# ---------------------------------------------------------------------------

def test_truncated_wav_rejected_even_when_missing_outside_sampling(client):
    # 完整 8 秒，然后砍掉后半 4 秒 PCM（头部仍声明 8 秒）
    full = wav_from_float(np.zeros(SR * 8, dtype=np.float64))
    # data 负载从 44 字节头开始；砍 4 秒 = 128000 字节
    truncated = full[: len(full) - SR * 4 * 2]

    before = client.get("/api/v1/assessments").json()["count"]
    r = client.post(
        "/api/v1/assessments",
        files={"audio": ("trunc.wav", truncated, "audio/wav")},
        data={"pulse_samples": "[0,4000,8000]",  # 全在头 0.5s
              "total_revolutions": "2",
              "speed_diff_limit_rpm": "100000",
              "order": "1", "threshold": "0.2"})
    assert r.status_code == 422
    body = r.json()
    assert body["code"] == "wav_truncated"
    assert body["detail"]["declared_frames"] == SR * 8
    assert body["detail"]["actual_frames"] < SR * 8

    after = client.get("/api/v1/assessments").json()
    assert after["count"] == before  # 没有为该请求生成报告


def test_truncated_file_source_rejected_in_reader(tmp_path):
    full = wav_from_float(np.zeros(SR * 6))
    p = tmp_path / "t.wav"
    p.write_bytes(full[: len(full) - SR * 2 * 2])
    with pytest.raises(Exception) as ei:
        PcmRangeReader(path=str(p))
    assert getattr(ei.value, "code", "") == "wav_truncated"


# ---------------------------------------------------------------------------
# 5) 20 分钟上限本身
# ---------------------------------------------------------------------------

def test_upload_over_twenty_minutes_rejected(client):
    n = UPLOAD_MAX_SAMPLES + 1
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(np.zeros(n, dtype="<i2").tobytes())
    r = client.post(
        "/api/v1/assessments",
        files={"audio": ("too_long.wav", buf.getvalue(), "audio/wav")},
        data={"pulse_samples": "[0,100]", "total_revolutions": "1",
              "speed_diff_limit_rpm": "100", "order": "1",
              "threshold": "0.2"})
    assert r.status_code == 422
    assert r.json()["code"] == "wav_too_long"


def test_base64_limit_constant_is_ten_seconds():
    assert BASE64_MAX_SAMPLES == 160_000
    assert UPLOAD_MAX_SAMPLES == 19_200_000


def test_typed_upload_endpoint_accepts_over_ten_seconds(client):
    # 12 秒静音 + 两个脉冲：超过 base64 的 10s 上限，但 multipart 合法
    wav = wav_from_float(np.zeros(12 * SR, dtype=np.float64))
    r = client.post(
        "/api/v1/assessments/upload",
        files={"audio": ("twelve.wav", wav, "audio/wav")},
        data={"pulse_samples": json.dumps([0, SR, 2 * SR]),
              "total_revolutions": "2",
              "speed_diff_limit_rpm": "100000",
              "order": "1", "threshold": "0.2"})
    assert r.status_code == 201, r.text
    b = r.json()
    assert b["audio"]["sample_count"] == 12 * SR
    assert b["sampling"]["submission"] == "multipart_upload"
    assert b["sampling"]["duration_limit_seconds"] == 1200.0


# ---------------------------------------------------------------------------
# 6) 长录音报告改锁仅凭报告重算
# ---------------------------------------------------------------------------

def test_lock_recompute_on_long_tail_report(client, long_wav_path):
    truth = [1, 2, 1, 1, 2, 1]
    lead = TWENTY_MIN_FRAMES - 8 * 4000
    pulses = [lead]
    for d in [r * 4000 for r in truth]:
        pulses.append(pulses[-1] + d)

    with open(long_wav_path, "rb") as fh:
        r = client.post(
            "/api/v1/assessments",
            files={"audio": ("long.wav", fh, "audio/wav")},
            data=_tail_form(pulses, speed_diff_limit_rpm="400",
                            threshold="0.0"))
    assert r.status_code == 201, r.text
    aid = r.json()["assessment_id"]
    upper_assignment = r.json()["upper_endpoint"]["assignment_revolutions"]
    upper_score = r.json()["upper_endpoint"]["score"]

    locks = [{"interval": i, "revolutions": rr}
             for i, rr in enumerate(upper_assignment)]
    r = client.put(f"/api/v1/assessments/{aid}/locks",
                   json={"locks": locks})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["revision"] == 2
    assert b["score_lower"] == pytest.approx(upper_score, abs=1e-12)
    assert b["score_upper"] == pytest.approx(upper_score, abs=1e-12)
    # 重算后取样统计仍随报告保留
    assert b["sampling"]["within_read_budget"] is True
