#!/usr/bin/env bash
# 长录音尾段建单 + 截断拒绝 的真实 HTTP 演示。
#
# 前置：服务已启动，例如
#   docker compose up --build
# 或本地
#   DATA_DIR=/tmp/order-audit-data .venv/bin/uvicorn app.main:app --port 8000
#
# 用法：
#   bash examples/long_tail_examples.sh [BASE_URL]
# 可选：
#   LONG_DEMO_SECONDS=90 bash examples/long_tail_examples.sh ...   # 不生成满 20 分钟
set -u

BASE_URL="${1:-${BASE_URL:-http://127.0.0.1:8000}}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="python3"
GEN_DIR="$HERE/generated"
mkdir -p "$GEN_DIR"

echo "==[0] 生成长录音 / 截断 WAV 与元数据 =="
LONG_DEMO_SECONDS="${LONG_DEMO_SECONDS:-1200}" \
  "$PYTHON_BIN" "$HERE/make_long_fixture.py"
META="$GEN_DIR/long_tail_meta.json"
TMETA="$GEN_DIR/truncated_meta.json"

jfield() {
  "$PYTHON_BIN" - "$1" "$2" <<'PY'
import json, sys
path, expr = sys.argv[1], sys.argv[2]
with open(path, encoding="utf-8") as fh:
    data = json.load(fh)
print(eval("data" + expr, {"__builtins__": {}}, {"data": data}))  # noqa: S307
PY
}

hr() { echo; echo "------------------------------------------------------------"; }

hr; echo "==[1] 健康检查 =="
curl -sS "$BASE_URL/health" | "$PYTHON_BIN" -m json.tool

PULSES="$(jfield "$META" "['pulse_samples']")"
ORDER="$(jfield "$META" "['order']")"
TOTAL_R="$(jfield "$META" "['total_revolutions']")"
LIMIT="$(jfield "$META" "['expected_strict']['speed_diff_limit_rpm']")"
TH="$(jfield "$META" "['expected_strict']['threshold']")"

hr; echo "==[2] 建单前报告数量 =="
COUNT_BEFORE="$(curl -sS "$BASE_URL/api/v1/assessments" | "$PYTHON_BIN" -c 'import json,sys;print(json.load(sys.stdin)["count"])')"
echo "count_before=$COUNT_BEFORE"

hr; echo "==[3] multipart 上传完整长录音，按尾部原始样点号建单 =="
echo "脉冲样点号: $PULSES"
curl -sS -X POST "$BASE_URL/api/v1/assessments" \
  -F "audio=@$GEN_DIR/long_tail_case.wav;type=audio/wav" \
  -F "pulse_samples=$PULSES" \
  -F "total_revolutions=$TOTAL_R" \
  -F "speed_diff_limit_rpm=$LIMIT" \
  -F "order=$ORDER" \
  -F "threshold=$TH" \
  -o "$GEN_DIR/resp_long_tail.json" -w "HTTP %{http_code}  上传耗时 %{time_total}s\n"

"$PYTHON_BIN" - "$GEN_DIR/resp_long_tail.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
if "assessment_id" not in d:
    print("建单失败：", json.dumps(d, ensure_ascii=False)[:800])
    sys.exit(1)
s = d["sampling"]
print("assessment_id =", d["assessment_id"])
print("sample_count  =", d["audio"]["sample_count"],
      f"({d['audio']['duration_seconds']:.1f}s)")
print("status        =", d["status"], "/", d["status_label_zh"])
print(f"bounds        = [{d['score_lower']:.15f}, {d['score_upper']:.15f}]")
print("assignment    =", d["lower_endpoint"]["assignment_revolutions"])
print("missed        =", d["lower_endpoint"]["missed_pulse_intervals"])
print("PCM read      =", s["pcm_bytes_read"], "bytes "
      f"({s['pcm_bytes_read']/1024:.1f} KiB), "
      "read_calls =", s["read_calls"],
      "ranges =", s["executed_read_ranges"],
      "within_1MiB =", s["within_read_budget"])
PY
LONG_ID="$(jfield "$GEN_DIR/resp_long_tail.json" "['assessment_id']")"

hr; echo "==[4] 与全量解码整个 WAV 的结果逐项核对 =="
"$PYTHON_BIN" - "$GEN_DIR/long_tail_case.wav" "$GEN_DIR/resp_long_tail.json" <<'PY'
import json, sys
sys.path.insert(0, ".")
from app.audio import read_pcm16_wav, UPLOAD_MAX_SAMPLES
from app.service import AssessmentService
from app.solver import solve_bounds

wav_path, resp_path = sys.argv[1], sys.argv[2]
resp = json.load(open(resp_path, encoding="utf-8"))
pulses = resp["pulse_samples"]
order = resp["order"]
full = read_pcm16_wav(open(wav_path, "rb").read(),
                      max_samples=UPLOAD_MAX_SAMPLES)
svc = AssessmentService(store=None)
lengths, ratios, _ = svc._compute_interval_features(full, pulses, order)
exp = solve_bounds(lengths=lengths, ratios=ratios,
                   total_revolutions=resp["total_revolutions"],
                   speed_diff_limit_rpm=resp["speed_diff_limit_rpm"],
                   locks={})
checks = {
    "score_lower": abs(resp["score_lower"] - exp.lower_score) <= 1e-12,
    "score_upper": abs(resp["score_upper"] - exp.upper_score) <= 1e-12,
    "lower_missed": resp["lower_missed_pulse_intervals"] == exp.lower_missed,
    "upper_missed": resp["upper_missed_pulse_intervals"] == exp.upper_missed,
    "verdict": resp["status"] == (
        "recommend_investigate" if exp.lower_score + 1e-12 >= resp["threshold"]
        else "pending_verification"),
}
print("full-decode lower =", f"{exp.lower_score:.15f}",
      "upper =", f"{exp.upper_score:.15f}",
      "missed =", exp.lower_missed, exp.upper_missed)
for k, ok in checks.items():
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} 一致")
if not all(checks.values()):
    sys.exit(2)
PY

hr; echo "==[5] 凭报告改锁重算（把 1、4 锁为漏脉冲 2 转）=="
curl -sS -X PUT "$BASE_URL/api/v1/assessments/$LONG_ID/locks" \
  -H "Content-Type: application/json" \
  -d '{"locks":[{"interval":1,"revolutions":2},{"interval":4,"revolutions":2}]}' \
  -o "$GEN_DIR/resp_long_locked.json" -w "HTTP %{http_code}\n"
"$PYTHON_BIN" - "$GEN_DIR/resp_long_locked.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print("revision =", d["revision"], "| lock_map =", d["lock_map"],
      "| status =", d["status_label_zh"])
print(f"bounds = [{d['score_lower']:.15f}, {d['score_upper']:.15f}]")
PY

hr; echo "==[6] 上传截断 WAV（声明 8s / 实际约 4s，缺失在取样范围外；应 422 wav_truncated）=="
TPULSES="$(jfield "$TMETA" "['pulse_samples']")"
TR="$(jfield "$TMETA" "['total_revolutions']")"
TLIM="$(jfield "$TMETA" "['speed_diff_limit_rpm']")"
TORD="$(jfield "$TMETA" "['order']")"
TTH="$(jfield "$TMETA" "['threshold']")"
curl -sS -X POST "$BASE_URL/api/v1/assessments" \
  -F "audio=@$GEN_DIR/truncated_case.wav;type=audio/wav" \
  -F "pulse_samples=$TPULSES" \
  -F "total_revolutions=$TR" \
  -F "speed_diff_limit_rpm=$TLIM" \
  -F "order=$TORD" \
  -F "threshold=$TTH" \
  -o "$GEN_DIR/resp_truncated.json" -w "HTTP %{http_code}\n"
"$PYTHON_BIN" - "$GEN_DIR/resp_truncated.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
detail = d.get("detail", {})
print("code    =", d.get("code"))
print("message =", d.get("message"))
print("declared_frames =", detail.get("declared_frames"),
      "actual_frames =", detail.get("actual_frames"),
      "missing =", detail.get("missing_frames"))
assert d.get("code") == "wav_truncated", "截断请求必须以 wav_truncated 拒绝"
PY

hr; echo "==[7] 截断请求没有生成报告（数量只比步骤 2 多 1，即长录音那一单）=="
COUNT_AFTER="$(curl -sS "$BASE_URL/api/v1/assessments" | "$PYTHON_BIN" -c 'import json,sys;print(json.load(sys.stdin)["count"])')"
echo "count_before=$COUNT_BEFORE  count_after=$COUNT_AFTER"
if [ "$COUNT_AFTER" -ne "$((COUNT_BEFORE + 1))" ]; then
  echo "报告数量增量异常：期望 +1（仅长录音单），实际 +$((COUNT_AFTER - COUNT_BEFORE))"
  exit 3
fi
echo "PASS: 截断请求未落报告"

hr; echo "长录音尾段建单 + 截断拒绝演示完成。"
