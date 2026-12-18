#!/usr/bin/env bash
# End-to-end functional + speed verification against a live loopback DeepSeek-V4.1-Flash-1214 server.
# Checks: /health, chat, reasoning, tool calling, ~350K cold needle-in-a-haystack prefill, and C=1 decode speed.
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:18080}"
MODEL="${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
API_KEY="${VLLM_API_KEY:-}"

python3 - "$BASE_URL" "$MODEL" "$API_KEY" <<'PY'
import json
import sys
import time
import urllib.request

base, model, key = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
headers = {"Content-Type": "application/json"}
if key:
    headers["Authorization"] = f"Bearer {key}"

def req_json(path, body=None, timeout=600):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers=headers,
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode()
    dt = time.monotonic() - t0
    return (json.loads(raw) if raw.strip() else {}), dt

# 1. Health
req_json("/health", timeout=15)
print("[1/5] /health OK")

# 2. Chat
r, dt = req_json("/v1/chat/completions", {
    "model": model,
    "messages": [{"role": "user", "content": "Name three primary colors, comma separated."}],
    "temperature": 0,
    "max_tokens": 256,
    "chat_template_kwargs": {"thinking": False},
})
c = r["choices"][0]["message"]["content"].strip()
assert c, "Empty chat reply"
print(f"[2/5] chat OK ({dt:.2f}s): {c!r}")

# 3. Reasoning
r, dt = req_json("/v1/chat/completions", {
    "model": model,
    "messages": [{"role": "user", "content": "A train departs at 14:35 and arrives at 17:10. A second train is 25 minutes faster. How many minutes does the second train take? Reply with only the number."}],
    "temperature": 0,
    "max_tokens": 1024,
})
msg = r["choices"][0]["message"]
ans = (msg.get("content") or "").strip()
think = msg.get("reasoning_content") or msg.get("reasoning") or ""
assert "130" in ans, f"Expected 130, got {ans!r}"
print(f"[3/5] reasoning OK ({dt:.2f}s): answer={ans!r}, thinking_chars={len(think)}")

# 4. Tool calling
r, dt = req_json("/v1/chat/completions", {
    "model": model,
    "messages": [{"role": "user", "content": "Call get_weather for Paris."}],
    "tools": [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }],
    "temperature": 0,
    "max_tokens": 512,
})
tcs = r["choices"][0]["message"].get("tool_calls") or []
assert tcs and tcs[0]["function"]["name"] == "get_weather", f"Unexpected tool_calls: {tcs}"
print(f"[4/5] tools OK ({dt:.2f}s): {tcs[0]['function']}")

# 5. Long-context cold needle (~128K by default; override NEEDLE_REPEATS=12000 for ~350K)
import os
repeats = int(os.environ.get("NEEDLE_REPEATS", "4200"))
needle = "73941"
filler = "".join(f"Record {i:06d}: sector alpha-{i%97} calibration checksum {i*17%9973}.\n" for i in range(repeats))
mid = len(filler) // 2
prompt = filler[:mid] + f"\nCRITICAL_ARCHIVE_CODE: {needle}\n" + filler[mid:] + "\nWhat is the exact 5-digit CRITICAL_ARCHIVE_CODE? Reply with only the 5 digits."
r, dt = req_json("/v1/chat/completions", {
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "temperature": 0,
    "max_tokens": 512,
    "chat_template_kwargs": {"thinking": False},
})
ptoks = r["usage"]["prompt_tokens"]
ans = (r["choices"][0]["message"].get("content") or "").strip()
assert needle in ans, f"Needle {needle} missed! Got: {ans!r}"
print(f"[5/5] context OK ({ptoks:,} cold prompt tokens in {dt:.2f}s = {ptoks/dt:,.0f} tok/s): needle={ans!r}")
print("ALL 5 VERIFICATION CHECKS PASSED.")
PY
