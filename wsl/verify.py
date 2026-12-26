#!/usr/bin/env python3
"""
End-to-end empirical verification & benchmark suite for llama-server on
HP ZBook Fury (64GB RAM, 16GB RTX PRO 4000 Blackwell).

Uses only Python standard library (zero pip installs required).
Verifies:
  1. CUDA GPU detection & zero FlashAttention/OOM fallback warnings in server logs
  2. /health and /v1/models OpenAI-compatible endpoints
  3. Traceback debugging completes with finish_reason == "stop" (no cutoff mid-thought)
  4. Native Jinja OpenAI tool_calls round-trip parses cleanly (for Roo Code & OpenCode)
  5. Prompt-eval and decode throughput (tok/s)
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


def http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 180) -> Tuple[int, Dict[str, Any], float]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed = time.perf_counter() - t0
            return resp.status, json.loads(raw), elapsed
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        elapsed = time.perf_counter() - t0
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return e.code, body, elapsed


def extract_tps(resp: Dict[str, Any], elapsed: float) -> Tuple[Optional[float], Optional[float]]:
    """Return (prompt_tps, decode_tps) from llama-server/Basalt timings or usage fallback."""
    timings = resp.get("timings")
    if isinstance(timings, dict):
        p_tps = timings.get("prompt_per_second")
        g_tps = timings.get("predicted_per_second")
        if g_tps is not None:
            return (float(p_tps) if p_tps is not None else None, float(g_tps))
    usage = resp.get("usage")
    if isinstance(usage, dict) and elapsed > 0:
        comp = usage.get("completion_tokens")
        if comp:
            return (None, float(comp) / elapsed)
    return (None, None)


def run_bench_only(base_url: str, model: str, long_prompt: bool = False) -> int:
    # Measure realistic TTFT (streaming first token) + decode speed on a ~1.5k token prompt when long_prompt=True
    filler = ""
    if long_prompt:
        filler = (
            "\n".join(
                f"def handler_{i}(x: int, y: int) -> int: return (x * {i + 3} + y) ^ {i}"
                for i in range(95)
            )
            + "\n\n"
        )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Be concise. Do not think at length."},
            {
                "role": "user",
                "content": (
                    f"{filler}Write a 15-line Python function implementing binary search with type hints."
                ),
            },
        ],
        "max_tokens": 160,
        "temperature": 0.2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        t0 = time.perf_counter()
        ttft = None
        chunks = 0
        prompt_tps = None
        gen_tps = None
        with urllib.request.urlopen(req, timeout=180) as resp:
            if resp.status != 200:
                print("0.0 999.0 0.0")
                return 1
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except Exception:
                    continue
                timings = ev.get("timings")
                if isinstance(timings, dict):
                    if timings.get("prompt_per_second") is not None:
                        prompt_tps = float(timings["prompt_per_second"])
                    if timings.get("predicted_per_second") is not None:
                        gen_tps = float(timings["predicted_per_second"])
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        chunks += 1
        total = time.perf_counter() - t0
        if ttft is None:
            ttft = total
        if gen_tps is None:
            decode_sec = max(0.05, total - ttft)
            gen_tps = chunks / decode_sec
        if long_prompt:
            print(f"{gen_tps:.2f} {ttft:.2f} {(prompt_tps or 0.0):.1f}")
        else:
            print(f"{gen_tps:.2f}")
        return 0
    except Exception:
        print("0.0 999.0 0.0" if long_prompt else "0.0")
        return 1


def check_gpu_and_log(log_file: Optional[str]) -> List[str]:
    issues: List[str] = []
    print("\n[1/4] GPU & Server Log Inspection")
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
        print(f"      GPU: {out}")
    except Exception as e:
        issues.append(f"nvidia-smi unavailable: {e}")

    if log_file and os.path.isfile(log_file):
        with open(log_file, "r", encoding="utf-8", errors="replace") as f:
            log_text = f.read()
        if any(tok in log_text for tok in ("CUDA", "ggml_cuda", "basalt", "Blackwell", "sm_120")):
            print("      [OK] GPU backend active in server log.")
        else:
            issues.append("Server log does not mention CUDA/Basalt backend; verify GPU offload is active.")
        if "converting K and V to f16 instead" in log_text:
            issues.append(
                "FlashAttention quantized KV fallback detected! Rebuild llama.cpp with -DGGML_CUDA_FA_ALL_QUANTS=ON."
            )
        else:
            print("      [OK] No FlashAttention quantized-KV fallback warnings.")
        if "cudaMalloc failed" in log_text or "out of memory" in log_text.lower():
            issues.append("Memory allocation error found in server log; run 'fury-llm tune' or '--auto-fit'.")
    elif log_file:
        print(f"      [INFO] Log file not found at {log_file} (skipping log scan).")
    return issues


def check_endpoints(base_url: str, expected_model: str) -> List[str]:
    issues: List[str] = []
    print("\n[2/4] Server Health & /v1/models")
    status, health, _ = http_json(f"{base_url}/health", timeout=10)
    is_healthy = status == 200 and (
        health.get("status") == "ok" or health.get("loaded") is True or "ok" in str(health).lower()
    )
    if not is_healthy:
        issues.append(f"/health returned HTTP {status}: {health}")
        return issues
    print(f"      [OK] /health -> {health}")

    status, models, _ = http_json(f"{base_url}/v1/models", timeout=10)
    ids = [m.get("id") for m in models.get("data", []) if isinstance(m, dict)]
    if status != 200:
        issues.append(f"/v1/models returned HTTP {status}: {models}")
    elif expected_model not in ids:
        issues.append(f"Expected model alias '{expected_model}' not in /v1/models: {ids}")
    else:
        print(f"      [OK] /v1/models advertises '{expected_model}' ({ids})")
    return issues


def check_traceback_completion(base_url: str, model: str) -> List[str]:
    issues: List[str] = []
    print("\n[3/4] Traceback Debugging & Non-Truncation Check (max_tokens=4096)")
    traceback_prompt = (
        "Here is a small Python snippet and traceback. Explain the root cause in 2 sentences "
        "and provide the exact fixed function.\n\n"
        "```python\n"
        "def load_port(cfg: dict) -> int:\n"
        "    return int(cfg['server']['port'])\n"
        "```\n\n"
        "Traceback (most recent call last):\n"
        "  File \"app.py\", line 14, in <module>\n"
        "    port = load_port({'server': None})\n"
        "  File \"app.py\", line 2, in load_port\n"
        "    return int(cfg['server']['port'])\n"
        "TypeError: 'NoneType' object is not subscriptable\n"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a concise debugging assistant."},
            {"role": "user", "content": traceback_prompt},
        ],
        "max_tokens": 4096,
        "temperature": 0.6,
    }
    status, body, elapsed = http_json(f"{base_url}/v1/chat/completions", payload, timeout=180)
    if status != 200:
        issues.append(f"Chat completion failed (HTTP {status}): {body}")
        return issues

    choice = body.get("choices", [{}])[0]
    finish_reason = choice.get("finish_reason")
    msg = choice.get("message", {})
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    p_tps, g_tps = extract_tps(body, elapsed)

    print(f"      finish_reason:    {finish_reason}")
    print(f"      reasoning chars:  {len(reasoning)}")
    print(f"      answer chars:     {len(content)}")
    print(f"      wall time:        {elapsed:.1f}s")
    if p_tps is not None:
        print(f"      prompt eval:      {p_tps:.1f} tok/s")
    if g_tps is not None:
        print(f"      decode speed:     {g_tps:.1f} tok/s")

    if finish_reason != "stop":
        issues.append(
            f"Response was truncated (finish_reason='{finish_reason}' instead of 'stop')! "
            "Check reasoning budget / max_tokens."
        )
    if len(content) < 40:
        issues.append(
            f"Final answer content is unexpectedly empty/short ({len(content)} chars). "
            "Model may have exhausted budget inside <think>."
        )
    if g_tps is not None and g_tps < 8.0:
        issues.append(
            f"Decode speed is unusually slow ({g_tps:.1f} tok/s). "
            "Verify Blackwell sm_120 CUDA build and run 'fury-llm tune'."
        )
    if not issues:
        preview = content.splitlines()[0][:100]
        print(f"      [OK] Clean stop with answer preview: {preview!r}")
    return issues


def check_tool_calling(base_url: str, model: str) -> List[str]:
    issues: List[str] = []
    print("\n[4/4] OpenAI Tool-Calling Round-Trip Check (Roo Code / OpenCode compatibility)")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a coding agent. Always use the provided tools to inspect files before answering.",
            },
            {
                "role": "user",
                "content": "A crash happened in src/server.py around line 42. Read src/server.py first.",
            },
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read the contents of a file in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative path to the file"}
                        },
                        "required": ["path"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "max_tokens": 4096,
        "temperature": 0.4,
    }
    status, body, elapsed = http_json(f"{base_url}/v1/chat/completions", payload, timeout=180)
    if status != 200:
        issues.append(f"Tool-call completion failed (HTTP {status}): {body}")
        return issues

    choice = body.get("choices", [{}])[0]
    finish_reason = choice.get("finish_reason")
    msg = choice.get("message", {})
    tool_calls = msg.get("tool_calls") or []

    print(f"      finish_reason:    {finish_reason} ({elapsed:.1f}s)")
    if not tool_calls:
        issues.append(
            f"Model returned NO structured tool_calls (finish_reason={finish_reason}, "
            f"content={(msg.get('content') or '')[:160]!r}). Ensure --jinja is enabled."
        )
        return issues

    first = tool_calls[0]
    fn = first.get("function", {})
    fn_name = fn.get("name")
    raw_args = fn.get("arguments", "{}")
    try:
        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except Exception as e:
        issues.append(f"Tool call arguments are invalid JSON ({raw_args!r}): {e}")
        return issues

    print(f"      tool_call:        {fn_name}({parsed_args})")
    if fn_name != "read_file":
        issues.append(f"Expected tool 'read_file', got {fn_name!r}")
    elif "server.py" not in str(parsed_args.get("path", "")):
        issues.append(f"Expected path containing 'server.py', got {parsed_args!r}")
    else:
        print("      [OK] Structured OpenAI tool_call parsed cleanly.")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify local llama-server for Fury coding stack")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="local-coder")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--ttft-bench", action="store_true")
    args = parser.parse_args()

    if args.bench_only or args.ttft_bench:
        return run_bench_only(args.base_url.rstrip("/"), args.model, long_prompt=args.ttft_bench)

    print("================================================================")
    print("  Fury Local Coding Stack Verification")
    print(f"  Endpoint: {args.base_url} | Model alias: {args.model}")
    print("================================================================")

    all_issues: List[str] = []
    all_issues.extend(check_gpu_and_log(args.log_file))
    all_issues.extend(check_endpoints(args.base_url.rstrip("/"), args.model))

    if not any("/health" in x for x in all_issues):
        all_issues.extend(check_traceback_completion(args.base_url.rstrip("/"), args.model))
        all_issues.extend(check_tool_calling(args.base_url.rstrip("/"), args.model))

    print("\n================================================================")
    if all_issues:
        print(f"  VERIFICATION FAILED ({len(all_issues)} issue(s)):")
        for issue in all_issues:
            print(f"    - {issue}")
        print("================================================================")
        return 1
    else:
        print("  ALL CHECKS PASSED: Blackwell CUDA + non-truncated reasoning + OpenAI tool calls!")
        print("================================================================")
        return 0


if __name__ == "__main__":
    sys.exit(main())
