#!/usr/bin/env python3
"""
Minimal warm CPU OpenAI-compatible transcription server for Qwen3-ASR.

Supports two CPU backends (both 0 MB GPU VRAM so llama-server / Basalt keep all 16 GB):
  - c      (DEFAULT): antirez/qwen-asr compiled as libqwen_asr.so + OpenBLAS via ctypes.
                      Loads in ~1-2s via mmap safetensors (vs 20-40s ONNX graph compile)
                      and supports prompt biasing via qwen_set_prompt().
  - sherpa (FALLBACK): sherpa-onnx INT8 ONNX runtime.

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/audio/transcriptions   (also /audio/transcriptions and /inference)
"""

import argparse
import array
import ctypes
import ctypes.util
import email.parser
import email.policy
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

AudioSamples = Union["np.ndarray", List[float]]


def _pcm_bytes_to_float_samples(frames: bytes, sampwidth: int, channels: int, rate: int) -> Tuple[AudioSamples, int]:
    if np is not None:
        if sampwidth == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sampwidth == 1:
            arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)

        if rate != 16000 and arr.size > 0:
            target_len = max(1, int(round(arr.size * 16000.0 / rate)))
            x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)
            rate = 16000

        return np.ascontiguousarray(arr, dtype=np.float32), rate

    # Pure-stdlib fallback (zero numpy dependency)
    if sampwidth == 2:
        raw = array.array("h")
        raw.frombytes(frames)
        if sys.byteorder != "little":
            raw.byteswap()
        floats = [v / 32768.0 for v in raw]
    elif sampwidth == 4:
        raw = array.array("i")
        raw.frombytes(frames)
        if sys.byteorder != "little":
            raw.byteswap()
        floats = [v / 2147483648.0 for v in raw]
    elif sampwidth == 1:
        floats = [(b - 128) / 128.0 for b in frames]
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    if channels > 1:
        n = len(floats) // channels
        floats = [sum(floats[i * channels : (i + 1) * channels]) / channels for i in range(n)]

    if rate != 16000 and floats:
        src_len = len(floats)
        target_len = max(1, int(round(src_len * 16000.0 / rate)))
        step = src_len / float(target_len)
        resampled: List[float] = []
        for i in range(target_len):
            pos = i * step
            idx = int(pos)
            frac = pos - idx
            a = floats[idx]
            b = floats[min(idx + 1, src_len - 1)]
            resampled.append(a + (b - a) * frac)
        floats = resampled
        rate = 16000

    return floats, rate


def decode_audio_to_16k_float32(raw_bytes: bytes) -> Tuple[AudioSamples, int]:
    """Decode WAV directly via stdlib wave (using numpy if installed); fall back to ffmpeg."""
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                rate = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
            return _pcm_bytes_to_float_samples(frames, sampwidth, channels, rate)
        except Exception:
            pass

    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=raw_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Audio decode failed (ffmpeg rc={proc.returncode}): {err_msg}")
    return _pcm_bytes_to_float_samples(proc.stdout, 2, 1, 16000)


def parse_multipart(content_type: str, body: bytes) -> Tuple[Optional[bytes], Dict[str, str]]:
    """Parse multipart/form-data using Python stdlib email parser."""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(header + body)
    if not msg.is_multipart():
        return None, {}

    file_bytes: Optional[bytes] = None
    fields: Dict[str, str] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True)
        if payload is None:
            continue
        if name == "file":
            file_bytes = payload
        else:
            fields[name] = payload.decode("utf-8", errors="replace").strip()
    return file_bytes, fields


def clean_text(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"^.*?<asr_text>", "", text, flags=re.DOTALL).strip()
    return text


# ---------------------------------------------------------------------------
# Backend 1: Pure C antirez/qwen-asr (libqwen_asr.so + OpenBLAS, ~1-2s load)
# ---------------------------------------------------------------------------
class PureCQwenASR:
    def __init__(self, lib_path: Path, model_dir: Path, num_threads: int):
        os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
        os.environ["OMP_NUM_THREADS"] = str(num_threads)

        libc_name = ctypes.util.find_library("c") or "libc.so.6"
        self.libc = ctypes.CDLL(libc_name)
        self.libc.free.argtypes = [ctypes.c_void_p]
        self.libc.free.restype = None

        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.qwen_load.argtypes = [ctypes.c_char_p]
        self.lib.qwen_load.restype = ctypes.c_void_p
        self.lib.qwen_free.argtypes = [ctypes.c_void_p]
        self.lib.qwen_free.restype = None
        self.lib.qwen_transcribe_audio.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self.lib.qwen_transcribe_audio.restype = ctypes.c_void_p

        self._has_set_prompt = hasattr(self.lib, "qwen_set_prompt")
        if self._has_set_prompt:
            self.lib.qwen_set_prompt.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self.lib.qwen_set_prompt.restype = ctypes.c_int

        self._has_set_lang = hasattr(self.lib, "qwen_set_force_language")
        if self._has_set_lang:
            self.lib.qwen_set_force_language.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self.lib.qwen_set_force_language.restype = ctypes.c_int

        # Optional thread setter if exposed by antirez/qwen-asr
        if hasattr(self.lib, "qwen_set_threads"):
            self.lib.qwen_set_threads.argtypes = [ctypes.c_int]
            self.lib.qwen_set_threads.restype = None
            self.lib.qwen_set_threads(num_threads)

        print(
            f"[asr] Loading pure-C Qwen3-ASR ({lib_path.name}) from {model_dir} (threads={num_threads})...",
            flush=True,
        )
        t0 = time.perf_counter()
        self.ctx = self.lib.qwen_load(str(model_dir).encode("utf-8"))
        if not self.ctx:
            raise RuntimeError(f"qwen_load failed for {model_dir}")
        self.load_sec = time.perf_counter() - t0
        self._last_prompt = ""
        self._last_lang = ""
        print(f"[asr] Pure-C Qwen3-ASR loaded in {self.load_sec:.2f}s (0 MB VRAM).", flush=True)

    def transcribe(self, audio: AudioSamples, sample_rate: int, prompt: str = "", language: str = "") -> str:
        if sample_rate != 16000:
            raise ValueError(f"Expected 16000 Hz audio, got {sample_rate}")
        if self._has_set_prompt and prompt != self._last_prompt:
            self.lib.qwen_set_prompt(self.ctx, prompt.encode("utf-8") if prompt else b"")
            self._last_prompt = prompt
        if self._has_set_lang and language != self._last_lang:
            lang_arg = language.encode("utf-8") if language and language.lower() != "auto" else b""
            self.lib.qwen_set_force_language(self.ctx, lang_arg)
            self._last_lang = language

        if np is not None and isinstance(audio, np.ndarray):
            arr = np.ascontiguousarray(audio, dtype=np.float32)
            ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            n = int(arr.size)
        else:
            n = len(audio)
            c_arr = (ctypes.c_float * n)(*audio)
            ptr = c_arr

        out_ptr = self.lib.qwen_transcribe_audio(self.ctx, ptr, n)
        if not out_ptr:
            return ""
        try:
            raw = ctypes.cast(out_ptr, ctypes.c_char_p).value or b""
            return clean_text(raw.decode("utf-8", errors="replace"))
        finally:
            self.libc.free(out_ptr)

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.qwen_free(self.ctx)
            self.ctx = None


# ---------------------------------------------------------------------------
# Backend 2: sherpa-onnx INT8 fallback
# ---------------------------------------------------------------------------
def _find_model_file(model_dir: Path, candidates: Tuple[str, ...]) -> Path:
    for name in candidates:
        p = model_dir / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"None of {candidates} found in {model_dir}")


class SherpaQwenASR:
    def __init__(self, model_dir: Path, num_threads: int, max_total_len: int, max_new_tokens: int):
        import sherpa_onnx  # lazy import so pure-C mode needs zero sherpa_onnx

        conv_frontend = _find_model_file(model_dir, ("conv_frontend.onnx", "conv_frontend.int8.onnx"))
        encoder = _find_model_file(model_dir, ("encoder.int8.onnx", "encoder.onnx"))
        decoder = _find_model_file(model_dir, ("decoder.int8.onnx", "decoder.onnx"))
        tokenizer = model_dir / "tokenizer"
        if not tokenizer.is_dir():
            raise FileNotFoundError(f"Tokenizer directory not found at {tokenizer}")

        print(
            f"[asr] Loading sherpa-onnx Qwen3-ASR from {model_dir} (provider=cpu, threads={num_threads})...",
            flush=True,
        )
        t0 = time.perf_counter()
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(conv_frontend),
            encoder=str(encoder),
            decoder=str(decoder),
            tokenizer=str(tokenizer),
            num_threads=num_threads,
            sample_rate=16000,
            feature_dim=128,
            decoding_method="greedy_search",
            provider="cpu",
            max_total_len=max_total_len,
            max_new_tokens=max_new_tokens,
        )
        self.load_sec = time.perf_counter() - t0
        print(f"[asr] sherpa-onnx loaded in {self.load_sec:.2f}s (0 MB VRAM).", flush=True)

    def transcribe(self, audio: AudioSamples, sample_rate: int, prompt: str = "", language: str = "") -> str:
        stream = self.recognizer.create_stream()
        stream.accept_waveform(sample_rate, audio)
        self.recognizer.decode_stream(stream)
        return clean_text(stream.result.text)

    def close(self) -> None:
        pass


class ASRServerState:
    def __init__(self, backend, backend_name: str, model_id: str):
        self.backend = backend
        self.backend_name = backend_name
        self.model_id = model_id
        self.lock = threading.Lock()

    def transcribe(self, audio: AudioSamples, sample_rate: int, prompt: str = "", language: str = "") -> Tuple[str, float]:
        if len(audio) == 0:
            return "", 0.0
        t0 = time.perf_counter()
        with self.lock:
            text = self.backend.transcribe(audio, sample_rate, prompt=prompt, language=language)
        return text, (time.perf_counter() - t0) * 1000.0


def make_handler(state: ASRServerState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            sys.stdout.write(f"[asr] {self.address_string()} - {fmt % args}\n")
            sys.stdout.flush()

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def _send_text(self, code: int, text: str) -> None:
            raw = text.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/health"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": state.model_id,
                        "backend": state.backend_name,
                        "provider": "cpu",
                        "load_seconds": round(getattr(state.backend, "load_sec", 0.0), 2),
                    },
                )
            elif path in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": state.model_id, "object": "model", "owned_by": "local"}],
                    },
                )
            else:
                self._send_json(404, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/audio/transcriptions", "/audio/transcriptions", "/inference"):
                self._send_json(404, {"error": f"Not found: {path}"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length <= 0 or content_length > 100 * 1024 * 1024:
                    self._send_json(400, {"error": "Invalid Content-Length"})
                    return
                body = self.rfile.read(content_length)
                ctype = self.headers.get("Content-Type", "")

                if "multipart/form-data" in ctype.lower():
                    file_bytes, fields = parse_multipart(ctype, body)
                else:
                    file_bytes, fields = body, {}

                if not file_bytes:
                    self._send_json(400, {"error": "Missing multipart 'file' field"})
                    return

                audio, rate = decode_audio_to_16k_float32(file_bytes)
                audio_sec = len(audio) / float(rate) if rate else 0.0
                text, ms = state.transcribe(
                    audio,
                    rate,
                    prompt=fields.get("prompt", ""),
                    language=fields.get("language", ""),
                )
                print(
                    f"[asr] {audio_sec:.2f}s audio -> {ms:.0f}ms ({len(text)} chars): {text[:80]!r}",
                    flush=True,
                )

                resp_fmt = fields.get("response_format", "json").lower()
                if resp_fmt == "text":
                    self._send_text(200, text)
                else:
                    self._send_json(200, {"text": text})
            except Exception as exc:
                print(f"[asr] ERROR: {exc}", file=sys.stderr, flush=True)
                self._send_json(500, {"error": str(exc)})

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Local CPU Qwen3-ASR OpenAI-compatible HTTP server")
    parser.add_argument("--backend", choices=("c", "sherpa"), default="c")
    parser.add_argument("--lib-path", default="", help="Path to libqwen_asr.so (for --backend c)")
    parser.add_argument("--model-dir", required=True, help="Directory with Qwen3-ASR model files")
    parser.add_argument("--model-id", default="qwen3-asr-0.6b", help="Model ID advertised by /v1/models")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--threads", type=int, default=min(8, max(2, (os.cpu_count() or 4) // 2)))
    parser.add_argument("--max-total-len", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    if args.backend == "c":
        lib_path = Path(args.lib_path or os.path.expanduser("~/.local/share/fury-llm/libqwen_asr.so"))
        if not lib_path.is_file():
            raise FileNotFoundError(
                f"libqwen_asr.so not found at {lib_path}. Run: bash ~/fury-llm-setup/wsl/setup-asr.sh"
            )
        backend = PureCQwenASR(lib_path, Path(args.model_dir), num_threads=args.threads)
    else:
        backend = SherpaQwenASR(
            Path(args.model_dir),
            num_threads=args.threads,
            max_total_len=args.max_total_len,
            max_new_tokens=args.max_new_tokens,
        )

    state = ASRServerState(backend, args.backend, args.model_id)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(
        f"[asr] Listening on http://{args.host}:{args.port}/v1/audio/transcriptions "
        f"(backend={args.backend}, model={args.model_id})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        backend.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
