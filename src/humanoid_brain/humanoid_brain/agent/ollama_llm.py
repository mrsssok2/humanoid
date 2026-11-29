"""Real-model planner: Ollama /api/chat with the intent grammar as `format` (constrained decoding).

Pure Python (no rclpy). The output is still only text for the picker: it validates every call and never trusts it.
Behind flag `llm_ollama` (default off). Stop never gets here: the agent's guard handles it before planning.
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request

from .llm import LLMUnavailable
from .tools import intent_schema


class OllamaLLM:
    def __init__(self, model: str, transport, timeout_s: float = 30.0, temperature: float = 0.0):
        self.model, self.transport, self.timeout_s, self.temperature = model, transport, timeout_s, temperature
        self.log: list[dict] = []
        self._schema = intent_schema()

    def _system(self, system, state, tools):
        lines = [system, "", "Tools (name: description; args JSON schema):"]
        for t in tools:
            lines.append(f"- {t['name']}: {t.get('description', '')}; args {json.dumps(t.get('parameters', {}))}")
        lines += ["", "Robot state:", state or "(none)"]
        return "\n".join(lines)

    def plan(self, system, state, tools, utterance):
        body = {"model": self.model, "stream": False, "format": self._schema,
                "options": {"temperature": self.temperature},
                "messages": [{"role": "system", "content": self._system(system, state, tools)},
                             {"role": "user", "content": utterance}]}
        entry = {"utterance": utterance, "raw": None, "wall_s": None, "total_s": None, "load_s": None, "ok": False}
        self.log.append(entry)
        t0 = time.monotonic()
        try:
            resp = self.transport("/api/chat", body, self.timeout_s)
        except Exception as e:  # noqa: BLE001  (any transport failure = model unavailable)
            entry["wall_s"], entry["error"] = time.monotonic() - t0, f"{type(e).__name__}: {e}"
            raise LLMUnavailable(entry["error"]) from e
        entry["wall_s"] = time.monotonic() - t0
        if not isinstance(resp, dict) or "error" in resp:
            entry["error"] = str(resp.get("error") if isinstance(resp, dict) else resp)[:300]
            raise LLMUnavailable(f"ollama error: {entry['error']}")
        content = (resp.get("message") or {}).get("content")
        if not isinstance(content, str):
            entry["error"] = "no message content"
            raise LLMUnavailable("ollama: no message content")
        ns = lambda k: resp[k] * 1e-9 if isinstance(resp.get(k), (int, float)) else None  # noqa: E731
        entry.update(raw=content, total_s=ns("total_duration"), load_s=ns("load_duration"),
                     eval_count=resp.get("eval_count"), ok=True)
        return content


def http_transport(base_url: str):
    def post(path, body, timeout_s):
        req = urllib.request.Request(base_url.rstrip("/") + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            return json.loads(e.read() or b'{"error": "http error"}')
    return post


def curl_exe_transport(curl_path: str, base_url: str):
    """WSL2 (NAT networking) -> Windows-local Ollama: POST through the Windows curl.exe (body on stdin)."""
    def post(path, body, timeout_s):
        p = subprocess.run([curl_path, "-s", "-m", str(int(timeout_s)), "-H", "Content-Type: application/json",
                            "--data-binary", "@-", base_url.rstrip("/") + path],
                           input=json.dumps(body).encode(), capture_output=True, timeout=timeout_s + 10)
        if p.returncode != 0 or not p.stdout:
            raise OSError(f"curl.exe rc {p.returncode}: {p.stderr.decode(errors='replace')[:200]}")
        return json.loads(p.stdout)
    return post


def build_llm(flags: dict, transport=None, model: str = "qwen2.5:7b", base_url: str = "http://127.0.0.1:11434"):
    """The planner LLM, or None (rule router only) unless flag `llm_ollama` is on."""
    if not flags.get("llm_ollama", False):
        return None
    return OllamaLLM(model, transport or http_transport(base_url))
