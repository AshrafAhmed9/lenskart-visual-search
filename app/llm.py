"""Thin client for structured JSON calls to OpenAI (Responses API).

Every call writes one row to `traces`. A hard spend cap is enforced from that
table: once logged OpenAI spend reaches SPEND_CAP_USD, calls are refused.
Keys are read from the environment, then ~/.config/vision-hack/env, then .env,
and only the two names in KEY_NAMES. Values are never printed or logged.
"""
import base64
import json
import os
import random
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import httpx

DEFAULT_DB = "data/app.db"
SPEND_CAP_USD = 12.0
KEY_NAMES = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")
OPENAI_URL = "https://api.openai.com/v1/responses"

# USD per 1M tokens (input, output). The only place prices live.
# Source: provider pricing pages, fetched 2026-12-19 (see .local/research.md).
PRICES = {
    "gpt-6-luna": (0.10, 0.50),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Reasoning effort sent to gpt-6-luna. The model page lists none/low/medium/...;
# default is medium, which bills hidden reasoning tokens as output.
REASONING_EFFORT = "low"

TRACES_SQL = """
CREATE TABLE IF NOT EXISTS traces (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, step TEXT, ref TEXT,
  model TEXT, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL,
  latency_ms INTEGER, status TEXT, attempts INTEGER, ts REAL
)"""


class SpendCapError(RuntimeError):
    pass


class MissingKeyError(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


class BadJSONError(LLMError):
    pass


def cost_usd(model: str, in_tok: int, out_tok: int) -> float:
    pi, po = PRICES[model]
    return (in_tok * pi + out_tok * po) / 1_000_000


def load_key(name: str = "OPENAI_API_KEY", env_files=None):
    """Environment first, then ~/.config/vision-hack/env, then .env."""
    if name not in KEY_NAMES:
        raise ValueError("only OPENAI_API_KEY and ANTHROPIC_API_KEY are allowed")
    if os.environ.get(name):
        return os.environ[name]
    files = env_files or [Path.home() / ".config/vision-hack/env", Path(".env")]
    for f in files:
        try:
            lines = Path(f).read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip().removeprefix("export ").strip()
            if k == name and v.strip().strip("'\""):
                return v.strip().strip("'\"")
    return None


def image_part(data: bytes, mime: str = "image/jpeg") -> dict:
    b64 = base64.b64encode(data).decode()
    return {"type": "input_image", "image_url": f"data:{mime};base64,{b64}"}


class LLM:
    def __init__(self, db_path=DEFAULT_DB, run_id=None, api_key=None, post=None,
                 timeout=60.0, max_attempts=4, backoff=1.0, cap=SPEND_CAP_USD, sleep=time.sleep):
        self.db_path = db_path
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self._key = api_key
        self._post = post or self._http_post
        self.timeout, self.max_attempts, self.backoff, self.cap = timeout, max_attempts, backoff, cap
        self._sleep = sleep
        self._lock = threading.Lock()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(db_path, check_same_thread=False)
        self._con.execute(TRACES_SQL)
        self._con.commit()

    # -- spend ---------------------------------------------------------
    def spend(self) -> float:
        with self._lock:
            r = self._con.execute("SELECT COALESCE(SUM(cost_usd),0) FROM traces").fetchone()
        return float(r[0])

    def _log(self, step, ref, model, tin, tout, cost, latency_ms, status, attempts):
        with self._lock:
            self._con.execute(
                "INSERT INTO traces (run_id,step,ref,model,input_tokens,output_tokens,cost_usd,"
                "latency_ms,status,attempts,ts) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (self.run_id, step, ref, model, tin, tout, cost, latency_ms, status, attempts, time.time()))
            self._con.commit()

    # -- transport -----------------------------------------------------
    def _http_post(self, payload: dict):
        if not self._key:
            raise MissingKeyError("OPENAI_API_KEY not found")
        r = httpx.post(OPENAI_URL, json=payload, timeout=self.timeout,
                       headers={"Authorization": f"Bearer {self._key}"})
        retry_after = r.headers.get("retry-after")
        try:
            body = r.json()
        except ValueError:
            body = {}
        return r.status_code, body, retry_after

    def call_json(self, step: str, model: str, system: str, user_text: str, images,
                  schema: dict, schema_name: str = "out", ref: str = "", max_output_tokens: int = 2000) -> dict:
        """One structured call. Returns the parsed JSON object. Raises SpendCapError,
        MissingKeyError, LLMError or BadJSONError; every attempt that reaches the
        provider is summarised in one traces row."""
        if model not in PRICES:
            raise ValueError(f"no price for model {model}")
        if self.spend() >= self.cap:
            raise SpendCapError(f"spend cap ${self.cap:.2f} reached")
        content = [{"type": "input_text", "text": user_text}] + list(images)
        payload = {
            "model": model,
            "input": [{"role": "system", "content": [{"type": "input_text", "text": system}]},
                      {"role": "user", "content": content}],
            "text": {"format": {"type": "json_schema", "name": schema_name, "schema": schema, "strict": True}},
            "reasoning": {"effort": REASONING_EFFORT},
            "max_output_tokens": max_output_tokens,
            "store": False,
        }
        t0 = time.monotonic()
        attempts, status, body = 0, "error", {}
        while attempts < self.max_attempts:
            attempts += 1
            try:
                code, body, retry_after = self._post(payload)
            except MissingKeyError:
                raise
            except (httpx.TimeoutException, httpx.TransportError):
                code, body, retry_after = 599, {}, None
            if code == 200:
                status = "ok"
                break
            status = f"http_{code}"
            if code == 429 or code >= 500:
                if attempts < self.max_attempts:
                    try:
                        wait = float(retry_after)
                    except (TypeError, ValueError):
                        wait = self.backoff * 2 ** (attempts - 1) + random.uniform(0, self.backoff / 2)
                    self._sleep(min(wait, 30))
                    continue
            break
        latency = int((time.monotonic() - t0) * 1000)
        usage = body.get("usage") or {}
        tin, tout = int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)
        cost = cost_usd(model, tin, tout) if status == "ok" else 0.0
        if status != "ok":
            self._log(step, ref, model, 0, 0, 0.0, latency, status, attempts)
            raise LLMError(f"{model} call failed: {status}")
        text = _output_text(body)
        try:
            obj = json.loads(text)
            if not isinstance(obj, dict):
                raise ValueError
        except (ValueError, TypeError):
            self._log(step, ref, model, tin, tout, cost, latency, "bad_json", attempts)
            raise BadJSONError("model returned invalid JSON")
        self._log(step, ref, model, tin, tout, cost, latency, "ok", attempts)
        return obj


def _output_text(body: dict) -> str:
    if isinstance(body.get("output_text"), str):
        return body["output_text"]
    for item in body.get("output") or []:
        if item.get("type") == "message":
            for c in item.get("content") or []:
                if c.get("type") == "output_text":
                    return c.get("text", "")
                if c.get("type") == "refusal":
                    return ""
    return ""
