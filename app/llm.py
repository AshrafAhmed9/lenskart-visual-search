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
    # Bedrock, us-east-1, on-demand. Source: AWS Price List API (pricing get-products,
    # AmazonBedrock / AmazonBedrockFoundationModels), fetched 2026-12-19. Nova is per 1K tokens x 1000.
    "us.amazon.nova-lite-v1:0": (0.06, 0.24),    # Nova Lite: 0.00006 / 0.00024 per 1K
    "global.anthropic.claude-haiku-5-5": (0.10, 0.50),  # Claude Haiku 5.5 global standard
    "us.amazon.nova-pro-v1:0": (0.80, 3.20),     # Nova Pro (Price List API, USE1-NovaPro-input/output-tokens, per 1K x 1000)
}
BEDROCK_CAP_USD = 1.0
REPAIR_DAILY_BUDGET_USD = float(os.environ.get("REPAIR_DAILY_BUDGET_USD", "1.00"))  # dead-end worker, per local day
BEDROCK_ACCOUNT = "866300845120"
BEDROCK_REGION = "us-east-1"
# Reasoning effort sent to gpt-6-luna. The model page lists none/low/medium/...;
# default is medium, which bills hidden reasoning tokens as output.
REASONING_EFFORT = "low"

TRACES_SQL = """
CREATE TABLE IF NOT EXISTS traces (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, step TEXT, ref TEXT,
  model TEXT, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL,
  latency_ms INTEGER, status TEXT, attempts INTEGER, ts REAL
)"""


INDEX_RUN_PREFIX = "tagall-"  # bulk tagging runs (tag_all, ingest) log under this run id


def spent_usd(con, scope="all"):
    """Logged spend from a traces table. Indexing (bulk tagging) and runtime (guard, repair, parse, search)
    have separate budgets so a big tagging run can't leave the guard with a spent cap."""
    like = INDEX_RUN_PREFIX + "%"
    where = {"all": "1=1", "index": "COALESCE(run_id,'') LIKE ?", "runtime": "COALESCE(run_id,'') NOT LIKE ?"}[scope]
    args = () if scope == "all" else (like,)
    try:
        return float(con.execute("SELECT COALESCE(SUM(cost_usd),0) FROM traces WHERE " + where, args).fetchone()[0])
    except sqlite3.Error:
        return 0.0


def budget(db_path, runtime_cap=None, index_cap=2.0):
    con = sqlite3.connect(db_path)
    try:
        rt, ix = spent_usd(con, "runtime"), spent_usd(con, "index")
    finally:
        con.close()
    cap = BEDROCK_CAP_USD if runtime_cap is None else runtime_cap
    return {"runtime_cap": cap, "runtime_spent": round(rt, 4), "runtime_left": round(max(0.0, cap - rt), 4),
            "index_cap": index_cap, "index_spent": round(ix, 4)}


def repair_spent_today(con):
    """Logged cost of dead-end repair runs since local midnight (they log under run ids 'dead-end-...')."""
    t = time.localtime()
    midnight = time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))
    try:
        return float(con.execute("SELECT COALESCE(SUM(cost_usd),0) FROM traces WHERE run_id LIKE 'dead-end-%' "
                                 "AND ts>=?", (midnight,)).fetchone()[0] or 0.0)
    except sqlite3.Error:
        return 0.0


class SpendCapError(RuntimeError):
    pass


class MissingKeyError(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


class ModelUnavailable(MissingKeyError):
    """No usable model session (AWS login missing or expired, wrong account, access denied). Callers show
    a "model unavailable" state; nothing falls back to a fake model."""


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
                 timeout=60.0, max_attempts=4, backoff=1.0, cap=SPEND_CAP_USD, sleep=time.sleep, scope="all"):
        self.db_path = db_path
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self._key = api_key
        self._post = post or self._http_post
        self.timeout, self.max_attempts, self.backoff, self.cap = timeout, max_attempts, backoff, cap
        self.scope = scope
        self.repair_budget = REPAIR_DAILY_BUDGET_USD
        self._sleep = sleep
        self._lock = threading.Lock()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(db_path, check_same_thread=False)
        self._con.execute(TRACES_SQL)
        self._con.commit()

    # -- spend ---------------------------------------------------------
    def spend(self) -> float:
        with self._lock:
            return spent_usd(self._con, self.scope)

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

    _transport_errors = (httpx.TimeoutException, httpx.TransportError)

    def _payload(self, model, system, user_text, images, schema, schema_name, max_output_tokens):
        content = [{"type": "input_text", "text": user_text}] + list(images)
        return {
            "model": model,
            "input": [{"role": "system", "content": [{"type": "input_text", "text": system}]},
                      {"role": "user", "content": content}],
            "text": {"format": {"type": "json_schema", "name": schema_name, "schema": schema, "strict": True}},
            "reasoning": {"effort": REASONING_EFFORT},
            "max_output_tokens": max_output_tokens,
            "store": False,
        }

    def _text(self, body):
        return _output_text(body)

    def call_json(self, step: str, model: str, system: str, user_text: str, images,
                  schema: dict, schema_name: str = "out", ref: str = "", max_output_tokens: int = 2000) -> dict:
        """One structured call. Returns the parsed JSON object. Raises SpendCapError,
        MissingKeyError, LLMError or BadJSONError; every attempt that reaches the
        provider is summarised in one traces row."""
        if model not in PRICES:
            raise ValueError(f"no price for model {model}")
        if self.run_id.startswith("dead-end-"):
            # Reserve for one worst-case photo call before sending it. Tagger and
            # guard calls share the run id, so this bounds each call against the
            # same local-day repair budget instead of checking only between jobs.
            repair_cap = self.repair_budget
            if repair_spent_today(self._con) + 0.05 > repair_cap:
                raise SpendCapError("daily repair budget reserve reached")
        if self.spend() >= self.cap:
            raise SpendCapError(f"spend cap ${self.cap:.2f} reached")
        payload = self._payload(model, system, user_text, images, schema, schema_name, max_output_tokens)
        t0 = time.monotonic()
        attempts, status, body = 0, "error", {}
        while attempts < self.max_attempts:
            attempts += 1
            try:
                code, body, retry_after = self._post(payload)
            except MissingKeyError:
                raise
            except self._transport_errors:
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
        text = self._text(body)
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


# ---------------------------------------------------------------- Bedrock
def provider():
    return os.environ.get("LLM_PROVIDER", "bedrock")


def tagger_model():
    return os.environ.get("TAGGER_MODEL") or ("global.anthropic.claude-haiku-5-5" if provider() == "bedrock"
                                              else "gpt-6-luna")


def bedrock_client(profile=None, region=BEDROCK_REGION, timeout=60.0):
    """boto3 bedrock-runtime client pinned to a named profile (AWS_PROFILE_NAME, default 'hackathon').
    Never falls back to the default profile. Refuses any account except the hackathon one."""
    import boto3
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError, ClientError
    name = profile or os.environ.get("AWS_PROFILE_NAME") or "hackathon"
    try:
        sess = boto3.Session(profile_name=name, region_name=region)
        acct = sess.client("sts").get_caller_identity()["Account"]
    except (BotoCoreError, ClientError) as e:
        raise ModelUnavailable("AWS session for profile %s is missing or expired (%s). Run: aws login --profile %s"
                               % (name, type(e).__name__, name))
    if acct != os.environ.get("AWS_ACCOUNT_ID", BEDROCK_ACCOUNT):
        raise ModelUnavailable("wrong AWS account for profile %s" % name)
    return sess.client("bedrock-runtime", config=Config(read_timeout=timeout, connect_timeout=10,
                                                         retries={"max_attempts": 1}))


def split_data_url(url):
    head, _, b64 = url.partition(",")
    mime = head.split(";")[0].removeprefix("data:")
    return mime.split("/")[-1].replace("jpg", "jpeg"), base64.b64decode(b64)


def converse_forced(client, model, system, user_text, images, schema, name, max_tokens):
    """One Converse call that must answer through a single tool whose input schema is `schema`.
    -> (http-like code, body with usage.input_tokens/output_tokens and output_text)."""
    from botocore.exceptions import BotoCoreError, ClientError, ReadTimeoutError, EndpointConnectionError
    content = [{"text": user_text}]
    for im in images:
        fmt, raw = split_data_url(im["image_url"])
        content.append({"image": {"format": fmt, "source": {"bytes": raw}}})
    try:
        r = client.converse(
            modelId=model, system=[{"text": system}],
            messages=[{"role": "user", "content": content}],
            toolConfig={"tools": [{"toolSpec": {"name": name, "description": "Return the answer.",
                                                "inputSchema": {"json": schema},
                                                **({} if "nova" in model else {"strict": True})}}],
                        "toolChoice": {"tool": {"name": name}}},
            inferenceConfig={"maxTokens": max_tokens, **({"temperature": 0} if "nova" in model else {})})
    except ClientError as e:
        err = e.response.get("Error", {})
        if err.get("Code") in ("ExpiredTokenException", "UnrecognizedClientException", "AccessDeniedException",
                               "InvalidSignatureException", "ExpiredToken"):
            raise ModelUnavailable("Bedrock refused the session: %s" % err.get("Code"))
        code = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 500)
        return code, {"error": "%s: %s" % (err.get("Code"), str(err.get("Message"))[:300])}, None
    except (ReadTimeoutError, EndpointConnectionError):
        return 599, {}, None
    except BotoCoreError as e:  # credentials vanished mid-run, token refresh failed
        raise ModelUnavailable("Bedrock session error: %s" % type(e).__name__)
    text = ""
    for b in r["output"]["message"]["content"]:
        if "toolUse" in b:
            text = json.dumps(b["toolUse"]["input"])
    u = r.get("usage") or {}
    return 200, {"output_text": text, "usage": {"input_tokens": u.get("inputTokens", 0),
                                                "output_tokens": u.get("outputTokens", 0)}}, None


class BedrockLLM(LLM):
    """Same interface, retries, traces and cap as LLM, over the Bedrock Converse API."""

    def __init__(self, *a, client=None, cap=BEDROCK_CAP_USD, scope="runtime", **kw):
        super().__init__(*a, cap=cap, scope=scope, **kw)
        self._client = client
        self.last_error = ""
        self.throttled = 0
        self._post = self._converse_post

    def _converse_post(self, payload):
        if self._client is None:
            self._client = bedrock_client(timeout=self.timeout)
        code, body, ra = converse_forced(self._client, **payload)
        if code != 200:
            self.last_error = body.get("error", "")
            if code == 429:
                self.throttled += 1
        return code, body, ra

    def _payload(self, model, system, user_text, images, schema, schema_name, max_output_tokens):
        return {"model": model, "system": system, "user_text": user_text, "images": list(images),
                "schema": schema, "name": schema_name, "max_tokens": max_output_tokens}


def make_llm(db_path=DEFAULT_DB, **kw):
    """LLM_PROVIDER picks the client: bedrock (default) or openai. Never returns a fake."""
    if provider() == "bedrock":
        return BedrockLLM(db_path, **kw)
    return LLM(db_path, **kw)


def ensure_available(llm):
    """Fail now with ModelUnavailable instead of on the first call."""
    if isinstance(llm, BedrockLLM) and llm._client is None:
        llm._client = bedrock_client(timeout=llm.timeout)
    elif type(llm) is LLM and not llm._key:
        llm._key = load_key("OPENAI_API_KEY")
        if not llm._key:
            raise ModelUnavailable("OPENAI_API_KEY not found")
    return llm
