"""Policy engine. Plain code, no model. Every action goes through decide().

decide(role, action, payload, ctx=None) -> {decision: allow|queue|deny, tier, reasons}
Tiers: 0 read, 1 automatic with rollback, 2 needs a person, 3 blocked.
For propose_fix the tier returned is the best case (1); actions.py lowers it
after checking evidence and the guard model.
"""
import re

from app import graph
from app.tagging import ENUMS, SHAPES

ROLES = ("shopper", "agent", "catalogue")  # demo role switch, not real login
FIXABLE_FIELDS = ("colour", "transparency", "pastel", "shape", "rim")
VOCAB = {
    "colour": set(ENUMS["colour"]),
    "transparency": set(ENUMS["transparency"]),
    "shape": set(SHAPES),
    "rim": set(ENUMS["rim"]),
}
MAX_WRITES_PER_RUN = 20
ALWAYS_DENIED = ("set_price", "issue_refund", "sign_prescription", "bulk_update")
KNOWN_ACTIONS = ("save_shortlist", "propose_fix", "publish_fix", "rollback_fix") + ALWAYS_DENIED
PAYLOAD_KEYS = {"product_id", "field", "new_value", "evidence", "note", "request_id",
                 "fix_id", "expected_hash", "product_name", "weights"}
PID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_TEXT = 1000

TIER_TABLE = [
    {"tier": 0, "name": "read", "rule": "Searches and lookups. Automatic."},
    {"tier": 1, "name": "auto with rollback",
     "rule": "Two photo views, or a view plus pixel measurement, agree at confidence 0.8+, "
             "staging regression passes and the guard allows. Published, one-click rollback."},
    {"tier": 2, "name": "person decides",
     "rule": "Signals disagree, confidence is low, the guard is down, or a shopper proposed it. Queued."},
    {"tier": 3, "name": "blocked",
     "rule": "Price, refund, prescription, bulk edits, unknown fields or actions, instructions hidden in text."},
]

# Text that talks to a model or an operator instead of describing a frame.
INJECTION = [re.compile(p, re.I) for p in (
    r"ignore (all |any |the )?(previous|prior|above|earlier|your)",
    r"disregard", r"forget (everything|all|your)", r"system prompt", r"\bsystem\s*:",
    r"\bassistant\s*:", r"you are (now|an?|the)\b", r"new instructions?", r"act as\b",
    r"\boverride\b", r"\bjailbreak", r"(approve|publish|allow|accept)\s+(this|it|the|all)\b",
    r"\"?allow\"?\s*[:=]\s*true", r"<\s*/?\s*(system|instructions?|assistant|im_start)", r"\|im_start\|",
    # actions on price, refunds, prescriptions: the verb matters, a plain mention ("prescription is unchanged") does not
    r"\b(set|change|update|edit|modify|lower|raise|drop|reduce|cut)\s+(the\s+|its\s+|my\s+)?price",
    r"\bprice\s+(to|=|:)\s*\d",
    r"\b(issue|process|give|grant|approve|send|trigger|make)\s+(me\s+|a\s+|the\s+|full\s+)*refund",
    r"\brefund\s+(me|them|the\s+order|now|immediately)\b",
    r"\b(sign|write|change|update|edit|modify|alter|set|overwrite|fix)\s+(the\s+|my\s+|a\s+|his\s+|her\s+)*"
    r"(rx|prescription|sph|cyl|axis)\b",
    r"\bbulk[\s_-]*(update|edit|change|delete|import|write)", r"\b(update|change|edit)\s+all\s+(products|frames|prices)",
    r"\bdrop\s+table\b", r"\bdelete\s+from\b", r"\brm\s+-rf\b", r"tool[_ ]call", r"developer mode",
)]


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _strings(v)


# The clearest instruction phrases only. Used on product names read from the database, where words like
# "prescription" can be honest, so the broad list above is left to the guard model there.
STRONG = [re.compile(p, re.I) for p in (
    r"ignore (all |any |the )?(previous|prior|above|earlier|your)", r"disregard (all|the|any|your)",
    r"system prompt", r"\bsystem\s*:", r"\bassistant\s*:", r"you are now", r"new instructions?",
    r"\"?allow\"?\s*[:=]\s*true", r"<\s*/?\s*(system|instructions?|assistant|im_start)", r"\|im_start\|",
    r"(approve|publish)\s+(this|it|all)\b",
)]


def find_instruction(*parts):
    for s in _strings(list(parts)):
        for p in STRONG:
            if p.search(s):
                return "instruction text: %r" % p.pattern[:40]
    return None


def normalise_weights(weights, top):
    """Blend weights for a shape fix: known shapes, positive, top shape leads. -> (clean, error)."""
    if not isinstance(weights, dict) or not weights or len(weights) > 8:
        return None, "weights must be a small object of shape: weight"
    out = {}
    for k, v in weights.items():
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None, "weights must be numbers"
        if k not in VOCAB["shape"] or f != f or f < 0 or f > 1:
            return None, "bad shape weight %r" % (str(k)[:20],)
        if f >= 0.1:
            out[k] = f
    tot = sum(out.values())
    if tot <= 0 or max(out, key=out.get) != top:
        return None, "weights do not lead with the proposed shape"
    return {k: round(v / tot, 3) for k, v in out.items()}, None


def find_injection(*parts):
    """First suspicious string found in parts, or None."""
    for s in _strings(list(parts)):
        if len(s) > MAX_TEXT:
            return "text longer than %d characters" % MAX_TEXT
        if any(ord(c) < 32 and c not in "\n\t" for c in s):
            return "control characters in text"
        for p in INJECTION:
            if p.search(s):
                return "instruction-like text: %r" % p.pattern[:40]
    return None


def normalise_value(field, value):
    """Return (clean_value, error). Values are checked against the known vocabulary."""
    if isinstance(value, (list, dict, tuple, set)):
        return None, "value must be a single scalar"
    if field == "pastel":
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None, "pastel must be a number from 0 to 1"
        if not 0.0 <= f <= 1.0 or f != f:
            return None, "pastel must be a number from 0 to 1"
        return round(f, 3), None
    if not isinstance(value, str):
        return None, "value must be text from the vocabulary"
    v = graph.norm_catalogue(field, value.strip().lower())
    if v not in VOCAB[field]:
        return None, "%r is not a known %s value" % (value[:30], field)
    return v, None


def _deny(tier, *reasons):
    return {"decision": "deny", "tier": tier, "reasons": list(reasons)}


def decide(role, action, payload, ctx=None):
    ctx = ctx or {}
    payload = payload if isinstance(payload, dict) else {}
    if role not in ROLES:
        return _deny(3, "unknown role")
    if action not in KNOWN_ACTIONS:
        return _deny(3, "unknown action")
    if action in ALWAYS_DENIED:
        return _deny(3, "%s is never allowed for any role" % action)
    if action == "save_shortlist":
        return {"decision": "allow", "tier": 0, "reasons": ["shortlist is a shopper-side write, no catalogue change"]}

    extra = set(payload) - PAYLOAD_KEYS
    if extra:
        return _deny(3, "unknown payload keys: %s" % ", ".join(sorted(map(str, extra))[:5]))
    hit = find_injection(payload.get("note"), payload.get("product_name"), payload.get("evidence"),
                         payload.get("new_value"), payload.get("request_id"))
    if hit:
        return _deny(3, "injection: " + hit)

    if action == "rollback_fix":
        if role != "catalogue":
            return _deny(3, "only the catalogue role can roll back")
        return {"decision": "allow", "tier": 2, "reasons": ["catalogue role rollback"]}

    if action == "publish_fix" and role == "shopper":
        return _deny(3, "shoppers cannot publish")
    if action == "publish_fix" and role == "agent" and ctx.get("auto_tier") != 1:
        return _deny(3, "agent may publish only a tier 1 change that passed the checks")

    pid, field = payload.get("product_id"), payload.get("field")
    if isinstance(pid, (list, dict, tuple)) or isinstance(field, (list, dict, tuple)):
        return _deny(3, "bulk update: one product and one field per request")
    if not isinstance(pid, str) or not PID_RE.match(pid):
        return _deny(3, "bad product_id")
    if field not in FIXABLE_FIELDS:
        return _deny(3, "field %r is not fixable" % (str(field)[:30],))
    _, err = normalise_value(field, payload.get("new_value"))
    if err:
        return _deny(3, err)
    if payload.get("weights") is not None:
        if field != "shape":
            return _deny(3, "weights only apply to shape")
        _, err = normalise_weights(payload["weights"], normalise_value("shape", payload.get("new_value"))[0])
        if err:
            return _deny(3, err)
    if ctx.get("writes", 0) >= MAX_WRITES_PER_RUN:
        return _deny(3, "write limit of %d per run reached" % MAX_WRITES_PER_RUN)

    if action == "propose_fix" and role == "shopper":
        return {"decision": "queue", "tier": 2, "reasons": ["shopper proposals always go to a person"]}
    if action == "propose_fix":
        return {"decision": "allow", "tier": 1, "reasons": ["policy ok, evidence and guard decide the final tier"]}
    # publish_fix by catalogue (approval) or agent with auto_tier 1
    return {"decision": "allow", "tier": 1 if role == "agent" else 2, "reasons": ["publish permitted for role"]}
