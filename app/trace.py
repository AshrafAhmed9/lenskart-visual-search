"""Step traces per search run. Model-call rows written by app/llm.py (table `traces`)
are joined in by run id when a run is read back."""
import json
import time
import uuid

DDL = """
CREATE TABLE IF NOT EXISTS trace_steps (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, name TEXT, inputs TEXT, output TEXT,
  latency_ms REAL, cost_usd REAL, verdict TEXT, ts REAL
);
CREATE INDEX IF NOT EXISTS trace_steps_run ON trace_steps (run_id);
CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, product_id TEXT, kind TEXT, note TEXT, ts REAL
);
"""


def init(con):
    con.executescript(DDL)


def new_run_id():
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def _j(x):
    return json.dumps(x, default=str, ensure_ascii=False)


def step(con, run_id, name, inputs, output, latency_ms, cost_usd=0, verdict=None):
    init(con)
    cur = con.execute("INSERT INTO trace_steps (run_id,name,inputs,output,latency_ms,cost_usd,verdict,ts) "
                      "VALUES (?,?,?,?,?,?,?,?)",
                      (run_id, name, _j(inputs), _j(output), float(latency_ms), float(cost_usd or 0),
                       verdict, time.time()))
    con.commit()
    return cur.lastrowid


def _load(s):
    try:
        return json.loads(s)
    except (TypeError, ValueError):
        return s


def _total_ms(steps):
    """The request_total step when there is one (it covers the whole request), else the sum of the steps."""
    whole = [s["latency_ms"] for s in steps if s["name"] == "request_total"]
    return whole[-1] if whole else sum(s["latency_ms"] or 0 for s in steps)


def get_run(con, run_id):
    init(con)
    steps = [{"id": r[0], "name": r[1], "inputs": _load(r[2]), "output": _load(r[3]), "latency_ms": r[4],
              "cost_usd": r[5], "verdict": r[6], "ts": r[7]}
             for r in con.execute("SELECT id,name,inputs,output,latency_ms,cost_usd,verdict,ts FROM trace_steps "
                                  "WHERE run_id=? ORDER BY id", (run_id,))]
    calls = []
    if con.execute("SELECT 1 FROM sqlite_master WHERE name='traces'").fetchone():
        calls = [{"id": r[0], "step": r[1], "ref": r[2], "model": r[3], "input_tokens": r[4],
                  "output_tokens": r[5], "cost_usd": r[6], "latency_ms": r[7], "status": r[8],
                  "attempts": r[9], "ts": r[10]}
                 for r in con.execute("SELECT id,step,ref,model,input_tokens,output_tokens,cost_usd,latency_ms,"
                                      "status,attempts,ts FROM traces WHERE run_id=? ORDER BY id", (run_id,))]
    return {"run_id": run_id, "steps": steps, "model_calls": calls,
            "total_latency_ms": _total_ms(steps),
            "total_cost_usd": sum(s["cost_usd"] or 0 for s in steps) + sum(c["cost_usd"] or 0 for c in calls)}


PRIVATE_KEYS = {"rx", "note", "notes", "text", "query", "request", "clarify", "question"}


def _strip(x):
    if isinstance(x, dict):
        return {k: ("[hidden]" if k in PRIVATE_KEYS and v else _strip(v)) for k, v in x.items()}
    if isinstance(x, list):
        return [_strip(i) for i in x]
    return x


def redact(run):
    """The run without prescriptions, shopper text or notes, for readers who are not signed in."""
    return {**run, "steps": [{**s, "inputs": _strip(s["inputs"]), "output": _strip(s["output"])} for s in run["steps"]]}
