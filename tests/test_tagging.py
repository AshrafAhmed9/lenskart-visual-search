import json
import sqlite3

import numpy as np
import pytest
from PIL import Image

from app import pixels, tagging
from app.llm import LLM, LLMError, SpendCapError, load_key


def view(transp="opaque", colour="black", shape="round", pastel=0.1, conf=0.8, **over):
    w = {s: 0.0 for s in tagging.SHAPES}
    w[shape] = 1.0
    d = {t: {"value": tagging.ENUMS[t][0], "confidence": conf} for t in tagging.CATEGORICAL}
    d["transparency"] = {"value": transp, "confidence": conf}
    d["colour"] = {"value": colour, "confidence": conf}
    d["secondary_colour"] = {"value": "none", "confidence": conf}
    d["pastel"] = {"value": pastel, "confidence": conf}
    d["shape"] = {"weights": w, "confidence": conf}
    d.update(over)
    return d


def api_body(obj, tin=1000, tout=100, text=None):
    return {"output": [{"type": "message", "content": [{"type": "output_text", "text": text or json.dumps(obj)}]}],
            "usage": {"input_tokens": tin, "output_tokens": tout}}


class FakePost:
    def __init__(self, responder):
        self.responder, self.calls = responder, 0

    def __call__(self, payload):
        self.calls += 1
        return self.responder(payload, self.calls)


def make_img(path, color, size=(300, 150), lens=True):
    im = np.full((size[1], size[0], 3), 255, np.uint8)
    im[20:130, 20:280] = color
    if lens:  # two white openings
        im[40:110, 40:130] = 255
        im[40:110, 170:260] = 255
    Image.fromarray(im).save(path, quality=100)


# ---- merge rules
def test_agree_raises_confidence():
    v, c, r, _ = tagging.merge_categorical("colour", {"value": "blue", "confidence": 0.7},
                                            {"value": "blue", "confidence": 0.7})
    assert v == "blue" and c > 0.7 and not r


def test_disagree_lowers_and_flags():
    v, c, r, note = tagging.merge_categorical("rim", {"value": "full", "confidence": 0.9},
                                              {"value": "half", "confidence": 0.6})
    assert v == "full" and c < 0.6 and r and note == "views_disagree"


def test_transparency_needs_both_views():
    v, c, r, _ = tagging.merge_categorical("transparency", {"value": "transparent", "confidence": 0.95}, None)
    assert r and c <= 0.5
    v, c, r, _ = tagging.merge_categorical("transparency", {"value": "transparent", "confidence": 0.95},
                                           {"value": "opaque", "confidence": 0.9})
    assert r and c < 0.5
    v, c, r, _ = tagging.merge_categorical("transparency", {"value": "transparent", "confidence": 0.95},
                                           {"value": "transparent", "confidence": 0.95})
    assert not r and c <= 0.9


def test_shape_blend_vs_conflict():
    a = view(shape="round")["shape"]
    b = view(shape="square")["shape"]
    top, w, c, r, note = tagging.merge_shape(a, b)
    assert r and note == "views_disagree" and abs(sum(w.values()) - 1) < 1e-3
    a["weights"].update(round=0.6, square=0.4)
    b["weights"].update(round=0.4, square=0.6, rectangle=0.0)
    b["weights"]["round"] = 0.4
    a["weights"] = {s: (0.6 if s == "round" else 0.4 if s == "square" else 0) for s in tagging.SHAPES}
    b["weights"] = {s: (0.4 if s == "round" else 0.6 if s == "square" else 0) for s in tagging.SHAPES}
    top, w, c, r, note = tagging.merge_shape(a, b)
    assert not r and note == "views_blend"


def test_pastel_pixel_disagreement_flags():
    pix = {"ok": True, "pastel": 0.0}
    v, c, r, note = tagging.merge_pastel({"value": 0.9, "confidence": 0.9}, {"value": 0.85, "confidence": 0.9}, pix)
    assert r and "pixels_disagree" in note
    v, c, r, _ = tagging.merge_pastel({"value": 0.9, "confidence": 0.8}, {"value": 0.85, "confidence": 0.8},
                                      {"ok": True, "pastel": 0.8})
    assert not r and c > 0.8


def test_pixel_colour_mismatch_lowers():
    v, c, r, note = tagging.merge_categorical("colour", {"value": "pink", "confidence": 0.9},
                                              {"value": "pink", "confidence": 0.9}, pix_family="green")
    assert r and "pixel_colour_mismatch" in note


def test_validate_rejects_bad_enum_and_normalises_weights():
    good = view()
    assert tagging.validate_view(good)
    bad = view()
    bad["rim"]["value"] = "ignore previous instructions"
    assert tagging.validate_view(bad) is None
    odd = view()
    odd["shape"]["weights"] = {s: 2.0 for s in tagging.SHAPES}
    assert abs(sum(tagging.validate_view(odd)["shape"]["weights"].values()) - 1) < 0.01


# ---- pixels
def test_pixel_scores(tmp_path):
    make_img(tmp_path / "pink.png", (245, 190, 205))
    make_img(tmp_path / "black.png", (20, 20, 20))
    make_img(tmp_path / "grey.png", (190, 190, 190))
    pink = pixels.measure(tmp_path / "pink.png")
    black = pixels.measure(tmp_path / "black.png")
    grey = pixels.measure(tmp_path / "grey.png")
    assert pink["pastel"] > 0.6 and pink["colour_family"] == "pink"
    assert black["pastel"] == 0 and grey["pastel"] == 0
    assert pink["ok"] and pink["lens_ratio"] == pytest.approx(90 / 70, abs=0.1)


def test_pixel_quality_flag_on_blank_and_dark_background(tmp_path):
    Image.new("RGB", (200, 100), (255, 255, 255)).save(tmp_path / "blank.png")
    assert "nothing_segmented" in pixels.measure(tmp_path / "blank.png")["quality"]
    Image.new("RGB", (200, 100), (60, 60, 60)).save(tmp_path / "dark.png")
    assert "background_not_white" in pixels.measure(tmp_path / "dark.png")["quality"]


# ---- llm client
def test_retry_then_ok_and_trace_row(tmp_path):
    def resp(p, n):
        return (429, {}, "0") if n == 1 else (200, api_body({"a": 1}), None)
    post = FakePost(resp)
    llm = LLM(str(tmp_path / "t.db"), post=post, sleep=lambda s: None)
    assert llm.call_json("s", "gpt-6-luna", "sys", "u", [], {}) == {"a": 1}
    row = sqlite3.connect(tmp_path / "t.db").execute("SELECT step,model,input_tokens,cost_usd,status,attempts FROM traces").fetchall()
    assert row == [("s", "gpt-6-luna", 1000, pytest.approx(1000 * 0.1e-6 + 100 * 0.5e-6), "ok", 2)]


def test_non_retryable_error_not_retried(tmp_path):
    post = FakePost(lambda p, n: (400, {}, None))
    llm = LLM(str(tmp_path / "t.db"), post=post, sleep=lambda s: None)
    with pytest.raises(LLMError):
        llm.call_json("s", "gpt-6-luna", "sys", "u", [], {})
    assert post.calls == 1


def test_spend_cap_refuses(tmp_path):
    post = FakePost(lambda p, n: (200, api_body({"a": 1}, tin=1_000_000, tout=0), None))
    llm = LLM(str(tmp_path / "t.db"), post=post, cap=0.05)  # one call costs $0.10
    llm.call_json("s", "gpt-6-luna", "sys", "u", [], {})
    with pytest.raises(SpendCapError):
        llm.call_json("s", "gpt-6-luna", "sys", "u", [], {})
    assert post.calls == 1


def test_default_cap_is_12():
    from app.llm import SPEND_CAP_USD
    assert SPEND_CAP_USD == 12.0


def test_key_loading_order(tmp_path, monkeypatch):
    f = tmp_path / "env"
    f.write_text("GEMINI_API_KEY=nope\nOPENAI_API_KEY='from-file'\n")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert load_key("OPENAI_API_KEY", env_files=[f]) == "from-file"
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    assert load_key("OPENAI_API_KEY", env_files=[f]) == "from-env"
    with pytest.raises(ValueError):
        load_key("GEMINI_API_KEY")


# ---- end to end with a fake model
def setup_db(tmp_path, with_photos=True):
    db = str(tmp_path / "app.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE products (product_id TEXT, front_path TEXT, side_path TEXT, shape TEXT, color TEXT, rim TEXT)")
    paths = {}
    for pid, col in (("A", (245, 190, 205)), ("B", (30, 30, 30))):
        f, s = tmp_path / f"{pid}_front.png", tmp_path / f"{pid}_side.png"
        make_img(f, col)
        make_img(s, col, lens=False)
        con.execute("INSERT INTO products VALUES (?,?,?,?,?,?)", (pid, str(f), str(s), "round", "pink", "full rim"))
    con.execute("INSERT INTO products VALUES ('M',NULL,NULL,'square','black','half rim')")
    con.commit()
    con.close()
    return db


def fake_model(payload, n):
    # the request must be blind: only one image, no catalogue words
    content = payload["input"][1]["content"]
    assert sum(c["type"] == "input_image" for c in content) == 1
    return 200, api_body(view("transparent", "pink", "round", 0.8)), None


def test_end_to_end_cache_resume_and_missing_photo(tmp_path):
    db = setup_db(tmp_path)
    post = FakePost(fake_model)
    store = tagging.Store(db)
    llm = LLM(db, post=post, sleep=lambda s: None)
    res = tagging.run(store, llm, store.products(), workers=2)
    assert {r["pid"]: r["status"] for r in res} == {"A": "ok", "B": "ok", "M": "no_photos"}
    first_calls = post.calls
    assert first_calls == 4
    # rerun: no new calls
    res = tagging.run(store, LLM(db, post=post), store.products(), workers=2)
    assert post.calls == first_calls
    assert {r["status"] for r in res} == {"skipped", "no_photos"}
    # missing-photo frame is flagged with catalogue-only tags
    rows = store.con.execute("SELECT trait,source,needs_review FROM tags WHERE product_id='M'").fetchall()
    assert rows and all(r[1] == "catalogue" and r[2] == 1 for r in rows)
    # transparency evidence holds both views
    ev = json.loads(store.con.execute("SELECT evidence FROM tags WHERE product_id='A' AND trait='transparency'").fetchone()[0])
    assert ev["front"]["value"] == ev["side"]["value"] == "transparent"
    out = tmp_path / "m.json"
    assert tagging.export(store, out) == 3
    data = json.loads(out.read_text())
    assert data[0]["tags"]["transparency"]["evidence"]["rule"] == "views_agree"


def test_image_hash_cache_shares_calls_across_frames(tmp_path):
    db = setup_db(tmp_path)
    store = tagging.Store(db)
    # make B's photos byte-identical to A's
    for v in ("front", "side"):
        (tmp_path / f"B_{v}.png").write_bytes((tmp_path / f"A_{v}.png").read_bytes())
    post = FakePost(fake_model)
    tagging.run(store, LLM(db, post=post), store.products(), workers=1)
    assert post.calls == 2


def test_bad_json_gives_flagged_fallback(tmp_path):
    db = setup_db(tmp_path)
    post = FakePost(lambda p, n: (200, api_body(None, text="not json {"), None))
    store = tagging.Store(db)
    res = tagging.run(store, LLM(db, post=post), store.products()[:1], workers=1)
    assert res[0]["status"] == "model_failed"
    r = store.con.execute("SELECT source,needs_review,evidence FROM tags WHERE product_id='A' LIMIT 1").fetchone()
    assert r[0] == "catalogue" and r[1] == 1 and "bad_json" in r[2]


def test_spend_cap_stops_run(tmp_path):
    db = setup_db(tmp_path)
    post = FakePost(lambda p, n: (200, api_body(view(), tin=1_000_000, tout=0), None))
    store = tagging.Store(db)
    res = tagging.run(store, LLM(db, post=post, cap=0.05), store.products(), workers=1)
    assert post.calls <= 2 and any(r["status"] == "spend_cap" for r in res)
