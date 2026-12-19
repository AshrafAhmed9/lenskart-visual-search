"""Behaviour through the shopper-facing entry point, Engine.search."""
import numpy as np
from PIL import Image

from app import embed
from app.search import Engine
from tests.test_deadends import PINK_Q, pink_frames
from tests.test_search import eng, ids, make_db  # noqa: F401  (eng is a fixture)


def test_cards_never_claim_a_condition_nobody_checked(tmp_path):
    e = Engine(pink_frames(tmp_path))
    r = e.search(PINK_Q)
    assert r["results"]
    for c in [c for c in r["results"] if not c["close_match"]]:
        claim = next(w for w in c["why"] if w.startswith("Matches"))
        assert "pastel" not in claim and "pink" in claim
        assert any(w.startswith("Not confirmed") and "pastel" in w for w in c["why"])


def test_price_ceiling_with_rupee_sign_and_comma(eng):
    r = eng.search("Black frames under ₹2,000", trace_on=False)
    assert {"field": "price_max", "values": [2000.0]} in r["parsed"]["must"]
    assert r["results"] and all(c["colour"] == "black" and c["price"] <= 2000 for c in r["results"])
    assert any("under Rs 2000" in w for w in r["results"][0]["why"])


def test_text_and_size_control_disagree_asks_a_question(eng):
    r = eng.search("Small frames only", size="Large", trace_on=False)
    assert r["clarify"] and "small" in r["clarify"] and "large" in r["clarify"] and r["results"] == []


def test_conflicting_cyl_and_axis_asks_instead_of_guessing(eng):
    rx = {"right": {"sph": -2.0, "cyl": [-1.0, -2.0], "axis": 90}}
    r = eng.search("black frames", rx=rx, trace_on=False)
    assert r["clarify"] and "cyl" in r["clarify"] and r["results"] == []


def test_plain_white_png_is_not_ranked_as_a_match(eng, monkeypatch):
    emb = np.zeros((len(eng.index), 4), np.float32)
    emb[:, 1] = 1.0
    eng.index.photo_emb = emb
    monkeypatch.setattr(embed, "embed", lambda ims: np.array([[1, 0, 0, 0]], np.float32))
    r = eng.search("", photo=Image.new("RGB", (64, 64), "white"), trace_on=False)
    assert r["photo_unmatched"] and r["results"] == [] and "doesn't look like glasses" in r["message"]
    r = eng.search("black frames", photo=Image.new("RGB", (64, 64), "white"), trace_on=False)
    assert r["results"] and not any("photo" in w.lower() for c in r["results"] for w in c["why"])
