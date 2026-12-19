import json

import pytest

from app import codex_tagger as ct
from app import tagging
from tests.test_tagging import view


def test_select_excludes_sample_and_caps():
    from app import catalog
    from app.sampling import pick_sample
    try:
        prods = catalog.load_products(ct.APP_DB)
    except Exception:  # noqa: BLE001  no database in a fresh clone
        prods = []
    if len(prods) < 200:
        pytest.skip("needs the full catalogue database (data/app.db), which is not in the repository")
    ids, missing = ct.select_frames(prods)
    banned = {s["product_id"] for s in pick_sample(prods)}
    assert len(ids) == len(set(ids)) == 20 and not banned & set(ids)
    assert set(missing) <= set(ct.NAMED)


def test_tag_view_stores_and_resumes(tmp_path, monkeypatch):
    store = ct.CodexStore(str(tmp_path / "c.db"))
    calls = []

    def fake(images, view_name, **kw):
        calls.append(1)
        return view(), 1.5

    monkeypatch.setattr(ct, "codex_call", fake)
    clean, secs = ct.tag_view(store, "P1", "front", b"img")
    assert clean["colour"]["value"] == "black" and secs == 1.5
    ct.tag_view(store, "P1", "front", b"img")
    assert len(calls) == 1  # second call came from the db


def test_bad_answer_raises_and_records(tmp_path, monkeypatch):
    store = ct.CodexStore(str(tmp_path / "c.db"))
    monkeypatch.setattr(ct, "codex_call", lambda *a, **k: ({"colour": 1}, 1.0))
    with pytest.raises(ct.CodexError):
        ct.tag_view(store, "P1", "front", b"img")
    err = store.con.execute("SELECT error FROM codex_views").fetchone()[0]
    assert err == "schema_mismatch"


def test_multi_matches_names(tmp_path, monkeypatch):
    store = ct.CodexStore(str(tmp_path / "c.db"))
    monkeypatch.setattr(ct, "codex_call", lambda imgs, v: ({"frames": [
        {"image": "b.jpg", **view(colour="red")}, {"image": "a.jpg", **view(colour="blue")}]}, 4.0))
    out, secs = ct.tag_multi(store, [("P1", b"1"), ("P2", b"2")], "front")
    assert out["P1"]["colour"]["value"] == "blue" and out["P2"]["colour"]["value"] == "red"


def test_prompt_has_no_ids():
    p = ct._prompt("front", ["a.jpg"])
    assert "SYN" not in p and "FRONT" in p
