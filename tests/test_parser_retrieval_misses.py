from app.parse import lexicon_parse


def test_hinglish_pink_cat_eye_request():
    parsed = lexicon_parse("gulabi cat eye chashma women ke liye")
    assert parsed["must"] == [
        {"field": "colour", "values": ["pink"]},
        {"field": "shape", "values": ["cat_eye"]},
        {"field": "gender", "values": ["women"]},
    ]


def test_gunmetal_typos_are_recovered():
    parsed = lexicon_parse("gunmetall round eyegalsses")
    assert parsed["must"] == [
        {"field": "colour", "values": ["gunmetal"]},
        {"field": "shape", "values": ["round"]},
        {"field": "kind", "values": ["eyeframe"]},
    ]


def test_gold_temple_colour_is_not_frame_colour():
    parsed = lexicon_parse("thin gold temples")
    assert parsed["must"] == [{"field": "thickness", "values": ["thin"]}]


def test_explicit_frame_colour_survives_temple_colour():
    parsed = lexicon_parse("gold frame with thin silver arms")
    assert parsed["must"] == [
        {"field": "colour", "values": ["gold"]},
        {"field": "thickness", "values": ["thin"]},
    ]


def test_unseen_temple_colour_synonym_is_removed():
    parsed = lexicon_parse("silver temples, round frame")
    assert parsed["must"] == [{"field": "shape", "values": ["round"]}]
