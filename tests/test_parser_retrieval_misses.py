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


def test_pale_shade_phrases_add_pastel_intent_and_keep_color():
    for text in ("lighter pink frames", "pale pink frames", "more pastel pink frames"):
        parsed = lexicon_parse(text)
        assert {"field": "pastel", "values": ["yes"]} in parsed["must"]
        assert {"field": "colour", "values": ["pink"]} in parsed["must"]


def test_pale_shade_phrases_keep_other_conditions_and_negation():
    parsed = lexicon_parse("very pale pink round frames, not black")
    assert {"field": "pastel", "values": ["yes"]} in parsed["must"]
    assert {"field": "colour", "values": ["pink"]} in parsed["must"]
    assert {"field": "shape", "values": ["round"]} in parsed["must"]
    assert {"field": "colour", "values": ["black"]} in parsed["avoid"]
    negative = lexicon_parse("not pale pink frames")
    assert {"field": "pastel", "values": ["yes"]} in negative["avoid"]
    assert {"field": "colour", "values": ["pink"]} in negative["must"]


def test_lighter_frames_and_lightweight_pink_do_not_mean_pastel():
    for text in ("lighter frames", "lightweight pink frames", "pale greenhouse"):
        parsed = lexicon_parse(text)
        assert all(c["field"] != "pastel" for op in ("must", "prefer", "avoid") for c in parsed[op])


def test_not_light_pink_preserves_the_avoid():
    parsed = lexicon_parse("not light pink frames")
    assert {"field": "pastel", "values": ["yes"]} in parsed["avoid"]
    assert {"field": "colour", "values": ["pink"]} in parsed["must"]


def test_cyan_maps_to_blue():
    from app.parse import parse
    r = parse("cyan frames", use_cache=False)
    assert {"field": "colour", "values": ["blue"]} in r["must"]
    assert r["unrecognised"] == []


def test_hinglish_red_and_rose_gold():
    from app.parse import parse
    r = parse("lal wala chashma", use_cache=False)
    assert {"field": "colour", "values": ["red"]} in r["must"] and r["unrecognised"] == []
    assert {"field": "colour", "values": ["pink"]} in parse("rose gold frames", use_cache=False)["must"]


def test_unknown_word_is_reported():
    from app.parse import parse
    assert parse("xyzzy frames", use_cache=False)["unrecognised"] == ["xyzzy"]


import pytest


@pytest.mark.parametrize("q,colour", [
    ("rose gold frames", "pink"), ("rose-gold frames", "pink"), ("rosegold frames", "pink"),
    ("sky blue frames", "blue"), ("sky-blue frames", "blue"), ("skyblue frames", "blue"),
])
def test_hyphenated_and_spaced_colour_phrases_match(q, colour):
    from app.parse import parse
    r = parse(q, use_cache=False)
    assert {"field": "colour", "values": [colour]} in r["must"]
