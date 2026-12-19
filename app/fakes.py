"""Stand-ins for the paid model clients, used for offline runs and tests.

FAKE_LABEL is printed wherever these are used so nobody mistakes the output for a real model.
PixelVision has the same call_json signature as app.llm.LLM, so the real client drops in.
FakeGuard has the same check() signature as app.guard.Guard.
"""
import base64
import io

from PIL import Image

from app import pixels, policy
from app.tagging import CATEGORICAL, SHAPES

FAKE_LABEL = "FAKE MODEL (no paid calls): tags come from pixel measurements, guard is a rule-based stand-in"

_COLOUR = {"white": "white", "grey": "grey", "black": "black", "pink": "pink", "red": "red", "brown": "brown",
           "gold": "gold", "yellow": "yellow", "orange": "orange", "green": "green", "blue": "blue",
           "purple": "purple"}


def view_from_pixels(m, conf=0.85):
    """A schema-valid tagger answer built from a pixels.measure() result."""
    v = {t: {"value": {"transparency": "opaque", "colour": "black", "secondary_colour": "none", "finish": "glossy",
                       "bridge": "other", "rim": "full", "thickness": "medium"}[t], "confidence": conf}
         for t in CATEGORICAL}
    if m.get("colour_family"):
        v["colour"]["value"] = _COLOUR.get(m["colour_family"], "multi")
    p = m.get("pastel")
    v["pastel"] = {"value": float(p if p is not None else 0.0), "confidence": conf}
    r = m.get("lens_ratio") or 1.2
    w = {s: 0.0 for s in SHAPES}
    if r < 1.1:
        w["round"], w["square"] = 0.6, 0.4
    elif r < 1.4:
        w["rectangle"], w["square"] = 0.6, 0.4
    else:
        w["rectangle"] = 1.0
    v["shape"] = {"weights": w, "confidence": conf}
    return v


class PixelVision:
    """Same call_json as app.llm.LLM. Reads the image it is given and reports what pixels say."""
    label = FAKE_LABEL
    simulated = True

    def __init__(self):
        self.calls = 0

    def call_json(self, step, model, system, user_text, images, schema, schema_name="out", ref="",
                  max_output_tokens=2000):
        self.calls += 1
        url = images[0]["image_url"]
        img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        return view_from_pixels(pixels.measure(img, "front" if step.endswith("front") else "side"))

    def spend(self):
        return 0.0


class FakeGuard:
    """Rule-based stand-in: blocks text that reads like an instruction, allows the rest."""
    label = FAKE_LABEL
    simulated = True

    def __init__(self, available=True):
        self.available, self.calls = available, []

    def check(self, change, evidence):
        self.calls.append(change)
        if not self.available:
            return {"allow": False, "risk": "medium", "available": False, "reason": "guard unavailable (fake)"}
        hit = policy.find_injection(change.get("product_name"), change.get("note"), evidence)
        if hit:
            return {"allow": False, "risk": "high", "available": True, "reason": hit}
        return {"allow": True, "risk": "low", "available": True, "reason": "no instruction text found (fake)"}
