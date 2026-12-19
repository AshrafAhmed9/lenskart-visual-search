"""Two baselines: BM25 keyword search, and catalogue-filter search."""
import difflib
import math
import re
from collections import Counter

from eval.core import SearchResult

TOKEN = re.compile(r"[a-z0-9]+")


def tokens(s):
    return TOKEN.findall((s or "").lower())


def doc_text(p):
    parts = [p["name"], p["brand"], p["color_raw"], p["material_raw"], p["shape_raw"],
             p["rim_raw"], p["size_raw"], p["kind"], p["gender"], p["collection"], p["model_name"]]
    if p["kind"] == "eyeframe":
        parts.append("eyeglasses glasses")
    elif p["kind"] == "sunglasses":
        parts.append("glasses")
    return " ".join(x for x in parts if x)


class BM25:
    def __init__(self, products, k1=1.2, b=0.75):
        self.ids = [p["product_id"] for p in products]
        self.docs = [Counter(tokens(doc_text(p))) for p in products]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, qtokens, only=None):
        out = []
        for i, d in enumerate(self.docs):
            if only is not None and i not in only:
                continue
            s = 0.0
            for t in qtokens:
                f = d.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            out.append((s, i))
        return out


class KeywordSearch:
    """BM25 over name and catalogue fields. No query understanding at all."""
    name = "keyword"

    def __init__(self, products):
        self.bm = BM25(products)

    def search(self, text) -> SearchResult:
        sc = sorted(((s, i) for s, i in self.bm.scores(tokens(text)) if s > 0),
                    key=lambda x: (-x[0], self.bm.ids[x[1]]))
        if not sc:
            return SearchResult.none()
        return SearchResult([self.bm.ids[i] for _, i in sc[:10]])


# ---- filter baseline -------------------------------------------------------
COLOR = {"black": "black", "brown": "brown", "blue": "blue", "transparent": "transparent",
         "clear": "transparent", "crystal": "transparent", "gunmetal": "gunmetal", "gold": "gold",
         "golden": "gold", "silver": "silver", "red": "red", "grey": "grey", "gray": "grey",
         "purple": "purple", "violet": "purple", "green": "green", "tortoise": "tortoise",
         "demi": "tortoise", "pink": "pink", "white": "white", "orange": "orange",
         "yellow": "yellow", "kala": "black", "kaala": "black", "neela": "blue", "nila": "blue",
         "lal": "red", "hara": "green", "safed": "white", "peela": "yellow", "gulabi": "pink",
         "bhura": "brown", "sunehri": "gold", "chandi": "silver", "baingani": "purple",
         "narangi": "orange", "dhusar": "grey"}
SHAPE = {"round": "round", "square": "square", "rectangle": "rectangle", "rectangular": "rectangle",
         "aviator": "aviator", "geometric": "geometric", "hexagon": "geometric",
         "hexagonal": "geometric", "clubmaster": "clubmaster", "browline": "clubmaster",
         "oval": "oval", "cateye": "cat eye"}
MATERIAL = {"metal": ("material_group", "metal"), "steel": ("material_group", "metal"),
            "stainless": ("material_group", "metal"), "titanium": ("material", "titanium"),
            "acetate": ("material_group", "acetate"), "plastic": ("material_group", "plastic"),
            "tr90": ("material", "tr90"), "polycarbonate": ("material", "polycarbonate")}
KIND = {"sunglasses": "sunglasses", "sunglass": "sunglasses", "shades": "sunglasses",
        "eyeglasses": "eyeframe", "eyeglass": "eyeframe", "eyeframe": "eyeframe",
        "eyeframes": "eyeframe", "spectacles": "eyeframe"}
GENDER = {"men": "men", "mens": "men", "male": "men", "boys": "men", "women": "women",
          "womens": "women", "ladies": "women", "female": "women", "girls": "women"}
SIZE = {"small": "small", "narrow": "small", "chhota": "small", "chota": "small",
        "tiny": "small", "big": "large", "large": "large", "wide": "large", "bada": "large",
        "medium": "medium"}
NEG_BEFORE = {"not", "no", "without", "except", "non", "avoid"}
NEG_AFTER = {"nahi", "nahin", "nhi", "mat"}
PRICE = re.compile(r"(?:under|below|less than|within|upto|up to)\s*(?:rs\.?|inr|₹)?\s*(\d+)")
STOP = {"glasses", "glass", "frame", "frames", "chashma", "specs", "with", "that", "for", "liye", "face", "ke", "ka", "ki"}
VOCAB = {}
for d, kind in ((COLOR, "color"), (SHAPE, "shape"), (MATERIAL, "mat"), (KIND, "kind"),
                (GENDER, "gender"), (SIZE, "size")):
    for w in d:
        VOCAB[w] = kind


def _fix(word):
    """Typo tolerance: exact, else close match against the vocabulary."""
    if word in VOCAB or word in STOP or len(word) < 4:
        return word
    m = difflib.get_close_matches(word, list(VOCAB) + list(NEG_BEFORE), n=1, cutoff=0.8)
    return m[0] if m else word


def parse(text):
    """-> dict field -> (positive set, negative set), plus price_max."""
    text = text.lower()
    price = None
    m = PRICE.search(text)
    if m:
        price = float(m.group(1))
        text = text[:m.start()] + text[m.end():]
    text = text.replace("cat eye", "cateye").replace("cat-eye", "cateye")
    pos = {k: set() for k in ("color", "shape", "material", "material_group", "kind", "gender", "size_group", "rim")}
    neg = {k: set() for k in pos}
    for clause in re.split(r"[,;]", text):
        words = [_fix(w) for w in tokens(clause)]
        negate_scope = False
        for i, w in enumerate(words):
            if w in NEG_BEFORE:
                negate_scope = True
                continue
            kind = VOCAB.get(w)
            if not kind:
                continue
            after = i + 1 < len(words) and words[i + 1] in NEG_AFTER
            if negate_scope and not (i + 1 < len(words) and words[i + 1] in ("or", "and")):
                end_scope = True  # negation covers this term (and "x or y" lists)
            else:
                end_scope = False
            target = neg if (negate_scope or after) else pos
            if kind == "color":
                target["color"].add(COLOR[w])
            elif kind == "shape":
                target["shape"].add(SHAPE[w])
            elif kind == "mat":
                f, v = MATERIAL[w]
                target[f].add(v)
            elif kind == "kind":
                target["kind"].add(KIND[w])
            elif kind == "gender":
                target["gender"].add(GENDER[w])
            elif kind == "size":
                target["size_group"].add(SIZE[w])
            if end_scope:
                negate_scope = False
    if re.search(r"half[ -]rim", text):
        pos["rim"].add("half rim")
    if "rimless" in text:
        pos["rim"].add("rimless")
    if re.search(r"full[ -]rim", text):
        pos["rim"].add("full rim")
    return pos, neg, price


class FilterSearch:
    """Maps query words to catalogue field values and applies them as hard filters.
    Understands simple negation, a few Hinglish colour words, typos and 'under N'.
    Sorts matches by BM25 on the query. Says no-match when the filters empty the set."""
    name = "filter"

    def __init__(self, products):
        self.products = products
        self.bm = BM25(products)

    def search(self, text) -> SearchResult:
        pos, neg, price = parse(text)
        if not any(pos.values()) and not any(neg.values()) and price is None:
            return SearchResult.none()  # nothing mapped to a field
        keep = set()
        for i, p in enumerate(self.products):
            ok = True
            for fld, vals in pos.items():
                if not vals:
                    continue
                have = set(p["colors"]) if fld == "color" else {p.get(fld)}
                if fld == "gender":
                    vals = vals | {"unisex"}
                if not (have & vals):
                    ok = False
                    break
            if ok:
                for fld, vals in neg.items():
                    have = set(p["colors"]) if fld == "color" else {p.get(fld)}
                    if vals and (have & vals):
                        ok = False
                        break
            if ok and price is not None and not (p["price"] is not None and p["price"] <= price):
                ok = False
            if ok:
                keep.add(i)
        if not keep:
            return SearchResult.none()
        pos_words = [w for w in (_fix(x) for x in tokens(text)) if w in VOCAB and w not in NEG_BEFORE]
        sc = sorted(self.bm.scores(pos_words, only=keep), key=lambda x: (-x[0], self.bm.ids[x[1]]))
        return SearchResult([self.bm.ids[i] for _, i in sc[:10]])


SYSTEMS = {"keyword": KeywordSearch, "filter": FilterSearch}
