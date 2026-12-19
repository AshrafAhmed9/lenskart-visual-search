"""Filter on must/avoid, then a weighted score. Arrays are built once at startup.

score = 3.0*photo (photo searches only) + 3.0*look + 1.5*memory + 1.0*face + 1.0*size + 1.0*rx + 0.3*lex + 0.1*pop
  look   shape wishes use overlap 1 - 0.5*sum|target - frame weights| (blend 1.0, pure shape 0.5).
         Mean over must and prefer conditions: must = trust in the tag (catalogue 0.6, photo = its
         confidence, correction 1.0); prefer = degree of match (shape blends use the shape weights,
         pastel uses the pastel score). With no conditions it is 0.5.
  memory tanh of liked(+) / rejected(-) edges: a frame-edge counts by the share of traits
         (colour, shape, material, rim, thickness) the candidate shares with that frame, a trait-edge
         counts 1 on frames that have the trait. Edge weight multiplies.
  face   shape weights . the face rule (graph edges face:<shape> -suits_face-> trait:shape=<s>), -1..1
  size   only when the shopper gives a band. The band itself is a hard filter. Inside it, mm distance from
         the band centre when frame width is known (basis "mm"), otherwise UNKNOWN_FIT = 0.6 (basis "band").
  rx     strong minus power: favours small lenses and full rims, -1..1 scaled by power over -3.
  photo  raw cosine to the uploaded picture, (cos - floor) / (1 - floor) clipped to 0..1, floor = embed.PHOTO_FLOOR
  lex    share of query words found in the frame's name and fields (tie-break)
  pop    purchases / max purchases (tie-break)
"""
import json
import re

import numpy as np

from app.catalog import connect
from app import embed, graph
from app.parse import SHAPES, rx_strength, _C as PARSE_COLOURS

W = dict(photo=3.0, look=3.0, memory=1.5, face=1.0, size=1.0, rx=1.0, lex=0.3, pop=0.1)

# STYLE GUIDANCE, not a measured effect: purchases in the data carry no face signal.
# Common eyewear advice: contrast the face's lines. Values are -1..1 per frame shape.
FACE_RULES = {
    "round":  {"square": 1.0, "rectangle": 1.0, "geometric": 0.6, "browline": 0.6, "cat_eye": 0.2,
               "aviator": 0.0, "oval": -0.3, "round": -1.0},
    "square": {"round": 1.0, "oval": 0.8, "aviator": 0.6, "cat_eye": 0.4, "geometric": 0.0,
               "browline": 0.0, "rectangle": -0.5, "square": -1.0},
    "oval":   {"rectangle": 0.4, "square": 0.4, "aviator": 0.4, "cat_eye": 0.4, "round": 0.3,
               "oval": 0.3, "geometric": 0.3, "browline": 0.3},
    "heart":  {"oval": 0.8, "round": 0.8, "aviator": 0.5, "rectangle": 0.2, "square": 0.0,
               "cat_eye": -0.4, "browline": -0.6, "geometric": 0.0},
    "oblong": {"round": 0.8, "square": 0.6, "aviator": 0.5, "geometric": 0.4, "cat_eye": 0.2,
               "oval": 0.0, "browline": 0.2, "rectangle": -0.8},
}
BLEND_MIN = 0.2
# Size score when the frame has no width in mm. A measured frame scores 1 - 0.5*min(1, |mm - centre| / 8), so
# 0.6 equals a frame 6.4 mm off the band centre: any measured frame within 6 mm of the centre beats an unknown
# one, and an unknown one only beats frames that sit at the very edge of the band.
UNKNOWN_FIT = 0.6
BAND_MM = {"small": 131.0, "medium": 136.0, "large": 142.0}  # centres of catalogue frame widths
CAT = ["colour", "transparency", "shape", "size", "rim", "material", "thickness", "bridge", "gender", "kind"]
MEM_KEYS = ["colour", "shape", "material", "rim", "thickness"]
SOFT = ("style", "occasion")  # opinion lists from photo tags; only ever preferences
HIDDEN_ITEMS = ("lens_case", "accessory", "other")  # item_type values kept out of shopper results...
HIDE_CONF = 0.9  # ...when the photo tag is at least this sure, unless a reviewer unhid the frame
LOOK_TRAITS = {"colour", "transparency", "pastel", "shape", "thickness", "bridge"}
TOK = re.compile(r"[a-z0-9]+")


def _named_colours(name):
    """Canonical colour words explicitly present in a product name."""
    found = set()
    words = TOK.findall(str(name or "").lower())
    for i, word in enumerate(words):
        # A named lens tint is not frame colour. Keep it out of the frame-level
        # avoid set unless the catalogue or secondary-frame tag also supports it.
        if "lens" in words[i + 1:i + 3]:
            continue
        value = PARSE_COLOURS.get(word)
        if value:
            found.add(graph.norm_catalogue("colour", value))
    return found


def all_colour_values(row, traits):
    """Conservative frame colours for an explicit avoid filter, including secondary hues."""
    colours = _named_colours(row.get("name"))
    try:
        colours.update(graph.norm_catalogue("colour", x)
                       for x in json.loads(row.get("colors") or "[]"))
    except (TypeError, ValueError):
        pass
    colour = traits.get("colour") or {}
    primary = graph.norm_catalogue("colour", colour.get("value"))
    if primary:
        colours.add(primary)
    secondary = trusted_secondary_colour(traits)
    if secondary:
        colours.add(secondary)
    return colours - {None, "other"}


def trusted_secondary_colour(traits):
    """Secondary frame hue from a correction or a confident photo tag."""
    secondary = traits.get("secondary_colour") or {}
    value = graph.norm_catalogue("colour", secondary.get("value"))
    source = secondary.get("source")
    try:
        confidence = float(secondary.get("confidence") or 0)
    except (TypeError, ValueError):
        confidence = 0.0
    if value in {None, "none", "other", "multi"}:
        return None
    if source == "correction" or (source == "photo" and confidence >= 0.75):
        return value
    return None


def disputed_colour_values(row, traits):
    """Colour values unsafe to claim when the catalogue, photo review, and name conflict."""
    colour = traits.get("colour") or {}
    main = graph.norm_catalogue("colour", colour.get("value"))
    if not main or colour.get("source") == "correction":
        return set()
    named = _named_colours(row.get("name"))
    if main in named or not named:
        return set()
    # A low-confidence photo alternate may reinforce this mismatch, but does not create
    # one by itself. The primary is contested only because independently named hues
    # explicitly differ from it; trusted corrected_to edges always win.
    return {main}


def photo_scan(index, photo_vec):
    """Best raw cosine over every frame and whether it clears the floor. For search.py: when
    no_confident_match is True the picture is probably not glasses; say so and do not rank by it."""
    emb = getattr(index, "photo_emb", None)
    if emb is None or photo_vec is None or not len(emb):
        return {"best_cosine": None, "no_confident_match": True}
    best = float((emb @ photo_vec).max())
    return {"best_cosine": round(best, 4), "no_confident_match": embed.no_confident_match(best)}


def seed_graph_rules(con):
    """Write the face rule table and the frame size edges into the graph (once)."""
    graph.init(con)
    if con.execute("SELECT 1 FROM edges WHERE rel='suits_face' LIMIT 1").fetchone():
        return
    rows = [(f"face:{f}", "suits_face", graph.trait_node("shape", s), w, "style_guidance", 1, 0)
            for f, d in FACE_RULES.items() for s, w in d.items()]
    con.executemany("INSERT INTO edges (src,rel,dst,weight,source,active,ts) VALUES (?,?,?,?,?,?,?)", rows)
    con.commit()


def face_vector(con, face):
    """shape -> weight from the graph, falling back to the table."""
    vec = {s: 0.0 for s in SHAPES}
    if not face:
        return vec
    face = face.lower()
    edges = graph.neighbors(con, f"face:{face}", "suits_face")
    for e in reversed(edges):
        name, val = graph.split_trait(e["dst"])
        if name == "shape" and val in vec:
            vec[val] = float(e["weight"])
    if not edges:
        vec.update(FACE_RULES.get(face, {}))
    return vec


class Index:
    def __init__(self, con):
        con.row_factory = None
        cols = [r[1] for r in con.execute("PRAGMA table_info(products)")]
        rows = [dict(zip(cols, r)) for r in con.execute("SELECT * FROM products ORDER BY product_id")]
        self.rows = rows
        self.ids = [r["product_id"] for r in rows]
        self.pos = {p: i for i, p in enumerate(self.ids)}
        n = len(rows)
        traits = graph.all_effective_traits(con)
        self.traits = [traits.get(p, {}) for p in self.ids]
        self.arr, self.conf, self.src = {}, {}, {}
        for f in CAT:
            self.arr[f] = np.array([t.get(f, {}).get("value") for t in self.traits], dtype=object)
            self.conf[f] = np.array([t.get(f, {}).get("confidence", 0.0) for t in self.traits], dtype=float)
            self.src[f] = np.array([t.get(f, {}).get("source") for t in self.traits], dtype=object)
        self.mat_specific = np.array([r.get("material") for r in rows], dtype=object)
        self.colourset = []
        self.all_colourset = []
        self.colour_disputed = np.zeros(n, dtype=bool)
        for i, (r, t) in enumerate(zip(rows, self.traits)):
            c = t.get("colour")
            main = graph.norm_catalogue("colour", c.get("value")) if c else None
            if c and c["source"] == "catalogue":
                try:
                    colours = {graph.norm_catalogue("colour", x) for x in json.loads(r.get("colors") or "[]")}
                except (TypeError, ValueError):
                    colours = set()
                colours |= {main}
            else:
                colours = {main} if main else set()
            all_colours = all_colour_values(r, t)

            # An unresolved main colour must not be exact or a close match. Other
            # catalogue colours remain searchable, preserving genuine multi-colour cases.
            contested = disputed_colour_values(r, t)

            if contested:
                colours -= contested
                self.colour_disputed[i] = True
            self.colourset.append(colours - {None})
            self.all_colourset.append(all_colours - {None})
        self.pastel = np.array([t["pastel"]["value"] if "pastel" in t else np.nan for t in self.traits], float)
        self.pastel_conf = np.array([t["pastel"]["confidence"] if "pastel" in t else 0.0 for t in self.traits])
        self.pastel_px = np.full(len(rows), np.nan)  # pixel pastel measurement from the tag evidence
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='tags'").fetchone():
            for pid, ev in con.execute("SELECT product_id,evidence FROM tags WHERE trait='pastel'"):
                try:
                    px = (json.loads(ev).get("pixels") or {}).get("front") or {}
                except (ValueError, TypeError, AttributeError):
                    continue
                if pid in self.pos and px.get("ok") and px.get("pastel") is not None:
                    self.pastel_px[self.pos[pid]] = float(px["pastel"])
        # how sure we are a frame is pastel: the photo tag's confidence, or half the pixel score when only pixels say so
        photo_yes = np.nan_to_num(self.pastel, nan=0.0) >= 0.5
        px_yes = np.nan_to_num(self.pastel_px, nan=0.0) >= 0.5
        self.pastel_yes = photo_yes | px_yes
        self.pastel_rank = np.where(photo_yes, np.maximum(self.pastel_conf, 0.5),
                                    np.where(px_yes, 0.5 * np.nan_to_num(self.pastel_px), 0.0))
        self.soft, self.soft_conf = {}, {}
        for f in SOFT:
            self.soft[f] = [set(filter(None, str(t[f]["value"]).split(","))) if f in t else set()
                            for t in self.traits]
            self.soft_conf[f] = np.array([t[f]["confidence"] or 0.0 if f in t else 0.0 for t in self.traits], float)
        unhid = set()
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='item_unhidden'").fetchone():
            unhid = {r[0] for r in con.execute("SELECT product_id FROM item_unhidden")}
        self.not_eyewear = np.array(
            [(t.get("item_type") or {}).get("source") == "photo" and p not in unhid
             and (t.get("item_type") or {}).get("value") in HIDDEN_ITEMS
             and ((t.get("item_type") or {}).get("confidence") or 0) >= HIDE_CONF
             for p, t in zip(self.ids, self.traits)], bool)
        self.price = np.array([np.nan if r.get("price") is None else r["price"] for r in rows], float)
        self.width = np.array([np.nan if r.get("frame_width_mm") is None else r["frame_width_mm"] for r in rows], float)
        self.lens = np.array([np.nan if r.get("lens_width_mm") is None else r["lens_width_mm"] for r in rows], float)
        self.shape_w = np.zeros((n, len(SHAPES)))
        ix = {s: i for i, s in enumerate(SHAPES)}
        for i, t in enumerate(self.traits):
            s = t.get("shape")
            if s and s["value"] in ix:
                self.shape_w[i, ix[s["value"]]] = 1.0
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='tags'").fetchone():
            for pid, ev in con.execute("SELECT product_id,evidence FROM tags WHERE trait='shape' AND source!='catalogue'"):
                try:
                    w = json.loads(ev).get("merged_weights")
                except (ValueError, TypeError, AttributeError):
                    w = None
                if w and pid in self.pos and self.traits[self.pos[pid]].get("shape", {}).get("source") == "photo":
                    self.shape_w[self.pos[pid]] = [float(w.get(s, 0.0)) for s in SHAPES]
        for i, t in enumerate(self.traits):  # a published correction can carry blend weights
            b = t.get("shape_blend")
            if b and t.get("shape", {}).get("source") == "correction":
                w = graph.decode_blend(b["value"])
                if w:
                    self.shape_w[i] = [float(w.get(s, 0.0)) for s in SHAPES]
        self.shape_ix = ix
        self.shape_photo = np.array([(t.get("shape", {}).get("source") == "photo"
                                      or (t.get("shape", {}).get("source") == "correction" and "shape_blend" in t))
                                     and self.shape_w[i].sum() > 0
                                     for i, t in enumerate(self.traits)], bool)
        pop = dict(con.execute("SELECT product_id,COUNT(*) FROM purchases GROUP BY product_id")) \
            if con.execute("SELECT 1 FROM sqlite_master WHERE name='purchases'").fetchone() else {}
        pa = np.array([pop.get(p, 0) for p in self.ids], float)
        self.pop = pa / pa.max() if pa.size and pa.max() > 0 else pa
        self.doc = [set(TOK.findall(" ".join(str(r.get(k) or "") for k in
                                              ("name", "brand", "color_raw", "material_raw", "shape_raw",
                                               "rim_raw", "size_raw", "kind", "gender")).lower()))
                    for r in rows]
        self._cache = {}
        self.signature = signature(con)

    def __len__(self):
        return len(self.ids)

    # -- conditions ----------------------------------------------------
    def mask(self, cond, conservative=False):
        key = (cond["field"], tuple(map(str, cond["values"])), bool(conservative))
        if key in self._cache:
            return self._cache[key]
        f, v = cond["field"], cond["values"]
        n = len(self)
        if f == "price_max":
            m = np.nan_to_num(self.price, nan=1e18) <= float(v[0])
        elif f == "price_min":
            m = np.nan_to_num(self.price, nan=-1.0) >= float(v[0])
        elif f == "pastel":
            # pastel: the photo score at any confidence, or the pixel measurement
            if "yes" in v:
                m = self.pastel_yes
            else:
                m = np.where(np.isnan(self.pastel), False, (self.pastel < 0.5) & ~self.pastel_yes)
        elif f == "shape_blend":  # real photo weights: every named shape at least BLEND_MIN
            m = self.blend_real(np.arange(n), v)
        elif f in SOFT:
            vs = set(v)
            m = np.array([bool(x & vs) for x in self.soft[f]])
        elif f == "colour":
            vs = set(v)
            colours = self.all_colourset if conservative else self.colourset
            m = np.array([bool(s & vs) for s in colours])
        elif f == "material":
            m = np.isin(self.arr["material"], v) | np.isin(self.mat_specific, v)
        elif f == "gender":
            vs = list(v) if list(v) == ["unisex"] else list(v) + ["unisex"]
            m = np.isin(self.arr["gender"], vs)
        elif f in self.arr:
            m = np.isin(self.arr[f], list(v))
        else:
            m = np.zeros(n, bool)
        m = np.asarray(m, bool)
        if len(self._cache) < 500:
            self._cache[key] = m
        return m

    def blend_union(self, shapes):
        """Frames whose top shape (photo or catalogue) is any named shape. Only for finding close matches."""
        return np.isin(self.arr["shape"], list(shapes))

    def blend_real(self, idx, shapes):
        """True where the photo measured real weight (BLEND_MIN) on every named shape."""
        m = self.shape_photo[idx].copy()
        for sh in shapes:
            m &= self.shape_w[idx, self.shape_ix[sh]] >= BLEND_MIN
        return m

    def overlap(self, idx, weights):
        """1 - 0.5 * sum|target - frame weights|: an exact blend scores 1.0, a pure shape 0.5."""
        t = np.zeros(len(SHAPES))
        for sh, x in weights.items():
            if sh in self.shape_ix:
                t[self.shape_ix[sh]] = float(x)
        return 1 - 0.5 * np.abs(self.shape_w[idx] - t).sum(axis=1)

    def has_values(self, field):
        """False when no frame carries this trait at all (no photo tags yet)."""
        if field == "pastel":
            return bool((~np.isnan(self.pastel)).any())
        if field in SOFT:
            return any(self.soft[field])
        if field in self.arr:
            return any(v is not None for v in self.arr[field])
        return True

    def frame(self, i):
        t = self.traits[i]
        r = self.rows[i]
        return {"product_id": self.ids[i], "traits": t, "shape_w": dict(zip(SHAPES, map(float, self.shape_w[i]))),
                "shape_photo": bool(self.shape_photo[i]), "colours": sorted(self.colourset[i]),
                "avoid_colours": sorted(self.all_colourset[i]), "colour_disputed": bool(self.colour_disputed[i]),
                "material_specific": r.get("material"), "price": r.get("price"),
                "pastel": None if np.isnan(self.pastel[i]) else float(self.pastel[i]),
                "pastel_conf": float(self.pastel_conf[i]),
                "pastel_px": None if np.isnan(self.pastel_px[i]) else float(self.pastel_px[i]), "row": r}

    # -- ranking -------------------------------------------------------
    def candidates(self, must, avoid):
        ok = ~self.not_eyewear
        for c in must:
            ok &= self.mask(c)
        for c in avoid:
            ok &= ~self.mask(c, conservative=True)
        return ok

    def rank(self, must, prefer, avoid, query_tokens=(), face=None, face_vec=None, size=None, rx=None,
             memory=(), exclude=(), k=30, ok=None, photo_vec=None):
        """-> list of (index, components dict), best first."""
        if ok is None:
            ok = self.candidates(must, avoid)
        for pid in exclude:
            if pid in self.pos:
                ok = ok.copy()
                ok[self.pos[pid]] = False
        ok = ok & ~self.not_eyewear
        idx = np.nonzero(ok)[0]
        if idx.size == 0:
            return []
        parts = []
        for c in must:
            f = c["field"]
            if f == "shape_blend":
                parts.append(self.overlap(idx, c["weights"]))
            elif f in self.conf:
                parts.append(self.conf[f][idx] * self.mask(c)[idx])
            elif f == "pastel":
                parts.append(self.pastel_rank[idx] if "yes" in c["values"] else 1 - np.nan_to_num(self.pastel[idx]))
            else:
                parts.append(np.ones(idx.size))
        for c in prefer:
            f = c["field"]
            if f in ("shape", "shape_blend"):
                w = c.get("weights") or {s: 1.0 / len(c["values"]) for s in c["values"]}
                parts.append(self.overlap(idx, w))
            elif f == "pastel":
                parts.append(np.maximum(self.pastel_rank[idx], np.nan_to_num(self.pastel[idx]))
                             if "yes" in c["values"] else 1 - np.nan_to_num(self.pastel[idx]))
            elif f in SOFT:  # an opinion: match counts by the tag's confidence
                parts.append(self.mask(c)[idx] * self.soft_conf[f][idx])
            else:
                parts.append(self.mask(c)[idx].astype(float))
        look = np.mean(parts, axis=0) if parts else np.full(idx.size, 0.5)

        fv = np.array([(face_vec or {}).get(s, 0.0) for s in SHAPES])
        face_s = self.shape_w[idx] @ fv if face_vec else np.zeros(idx.size)

        size_s, basis = np.zeros(idx.size), np.array(["none"] * idx.size, dtype=object)
        if size in BAND_MM:
            mm = self.width[idx]
            have = ~np.isnan(mm)
            size_s = np.where(have, 1 - 0.5 * np.minimum(1, np.abs(np.nan_to_num(mm) - BAND_MM[size]) / 8), UNKNOWN_FIT)
            basis = np.where(have, "mm", "band").astype(object)

        rx_s = np.zeros(idx.size)
        s = min(1.0, max(0.0, (-rx_strength(rx) - 3.0) / 4.0)) if rx else 0.0
        if s > 0:
            lens = self.lens[idx]
            band_small = np.array([{"small": 1.0, "medium": 0.5, "large": 0.0}.get(b, 0.5) for b in self.arr["size"][idx]])
            small = np.where(np.isnan(lens), band_small, np.clip(1 - (np.nan_to_num(lens) - 46) / 16, 0, 1))
            rimp = np.array([{"full": 1.0, "half": 0.4, "rimless": 0.0}.get(b, 0.5) for b in self.arr["rim"][idx]])
            rx_s = s * ((0.5 * small + 0.5 * rimp) - 0.5) * 2

        mem = np.zeros(idx.size)
        for e in memory:
            sign = 1.0 if e["rel"] == "liked" else -1.0
            dst, wgt = e["dst"], float(e.get("weight", 1.0))
            if dst.startswith("frame:") and dst[6:] in self.pos:
                j = self.pos[dst[6:]]
                sim = np.zeros(idx.size)
                used = 0
                for key in MEM_KEYS:
                    if self.arr[key][j] is not None:
                        used += 1
                        sim += (self.arr[key][idx] == self.arr[key][j])
                mem += sign * wgt * (sim / used if used else sim)
            elif dst.startswith("trait:"):
                name, val = graph.split_trait(dst)
                if name in self.arr:
                    mem += sign * wgt * (self.arr[name][idx] == val)
        mem = np.tanh(mem)

        photo, photo_ok = np.zeros(idx.size), True
        if photo_vec is not None and getattr(self, "photo_emb", None) is not None:
            sim = self.photo_emb[idx] @ photo_vec
            # the floor applies to the frames that survived the filters, not to the whole catalogue
            photo_ok = not embed.no_confident_match(float(sim.max()))
            photo = np.clip((sim - embed.PHOTO_FLOOR) / (1 - embed.PHOTO_FLOOR), 0, 1) if photo_ok else photo
        q = set(query_tokens)
        lex = np.array([len(q & self.doc[i]) / len(q) if q else 0.0 for i in idx])
        total = (W["photo"] * photo + W["look"] * look + W["memory"] * mem + W["face"] * face_s + W["size"] * size_s
                 + W["rx"] * rx_s + W["lex"] * lex + W["pop"] * self.pop[idx])
        order = np.lexsort((np.array(self.ids, dtype=object)[idx], -total))[:k]
        out = []
        for o in order:
            out.append((int(idx[o]), {"look": float(look[o]), "memory": float(mem[o]), "photo": float(photo[o]), "photo_active": float(photo_ok),
                                      "photo_cos": float(sim[o]) if photo_vec is not None and getattr(self, "photo_emb", None) is not None else 0.0, "face": float(face_s[o]),
                                      "size": float(size_s[o]), "rx": float(rx_s[o]), "lex": float(lex[o]),
                                      "pop": float(self.pop[idx[o]]), "total": float(total[o]),
                                      "size_basis": str(basis[o])}))
        return out


def signature(con):
    """Changes when corrections or tags change, so the index is rebuilt."""
    a = con.execute("SELECT COUNT(*),COALESCE(MAX(id),0) FROM edges WHERE rel='corrected_to' AND active=1").fetchone() \
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='edges'").fetchone() else (0, 0)
    b = con.execute("SELECT COUNT(*),COALESCE(MAX(created_at),0) FROM tags").fetchone() \
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='tags'").fetchone() else (0, 0)
    u = con.execute("SELECT COUNT(*) FROM item_unhidden").fetchone() \
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='item_unhidden'").fetchone() else (0,)
    return tuple(a) + tuple(b) + tuple(u)
