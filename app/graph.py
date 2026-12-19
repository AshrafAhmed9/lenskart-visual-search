"""Context graph in SQLite: one edges table, nodes are implicit strings.

Node ids: frame:<product_id>, trait:<name>=<value>, shopper:<id>, face:<shape>,
size:<band>, rx:<id>, search:<id>.
Relations used so far: has_trait, liked, rejected, corrected_to, suits_face,
fits_size, searched, bought.

effective_traits() answers "what do we believe about this frame" with a fixed
precedence: an active corrected_to edge, then a photo tag, then the catalogue field.
"""
import json
import time

DDL = (
    """CREATE TABLE IF NOT EXISTS edges (
  id INTEGER PRIMARY KEY AUTOINCREMENT, src TEXT NOT NULL, rel TEXT NOT NULL, dst TEXT NOT NULL,
  weight REAL DEFAULT 1.0, source TEXT DEFAULT '', active INTEGER DEFAULT 1, ts REAL
)""",
    "CREATE INDEX IF NOT EXISTS edges_src ON edges (src, rel, active)",
    "CREATE INDEX IF NOT EXISTS edges_dst ON edges (dst, rel, active)",
)

# catalogue field -> trait name (same names the photo tagger uses where they overlap)
CATALOGUE_TRAITS = {"color": "colour", "shape": "shape", "rim": "rim", "material_group": "material",
                    "size_group": "size", "kind": "kind", "gender": "gender"}
CATALOGUE_CONF = 0.6
# A photo tag beats the catalogue only when it is confident and not flagged for review. Otherwise the
# catalogue value stands (and the photo value is kept as photo_alt); with no catalogue value the photo is used.
PHOTO_MIN_CONF = 0.8
PHOTO_TRAITS = ("transparency", "colour", "secondary_colour", "finish", "bridge", "rim", "thickness",
                "pastel", "shape", "decoration", "style", "occasion", "item_type")


def encode_blend(weights):
    """{'rectangle': 0.6, 'square': 0.4} -> 'rectangle:0.6,square:0.4' (stored in a corrected_to edge)."""
    return ",".join("%s:%s" % (k, round(float(v), 3)) for k, v in sorted(weights.items(), key=lambda kv: -kv[1]))


def decode_blend(text):
    try:
        return {k: float(v) for k, v in (x.split(":") for x in str(text).split(","))}
    except ValueError:
        return None


def init(con):
    # plain execute, not executescript: executescript commits first, which would end a caller's open transaction
    for stmt in DDL:
        con.execute(stmt)


def trait_node(name, value):
    return f"trait:{name}={value}"


def split_trait(node):
    name, _, value = node.removeprefix("trait:").partition("=")
    return name, value


def add_edge(con, src, rel, dst, weight=1.0, source="", commit=True) -> int:
    init(con)
    cur = con.execute("INSERT INTO edges (src,rel,dst,weight,source,active,ts) VALUES (?,?,?,?,?,1,?)",
                      (src, rel, dst, weight, source, time.time()))
    if commit:
        con.commit()
    return cur.lastrowid


def deactivate_edge(con, edge_id):
    init(con)
    con.execute("UPDATE edges SET active=0 WHERE id=?", (edge_id,))
    con.commit()


def neighbors(con, node, rel=None):
    """Active outgoing edges of node, newest first."""
    init(con)
    sql = "SELECT id,src,rel,dst,weight,source,ts FROM edges WHERE src=? AND active=1"
    args = [node]
    if rel:
        sql += " AND rel=?"
        args.append(rel)
    rows = con.execute(sql + " ORDER BY id DESC", args).fetchall()
    return [{"id": r[0], "src": r[1], "rel": r[2], "dst": r[3], "weight": r[4], "source": r[5], "ts": r[6]}
            for r in rows]


def incoming(con, node, rel=None):
    init(con)
    sql = "SELECT id,src,rel,dst,weight,source,ts FROM edges WHERE dst=? AND active=1"
    args = [node]
    if rel:
        sql += " AND rel=?"
        args.append(rel)
    return [{"id": r[0], "src": r[1], "rel": r[2], "dst": r[3], "weight": r[4], "source": r[5], "ts": r[6]}
            for r in con.execute(sql + " ORDER BY id DESC", args).fetchall()]


def norm_catalogue(trait, v):
    """Catalogue spellings -> the tagger's vocabulary."""
    if v is None or v == "":
        return None
    v = str(v).lower()
    if trait == "colour":
        return {"transparent": "clear"}.get(v, v)
    if trait == "shape":
        return {"cat eye": "cat_eye", "clubmaster": "browline"}.get(v, v)
    if trait == "rim":
        return v.removesuffix(" rim")
    return v


def _photo_value(trait, v):
    if v is None:
        return None
    if trait == "pastel":
        try:
            return float(v)
        except ValueError:
            return None
    return v


def _layer(base, row, tags, corrections):
    """Build the effective trait dict from catalogue row, tag rows and correction edges."""
    out = {}
    for fld, trait in CATALOGUE_TRAITS.items():
        v = norm_catalogue(trait, row.get(fld))
        if v is not None:
            out[trait] = {"value": v, "confidence": CATALOGUE_CONF, "source": "catalogue"}
    if norm_catalogue("colour", row.get("color")) == "clear":
        out["transparency"] = {"value": "transparent", "confidence": 0.5, "source": "catalogue"}
    for trait, (val, conf, src, nr) in tags.items():
        if src == "catalogue" or trait not in PHOTO_TRAITS:
            continue  # tagger fallback rows just echo the catalogue
        val = _photo_value(trait, val)
        if val is None:
            continue
        conf = conf if conf is not None else 0.5
        sure = conf >= PHOTO_MIN_CONF and not nr
        if trait in out and not sure and trait in HARD_TRAITS:
            out[trait]["photo_alt"] = {"value": val, "confidence": conf, "needs_review": bool(nr)}
            continue
        out[trait] = {"value": val, "confidence": conf, "source": "photo"}
    for trait, val in corrections.items():
        out[trait] = {"value": val, "confidence": 1.0, "source": "correction"}
    return out


HARD_TRAITS = {"colour", "shape", "rim", "transparency"}  # traits the catalogue also states


def _tags_table(con):
    return con.execute("SELECT 1 FROM sqlite_master WHERE name='tags'").fetchone() is not None


def effective_traits(con, product_id):
    init(con)
    cur = con.cursor()
    cur.row_factory = None
    cols = [r[1] for r in con.execute("PRAGMA table_info(products)")]
    r = con.execute("SELECT * FROM products WHERE product_id=?", (product_id,)).fetchone()
    row = dict(zip(cols, tuple(r))) if r is not None else {}
    tags = {}
    if _tags_table(con):
        for t, v, c, s, nr in con.execute("SELECT trait,value,confidence,source,needs_review FROM tags "
                                          "WHERE product_id=?", (product_id,)):
            tags[t] = (v, c, s, nr)
    corr = {}
    for e in reversed(neighbors(con, f"frame:{product_id}", "corrected_to")):  # oldest first, newest wins
        name, val = split_trait(e["dst"])
        corr[name] = val
    return _layer(None, row, tags, corr)


def all_effective_traits(con):
    """Bulk version for ranking at startup: {product_id: traits}."""
    init(con)
    cols = [r[1] for r in con.execute("PRAGMA table_info(products)")]
    rows = {r[0]: dict(zip(cols, tuple(r))) for r in con.execute("SELECT * FROM products")}
    tags = {}
    if _tags_table(con):
        for p, t, v, c, s, nr in con.execute("SELECT product_id,trait,value,confidence,source,needs_review FROM tags"):
            tags.setdefault(p, {})[t] = (v, c, s, nr)
    corr = {}
    for src, dst in con.execute("SELECT src,dst FROM edges WHERE rel='corrected_to' AND active=1 ORDER BY id"):
        name, val = split_trait(dst)
        corr.setdefault(src.removeprefix("frame:"), {})[name] = val
    return {p: _layer(None, row, tags.get(p, {}), corr.get(p, {})) for p, row in rows.items()}


def shape_weights(con, product_id):
    """Merged shape weights from the tagger evidence, or None."""
    if not _tags_table(con):
        return None
    r = con.execute("SELECT evidence FROM tags WHERE product_id=? AND trait='shape' AND source!='catalogue'",
                    (product_id,)).fetchone()
    try:
        return json.loads(r[0]).get("merged_weights") if r else None
    except (ValueError, AttributeError, TypeError):
        return None
