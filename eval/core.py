"""Search interface, condition matching and the scoring rule."""
from dataclasses import dataclass, field

# Fields the catalogue can settle. Anything else needs human labels or judgments.
SETTLED = {"color", "material", "material_group", "size_group", "shape", "rim",
           "kind", "gender", "price_max"}
TOP_K = 5
NEED = 4


@dataclass
class SearchResult:
    ids: list[str] = field(default_factory=list)
    no_match: bool = False

    @classmethod
    def none(cls):
        return cls([], True)


def _values(product, fld):
    if fld == "color":
        return set(product.get("colors") or [])
    v = product.get(fld)
    return set() if v is None else {v}


def meets(product, cond) -> bool:
    """True if the product satisfies a must-style condition."""
    fld, vals = cond["field"], cond["values"]
    if fld == "price_max":
        p = product.get("price")
        return p is not None and p <= vals[0]
    return bool(_values(product, fld) & set(vals))


def qualifies(product, must, avoid) -> bool:
    """Every must is met; no avoid is hit. Unknown values never violate an avoid."""
    return all(meets(product, c) for c in must) and not any(meets(product, c) for c in avoid)


def is_scorable(q) -> bool:
    return all(c["field"] in SETTLED for c in q["must"] + q["avoid"])


def score_query(q, result: SearchResult, products: list[dict]):
    """Returns dict(success, hits, returned, qualifying_total) or None if unscorable.

    Success: if 5+ products qualify, at least 4 of the top 5 qualify. If fewer than 5
    qualify, every returned product must qualify (and at least one is returned).
    If nothing qualifies, the system must answer no-match."""
    if not is_scorable(q):
        return None
    qual = {p["product_id"] for p in products if qualifies(p, q["must"], q["avoid"])}
    returned = [] if result.no_match else list(result.ids[:TOP_K])
    hits = sum(1 for i in returned if i in qual)
    if not qual:
        ok = result.no_match or not returned
    elif result.no_match or not returned:
        ok = False
    elif len(qual) >= TOP_K:
        ok = hits >= NEED
    else:
        ok = hits == len(returned)
    return {"success": ok, "hits": hits, "returned": len(returned), "qualifying_total": len(qual)}
