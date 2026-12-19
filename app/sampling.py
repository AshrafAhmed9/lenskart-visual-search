"""Pick the 60 frames to hand-label. Uses catalogue hints only to oversample
likely hard cases; the label page never shows those hints."""
import random

N_TOTAL, N_DEV = 60, 20
SEED = 20261219
LIGHT = {"pink", "white", "grey", "yellow", "orange"}
HINT_WORDS = ("transparent", "crystal", "clear", "milky", "pastel", "gradient", "translucent")
BETWEEN_SHAPES = {"geometric", "clubmaster", "oval", "aviator"}
QUOTAS = [("transparent", 18), ("light", 14), ("between", 14)]


def _bucket(p):
    name = (p["name"] or "").lower()
    out = set()
    if "transparent" in p["colors"] or any(w in name for w in HINT_WORDS):
        out.add("transparent")
    if set(p["colors"]) & LIGHT or "light" in name or "milky" in name:
        out.add("light")
    if p["shape"] in BETWEEN_SHAPES:
        out.add("between")
    return out


def pick_sample(products, seed=SEED, n=N_TOTAL, n_dev=N_DEV):
    """-> list of {product_id, split}; dev first, then held-out. Deterministic."""
    rng = random.Random(seed)
    ok = sorted((p for p in products if p["front_path"] and p["side_path"]),
                key=lambda p: p["product_id"])
    chosen: list[str] = []
    by_id = {p["product_id"]: p for p in ok}
    for key, quota in QUOTAS:
        pool = [p["product_id"] for p in ok if key in _bucket(p) and p["product_id"] not in chosen]
        rng.shuffle(pool)
        chosen += pool[:quota]
    rest = [p["product_id"] for p in ok if p["product_id"] not in chosen]
    rng.shuffle(rest)
    chosen += rest[: max(0, n - len(chosen))]
    chosen = chosen[:n]
    rng.shuffle(chosen)
    return [{"product_id": pid, "split": "dev" if i < n_dev else "test"}
            for i, pid in enumerate(chosen)]
