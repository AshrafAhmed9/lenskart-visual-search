"""The search pipeline: parse, filter, rank, verify, cards. Every step is traced."""
import sqlite3
import threading
import numpy as np
import time

from app import deadends, embed, graph, parse as parser, rank, trace, verify
from app.catalog import DEFAULT_DB
from app.parse import rx_conflict, validate_rx

TOP = 10
POOL = 40
FILL_TO = 5  # when fewer frames pass every hard condition, add labelled near frames up to this many
NEAR_HARD = {"price_max", "price_min", "size", "gender", "kind"}  # never bent to fill a list
RELAX_ORDER = ["shape_blend", "price_max", "price_min", "colour", "material", "thickness", "bridge", "transparency", "pastel", "shape",
               "rim", "kind", "gender", "size"]


def _con(path):
    con = sqlite3.connect(path, timeout=30)
    return con


class _Borrowed:
    """A connection the Engine does not own: everything passes through, close() does nothing."""
    def __init__(self, con):
        self._con = con

    def __getattr__(self, name):
        return getattr(self._con, name)

    def close(self):
        pass


class Engine:
    def __init__(self, db_path=DEFAULT_DB, llm=None, vision=None, con=None):
        """con: search an already-open connection (a staging copy) instead of a file. Nothing is written to it
        at start-up and nothing is recorded when searching, so it can be used for checks."""
        self.db_path, self.llm, self.vision = db_path, llm, vision
        self.borrowed = con
        self.lock = threading.Lock()
        own = self._open()
        try:
            if con is None:
                graph.init(own)
                trace.init(own)
                rank.seed_graph_rules(own)
                build_graph(own)
            self.index = rank.Index(own)
        finally:
            own.close()

    def _open(self):
        return _Borrowed(self.borrowed) if self.borrowed is not None else _con(self.db_path)

    def _photo_matrix(self, ix):
        """Frame embedding matrix for this index, built on first photo search (cached on disk by image hash)."""
        if getattr(ix, "photo_emb", None) is None:
            with self.lock:
                if getattr(ix, "photo_emb", None) is None:
                    paths = {r["product_id"]: r["front_path"] for r in ix.rows if r.get("front_path")}
                    vecs = embed.frame_embeddings(paths)
                    d = len(next(iter(vecs.values()))) if vecs else 512
                    m = np.zeros((len(ix), d), np.float32)
                    for pid, v in vecs.items():
                        m[ix.pos[pid]] = v
                    ix.photo_emb = m
        return ix.photo_emb

    def _refresh(self, con):
        if rank.signature(con) != self.index.signature:
            with self.lock:
                if rank.signature(con) != self.index.signature:
                    self.index = rank.Index(con)

    # -- shoppers ------------------------------------------------------
    def customer(self, cid):
        con = self._open()
        try:
            con.row_factory = sqlite3.Row
            r = con.execute("SELECT * FROM customers WHERE customer_id=?", (cid,)).fetchone()
            if not r:
                return None
            r = dict(r)
            rx = {}
            for eye in ("right", "left"):
                d = {}
                for k in ("sph", "cyl", "axis"):
                    v = (r.get(f"{k}_{eye}") or "").strip()
                    if v:
                        try:
                            d[k] = float(v)
                        except ValueError:
                            pass
                if d:
                    rx[eye] = d
            mem = graph.neighbors(con, f"shopper:{cid}", "liked") + graph.neighbors(con, f"shopper:{cid}", "rejected")
            bought = [e["dst"][6:] for e in graph.neighbors(con, f"shopper:{cid}", "bought")]
            return {"customer_id": cid, "face_shape": (r.get("face_shape") or "").lower() or None,
                    "gender": r.get("customer_gender"), "age_band": r.get("age_band"), "vision": r.get("vision"),
                    "rx": rx or None, "bought": bought,
                    "memory": [{"edge_id": e["id"], "rel": e["rel"], "dst": e["dst"], "weight": e["weight"]}
                               for e in mem]}
        finally:
            con.close()

    def feedback(self, run_id, product_id, kind, note="", shopper_id=None):
        """kind: like | reject | wrong. like/reject also write a memory edge for the shopper."""
        con = self._open()
        try:
            trace.init(con)
            con.execute("INSERT INTO feedback (run_id,product_id,kind,note,ts) VALUES (?,?,?,?,?)",
                        (run_id, product_id, kind, note or "", time.time()))
            con.commit()
            if shopper_id and kind in ("like", "reject"):
                node, rel, opp = f"shopper:{shopper_id}", "liked" if kind == "like" else "rejected", \
                    "rejected" if kind == "like" else "liked"
                for e in graph.neighbors(con, node, opp):
                    if e["dst"] == f"frame:{product_id}":
                        graph.deactivate_edge(con, e["id"])
                if not any(e["dst"] == f"frame:{product_id}" for e in graph.neighbors(con, node, rel)):
                    graph.add_edge(con, node, rel, f"frame:{product_id}", 1.0, "feedback")
            return {"ok": True}
        finally:
            con.close()

    # -- search --------------------------------------------------------
    def search(self, text, shopper_id=None, face_shape=None, size=None, rx=None, k=TOP, trace_on=True,
               run_id=None, known_ids=None, photo=None, signed_in=False):
        t_all = time.perf_counter()
        run_id = run_id or trace.new_run_id()
        con = self._open()
        steps = []

        def log(name, inputs, output, t0, verdict=None, cost=0.0):
            ms = (time.perf_counter() - t0) * 1000
            steps.append({"name": name, "ms": round(ms, 2), "verdict": verdict})
            if trace_on:
                trace.step(con, run_id, name, inputs, output, ms, cost, verdict)
        try:
            self._refresh(con)
            ix = self.index
            t0 = time.perf_counter()
            photo_vec, photo_unmatched = None, False
            if photo is not None:  # PIL image, already decoded by embed.decode_upload
                t0 = time.perf_counter()
                self._photo_matrix(ix)
                photo_vec = embed.embed([photo])[0]
                log("photo_embed", {"model": embed.MODEL_NAME, "size": list(photo.size)},
                    {"dim": int(photo_vec.shape[0])}, t0, "ok")
                t_scan = time.perf_counter()
                scan = rank.photo_scan(ix, photo_vec)
                photo_unmatched = scan["no_confident_match"]
                log("photo_scan", {}, scan, t_scan, "no_confident_match" if photo_unmatched else "ok")
                if photo_unmatched:
                    photo_vec = None  # never rank by a picture that is probably not glasses
            t0 = time.perf_counter()
            p = parser.parse(text, self.llm)
            log("parse", {"text": text}, {k_: p[k_] for k_ in ("must", "prefer", "avoid", "face_shape", "rx",
                                                              "clarify", "degraded", "source", "suspicious",
                                                              "cached")}, t0,
                "degraded" if p["degraded"] else "ok")
            must, prefer, avoid = p["must"], p["prefer"], p["avoid"]
            cust = self.customer(shopper_id) if shopper_id and shopper_id.startswith("SYN-") else None
            if cust and not signed_in:  # signed out: a shopper id alone must not pull in a stored prescription
                cust = {**cust, "rx": None}
            face = (face_shape or p["face_shape"] or (cust or {}).get("face_shape") or "").lower() or None
            if face and face not in rank.FACE_RULES:
                face = None
            rxv = rx or p["rx"] or (cust or {}).get("rx")
            clarify = p["clarify"] or (rx_conflict(rx, p["rx"]) if rx and p["rx"] else None) or (validate_rx(rx) if rx else None) or (validate_rx(rxv) if rxv else None) \
                or parser.size_conflict({**p, "prefer": p["prefer"] if p["source"] == "lexicon" else []},
                                        size.lower() if size else None)  # a model's guess never overrides the control
            if size:
                size = size.lower()
                strip = lambda cs: [c for c in cs if c["field"] != "size"]  # noqa: E731
                must, prefer, avoid = strip(must), strip(prefer), strip(avoid)
                must = must + [{"field": "size", "values": [size]}]
            # a blend request ("between round and square") is a hard condition on photo shape weights
            for c in [c for c in prefer if c["field"] == "shape" and len(c.get("weights") or {}) >= 2]:
                prefer.remove(c)
                must = must + [{"field": "shape_blend", "values": list(c["weights"]), "weights": c["weights"]}]
            wishes = (list(must), list(prefer), list(avoid))  # what the shopper asked, before anything is relaxed
            # a must on a trait nobody has data for cannot be checked: treat it as a wish and say so
            unavailable = [c["field"] for c in must if not ix.has_values(c["field"])]
            if unavailable:
                prefer = prefer + [c for c in must if c["field"] in unavailable]
                must = [c for c in must if c["field"] not in unavailable]
            base = {"unavailable": unavailable, "run_id": run_id, "query": text, "parsed": {"must": must, "prefer": prefer, "avoid": avoid},
                    "face_shape": face, "size": size, "rx": rxv, "degraded": p["degraded"],
                    "suspicious_input": p["suspicious"], "unrecognised": p.get("unrecognised") or [], "photo_unmatched": photo_unmatched, "trace_url": f"/api/trace/{run_id}",
                    "tag_basis": "photo" if (ix.src["colour"] == "photo").any() else "catalogue_only"}
            if clarify:
                log("clarify", {}, {"question": clarify}, time.perf_counter(), "needs_answer")
                return self._finish(base, [], False, None, clarify, steps, t_all)

            if photo_unmatched and not (must or prefer or avoid):
                return self._finish(base, [], True, None, None, steps, t_all)
            node = f"shopper:{shopper_id}" if shopper_id else None
            memory, excluded = [], set()
            if node:
                memory = graph.neighbors(con, node, "liked") + graph.neighbors(con, node, "rejected")
                excluded = {e["dst"][6:] for e in memory if e["rel"] == "rejected" and e["dst"].startswith("frame:")}
            fvec = rank.face_vector(con, face)
            qtok = [w for w in parser.tokens(text) if len(w) > 2 and w not in parser._FILLER]

            def run(m, a, pr):
                t1 = time.perf_counter()
                ranked = ix.rank(m, pr, a, qtok, face, fvec if face else None, size, rxv, memory, excluded, POOL,
                                 photo_vec=photo_vec)
                # A requested colour is never silently weakened to a label that conflicts
                # with the frame's explicit name/photo evidence.
                if any(c["field"] == "colour" for c in wishes[0]):
                    ranked = [(i, score) for i, score in ranked if not ix.colour_disputed[i]]
                return ranked, t1

            t0 = time.perf_counter()
            ranked, t1 = run(must, avoid, prefer)
            if photo_vec is not None and ranked and ranked[0][1].get("photo_active") == 0.0:
                base["photo_text_only"] = True  # no frame that fits the words looks like the photo
            log("filter_rank", {"must": must, "avoid": avoid, "prefer": prefer, "size_hard": size},
                {"candidates": int(ix.candidates(must, avoid).sum()), "pool": len(ranked)}, t0,
                "ok" if ranked else "no_match")
            relaxed = None
            if not ranked:
                t_relax = time.perf_counter()
                relaxed, ranked = self._relax(ix, must, avoid, prefer, run, size)
                log("relax", {"tried": [c["field"] for c in must + avoid]}, {"relaxed": relaxed}, t_relax,
                    "relaxed" if relaxed else "no_match")
                if relaxed:
                    if relaxed["cond"]["field"] == "shape_blend":
                        prefer = prefer + [relaxed["cond"]]
                    must = [c for c in must if c is not relaxed["cond"]]
                    avoid = [c for c in avoid if c is not relaxed["cond"]]
                    relaxed = {"op": relaxed["op"], "field": relaxed["cond"]["field"],
                               "values": relaxed["cond"]["values"]}
            t0 = time.perf_counter()
            frames = [(ix.frame(i), comp) for i, comp in ranked]
            kept, dropped = verify.verify([f for f, _ in frames], must, avoid,
                                          known_ids if known_ids is not None else set(ix.ids))
            comp_by = {f["product_id"]: c for f, c in frames}
            log("verify", {"checked": len(frames)}, {"kept": len(kept), "dropped": dropped}, t0,
                "ok" if not dropped else "dropped")
            t0 = time.perf_counter()

            def log_evidence(fr, cond, res):
                log("verify_evidence", {"frame": fr["product_id"], "condition": {"field": cond["field"], "values": cond["values"]}},
                    {"evidence": res["evidence"], "verdict": res["verdict"]}, t0, res["verdict"])
            kept, ev_dropped = verify.evidence_filter(con, kept, must, 3, log_evidence)
            dropped = list(dropped) + ev_dropped
            kept = kept[:k]
            exact_n, close_why = len(kept), {}
            if relaxed is None and len(kept) < min(k, FILL_TO):
                near = self._near(ix, must, avoid, prefer, qtok, face, fvec, size, rxv, memory, excluded, photo_vec,
                                  {f["product_id"] for f in kept}, min(k, FILL_TO) - len(kept))
                nf = [(ix.frame(i), comp) for i, comp in near]
                hard = [c for c in must if c["field"] in NEAR_HARD]
                nkept, ndrop = verify.verify([f for f, _ in nf], hard, avoid,
                                             known_ids if known_ids is not None else set(ix.ids))
                dropped = list(dropped) + ndrop
                for f, comp in nf:
                    comp_by[f["product_id"]] = comp
                for f in nkept:
                    close_why[f["product_id"]] = "; ".join(self._differs(f, c) for c in must
                                                           if not verify.matches(f, c))
                kept = kept + nkept
            vis = verify.vision_check(kept, must + avoid, self.vision, 0.8)
            if vis["status"] != "inactive":
                log("vision_check", {"top": [f["product_id"] for f in kept[:3]]}, vis, time.perf_counter(), "ran")
            conds = must + prefer
            cards = [self._card(f, comp_by[f["product_id"]], conds, face, size, rxv, vis, close_why.get(f["product_id"]))
                     for f in kept]
            if relaxed:
                relaxed_cond = {"field": relaxed["field"], "values": relaxed["values"]}
                for card in cards:
                    card["close_match"] = True
                    difference = self._differs(ix.frame(ix.pos[card["product_id"]]), relaxed_cond)
                    if difference:
                        card["why"].append("Closest: " + difference)
            no_match = not exact_n or relaxed is not None
            base["exact_count"] = 0 if relaxed is not None else exact_n
            self._note_dead_end(con, run_id, text, wishes, p, no_match, relaxed, unavailable, size, trace_on,
                                request={"text": text, "shopper_id": shopper_id, "face_shape": face_shape,
                                         "size": size, "rx": rx})
            return self._finish(base, cards, no_match, relaxed, None, steps, t_all, dropped, vis["status"])
        finally:
            if trace_on:  # one step for the whole request, so the trace total isn't the sum of the parts it logged
                try:
                    trace.step(con, run_id, "request_total", {}, {}, (time.perf_counter() - t_all) * 1000, 0, "done")
                except Exception:  # noqa: BLE001
                    pass
            con.close()

    def _note_dead_end(self, con, run_id, text, wishes, p, no_match, relaxed, unavailable, size, trace_on=True,
                       request=None):
        """Record searches that found nothing, relaxed a condition, or could not check one."""
        if p["suspicious"] or self.borrowed is not None or not trace_on:
            return
        reasons = []
        if no_match and not relaxed:
            reasons.append("no_match")
        if relaxed:
            reasons.append("relaxed:%s" % relaxed["field"])
        if unavailable:
            reasons.append("unchecked:%s" % ",".join(unavailable))
        if not reasons:
            return
        must, prefer, avoid = wishes
        try:  # the size band stays in the conditions: it is part of what the shopper asked for
            deadends.record(con, run_id, text, must, prefer, avoid, " ".join(reasons), request=request)
        except Exception as e:  # noqa: BLE001  recording must never break a search
            del e  # the search result matters more than the log line

    def _near(self, ix, must, avoid, prefer, qtok, face, fvec, size, rxv, memory, excluded, photo_vec, have, need):
        """Frames that fail one or two of the soft must conditions (but keep price, size, gender, kind and every
        avoid), nearest first. A colour that only a low-confidence photo tag supports counts half a miss."""
        soft = [c for c in must if c["field"] not in NEAR_HARD]
        if not soft or need <= 0:
            return []
        hard = [c for c in must if c["field"] in NEAR_HARD]
        miss = np.zeros(len(ix))
        for c in soft:
            miss += ~ix.mask(c)
            if c["field"] == "shape_blend":  # a frame with only the top shape is one miss, any other shape is out
                miss += 3 * ~ix.blend_union(c["values"])
            if c["field"] == "colour":
                alt = np.array([(t.get("colour", {}).get("photo_alt") or {}).get("value") in c["values"]
                                or (t.get("colour", {}).get("source") == "photo"
                                    and t["colour"]["value"] in c["values"]) for t in ix.traits])
                miss -= 0.5 * (alt & ~ix.mask(c))
        ok = ix.candidates(hard, avoid) & (miss > 0) & (miss <= 2)
        if any(c["field"] == "colour" for c in must):
            ok &= ~ix.colour_disputed
        ranked = ix.rank(hard, prefer + soft, avoid, qtok, face, fvec if face else None, size, rxv, memory,
                         set(excluded) | set(have), POOL, ok=ok, photo_vec=photo_vec)
        ranked.sort(key=lambda r: (miss[r[0]], -r[1]["total"]))
        return ranked[:need]

    @staticmethod
    def _differs(fr, c):
        """What a near frame has instead of what was asked, for the 'close match' label."""
        f, vals, t = c["field"], c["values"], fr["traits"]
        asked = "/".join(str(x).replace("_", " ") for x in vals)
        if f == "pastel":
            p = fr["pastel"]
            return "not pastel (score %.1f)" % p if "yes" in vals and p is not None else "pastel not measured"
        if f == "shape_blend":
            top = str(t.get("shape", {}).get("value") or "unknown").replace("_", " ")
            return ("closest: %s shape, no blend measured" % top if not fr.get("shape_photo")
                    else "closest: %s shape, blend weights under 0.2" % top)
        if f == "shape":
            return "shape is %s, asked %s" % (str(t.get("shape", {}).get("value") or "unknown").replace("_", " "), asked)
        if f == "colour":
            alt = (t.get("colour", {}).get("photo_alt") or {})
            have = ", ".join(fr["colours"][:2]) or "unknown"
            note = " (photo tag says %s, low confidence)" % alt["value"] if alt.get("value") in vals else ""
            return "colour is %s, asked %s%s" % (have, asked, note)
        return "%s is %s, asked %s" % (f, str(t.get(f, {}).get("value") or "unknown").replace("_", " "), asked)

    def _relax(self, ix, must, avoid, prefer, run, size):
        """Drop one named condition (never the hard size band) and return what is nearest."""
        # a blend is never dropped here: frames with only the top shape come back as labelled close matches instead
        tries = [("must", c) for c in must if not (size and c["field"] == "size") and c["field"] != "shape_blend"] \
            + [("avoid", c) for c in avoid if c["field"] != "colour"]
        scored = []
        for op, c in tries:
            m = [x for x in must if x is not c]
            a = [x for x in avoid if x is not c]
            n = int(ix.candidates(m, a).sum())
            if n:
                scored.append((-min(n, 5), RELAX_ORDER.index(c["field"]) if c["field"] in RELAX_ORDER else 99, op, c))
        if not scored:
            return None, []
        scored.sort(key=lambda s: s[:2])
        _, _, op, c = scored[0]
        m = [x for x in must if x is not c]
        a = [x for x in avoid if x is not c]
        ranked, _ = run(m, a, prefer + ([c] if c["field"] == "shape_blend" else []))
        return {"op": op, "cond": c}, ranked

    @staticmethod
    def _claims(fr, conds):
        """(claimed, not_confirmed). A condition is claimed only when this frame passes it on evidence."""
        t, said, unknown = fr["traits"], [], []
        for c in conds:
            f, vals = c["field"], c["values"]
            if f == "pastel":
                known = fr["pastel"] is not None
            elif f == "shape_blend":
                known = bool(fr.get("shape_photo"))
            elif f in ("price_max", "price_min"):
                known = fr["price"] is not None
            elif f == "colour":
                known = bool(fr["colours"])
            elif f == "material":
                known = f in t or fr["material_specific"] is not None
            else:
                known = f in t
            if not known:
                unknown.append("shape blend" if f == "shape_blend" else f)
                continue
            if not verify.matches(fr, c):
                continue  # a wish this frame does not meet is never claimed
            if f == "price_max":
                said.append(f"under Rs {int(float(vals[0]))}")
            elif f == "price_min":
                said.append(f"from Rs {int(float(vals[0]))}")
            elif f == "pastel":
                if "yes" not in vals:
                    said.append("not pastel")
                elif (fr["pastel"] or 0.0) >= 0.5:
                    said.append("pastel (photo, confidence %.1f)" % fr["pastel_conf"])
                else:
                    said.append("pastel (pixel measurement %.1f)" % fr["pastel_px"])
            elif f == "shape_blend":
                said.append("between " + " and ".join(x.replace("_", " ") for x in c["values"]) + " (photo weights)")
            else:
                if f == "colour":
                    hit = [c for c in fr["colours"] if c in vals]
                else:
                    hit = [t.get(f, {}).get("value")] if t.get(f, {}).get("value") in vals else []
                label = str((hit or vals)[0]).replace("_", " ")  # the value this frame has, not the first one asked
                src = t.get(f, {}).get("source")
                said.append(f"{label} {f}" if f in ("size", "rim") else label)
                if src in ("catalogue", "photo") and f in ("colour", "transparency", "shape", "rim"):
                    said[-1] += " (%s)" % src
        return said, unknown

    @staticmethod
    def _suggestions(fr, soft):
        """Visual reasons behind a style or occasion match, worded as a suggestion, never a fact."""
        t, out = fr["traits"], []
        shape = str(t.get("shape", {}).get("value") or "").replace("_", " ")
        for c in soft:
            have = set(filter(None, str(t.get(c["field"], {}).get("value") or "").split(",")))
            hit = [v for v in c["values"] if v in have]
            conf = t.get(c["field"], {}).get("confidence")
            if not hit or not conf or t[c["field"]].get("source") != "photo":
                continue
            looks = [str(t.get("finish", {}).get("value") or "").replace("other", "") + " "
                     + str(t.get("colour", {}).get("value") or "")]
            words = [w for w in str(t.get("style", {}).get("value") or "").split(",") if w and w != hit[0]][:1]
            looks.append(" ".join(words + [shape]))
            deco = t.get("decoration", {}).get("value")
            if deco and deco != "none":
                looks.append("with " + deco)
            out.append("Suggestion, %s: %s. A model's opinion from the photo, confidence %.1f"
                       % (hit[0], ", ".join(x.strip() for x in looks if x.strip()), conf))
        return out

    def _card(self, fr, comp, conds, face, size, rx, vis, close=None):
        r, t = fr["row"], fr["traits"]
        why = []
        soft = [c for c in conds if c["field"] in rank.SOFT]
        said, unknown = self._claims(fr, [c for c in conds if c["field"] not in rank.SOFT])
        if close:
            why.append("close match: " + close)
        why.extend(self._suggestions(fr, soft))
        if said:
            why.append("Matches what you asked for: " + ", ".join(dict.fromkeys(said)))
        if unknown:
            why.append("Not confirmed for this frame: " + ", ".join(dict.fromkeys(unknown)))
        if face and comp["face"] >= 0.3:
            why.append(f"Style guidance: {t.get('shape', {}).get('value', '').replace('_', ' ')} frames balance a "
                       f"{face} face")
        elif face and comp["face"] <= -0.3:
            why.append(f"Style guidance: this shape is a weaker pick for a {face} face")
        if size:
            mm = r.get("frame_width_mm")
            why.append(f"Size {size}: {int(mm)} mm wide" if comp["size_basis"] == "mm" and mm
                       else f"Size {size}: from the catalogue size band (no width in mm)")
        if comp["rx"] > 0.1:
            why.append("Small lens and full rim suit a strong minus prescription")
        elif comp["rx"] < -0.1:
            why.append("Large lens or thin rim is less ideal for a strong minus prescription")
        if comp.get("photo", 0) >= 0.6:
            why.append("Looks similar to your photo")
        if comp["memory"] > 0.1:
            why.append("Similar to frames you liked")
        elif comp["memory"] < -0.1:
            why.append("Ranked lower: similar to frames you passed on")
        warn = verify.warnings(fr, [c for c in conds if c["field"] != "shape_blend"])
        it = t.get("item_type", {})
        if it.get("source") == "photo" and it.get("value") not in (None, "frame", "sunglasses"):
            warn.append("flagged: may not be a frame (photo looks like a %s); a person will check" %
                        str(it["value"]).replace("_", " "))
        if fr["product_id"] in vis.get("unverified", []):
            warn.append("photo check timed out: unverified")
        if vis.get("results", {}).get(fr["product_id"]) is False:
            warn.append("photo check disagrees")
        pid = fr["product_id"]
        return {"product_id": pid, "name": r.get("name"), "brand": r.get("brand"), "price": r.get("price"),
                "kind": r.get("kind"), "shape": t.get("shape", {}).get("value"),
                "colour": t.get("colour", {}).get("value"), "size_band": t.get("size", {}).get("value"),
                "photo": f"/photo/{pid}/front" if r.get("front_path") else r.get("image_url"),
                "photo_fallback": r.get("image_url"), "why": why[:4], "warnings": warn,
                "close_match": bool(close), "score": round(comp["total"], 3), "components": {k: round(v, 3) for k, v in comp.items()
                                                                 if k != "size_basis"},
                "size_basis": comp["size_basis"]}

    def _finish(self, base, cards, no_match, relaxed, clarify, steps, t_all, dropped=(), vision="inactive"):
        ms = (time.perf_counter() - t_all) * 1000
        msg = None
        if clarify:
            msg = clarify
        elif no_match and relaxed:
            msg = (f"Nothing matches all of it. Closest frames below, with "
                   f"{'not ' if relaxed['op'] == 'avoid' else ''}{relaxed['field']} "
                   f"{'/'.join(map(str, relaxed['values']))} relaxed.")
        elif no_match and not cards:
            msg = "No frames match that, and no single change would fix it."
        if not msg and cards and base.get("exact_count", len(cards)) < len(cards):
            n = base["exact_count"]
            msg = ("%d frame%s match everything. " % (n, "" if n == 1 else "s") if n else "Nothing matches everything. ") \
                + "The rest are close matches, each says what differs."
        if base.get("photo_text_only"):
            msg = ("Your photo doesn't look like any frame that fits your words, so these results use your words "
                   "only. " + (msg or "")).strip()
        if base.get("photo_unmatched"):
            msg = ("That photo doesn't look like glasses we can match, so I ignored it. " + (msg or "")).strip()
        if base.get("unavailable") and not msg:
            msg = (f"Can't check {', '.join(base['unavailable'])} yet (no photo tags), so it only nudges the "
                   f"order. Everything else is a hard match.")
        return {**base, "results": cards, "no_match": bool(no_match), "relaxed": relaxed, "clarify": clarify,
                "message": msg, "verify_dropped": [list(d) for d in dropped], "vision": vision,
                "timing_ms": round(ms, 1), "steps": steps}


def build_graph(con):
    """Frame, size and shopper edges from the catalogue, tags and customers. Runs once per database."""
    graph.init(con)
    if con.execute("SELECT 1 FROM edges WHERE source='build' LIMIT 1").fetchone():
        return
    now = time.time()
    rows = []
    for pid, traits in graph.all_effective_traits(con).items():
        for name, t in traits.items():
            for v in (str(t["value"]).split(",") if name in ("style", "occasion") else [t["value"]]):
                if v:
                    rows.append((f"frame:{pid}", "has_trait", graph.trait_node(name, v), t["confidence"],
                                 "build", 1, now))
        if "size" in traits:
            rows.append((f"frame:{pid}", "fits_size", f"size:{traits['size']['value']}", 1.0, "build", 1, now))
    for cid, face in con.execute("SELECT customer_id,face_shape FROM customers"):
        if face:
            rows.append((f"shopper:{cid}", "has_face", f"face:{face.lower()}", 1.0, "build", 1, now))
    for cid, pid in con.execute("SELECT customer_id,product_id FROM purchases"):
        rows.append((f"shopper:{cid}", "bought", f"frame:{pid}", 1.0, "build", 1, now))
    con.executemany("INSERT INTO edges (src,rel,dst,weight,source,active,ts) VALUES (?,?,?,?,?,?,?)", rows)
    con.commit()
