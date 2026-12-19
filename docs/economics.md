# Latency, unit economics and impact

Measured numbers come from `uv run python -m eval.benchmark --db data/app_tagged.db` (run 2026-12-19, 755 tagged frames, one Mac, CPU only, JSON in `data/runs/benchmark-20261219-130604.json`). Anything marked assumption is not measured.

## Latency (measured)

| measure | n | failures | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|
| cold start (Engine build + first search) | 5 | 0 | 29.2 | 32.8 | 32.8 |
| warm text search, tracing on | 145 | 0 | 2.55 | 3.25 | 3.70 |
| warm text search, tracing off | 145 | 0 | 1.63 | 1.82 | 2.02 |
| photo search, cached frame embeddings | 20 | 0 | 21.4 | 24.6 | 28.0 |
| HTTP round trip, TestClient POST /api/search | 145 | 0 | 4.02 | 5.50 | 6.59 |
| SYNTHETIC 10,000 frames, tracing off | 200 | 0 | 11.98 | 14.28 | 18.34 |

Notes on what these do and don't show:

- Text searches are the 29 queries in `eval/queries.jsonl`, 5 rounds each. Photo searches use 20 catalogue side photos; the p50 includes embedding the photo with the local CLIP model.
- The 10,000-frame run is synthetic. It copies the 755 real frames under new ids, changes about a third of each copy's tags to another value seen for that trait and jitters the price, so it tests scale and not search quality. The index build for it took 0.4 s.
- Tracing costs about 0.9 ms per search (2.55 - 1.63 at p50).
- TestClient runs in process, so the HTTP figure has no network. The cold start is an in-process rebuild, not a fresh interpreter.
- Search is O(frames): 755 frames is 1.63 ms and 10,000 is 11.98 ms (tracing off), about 7x for 13x the frames.

## Indexing (one-off per new frame)

Measured: 1,464 model calls cost $1.042 for 755 frames.

    per frame = 1.042 / 755 = $0.00138
    10,000 frames = 10,000 x 0.00138 = $13.80
    100,000 frames = 100,000 x 0.00138 = $138

Existing frames are not paid for again. The cost is per new frame.

## Per search

- Model cost: $0. The deterministic parser handles the query, and the vision check is off by default.
- CPU time: 1.6 to 2.6 ms at p50 on 755 frames, 12 ms at p50 on 10,000 synthetic frames (table above).

## Per repaired dead end

About $0.011 measured: 6 frames tagged plus 4 guard calls.

    6 x 0.00138 = $0.0083 tagging, so the 4 guard calls are about 0.011 - 0.0083 = $0.0027, or $0.0007 each

The guard split is derived from the two measured totals and is not itself a separate measurement.

## Lenskart impact (arithmetic on assumptions, not a measurement)

We did not measure conversion. We have no purchase data tied to searches. The only measured inputs are the dead-end rate in blind judging, 3 of 13 queries (23%, and n=13 is tiny, so treat it as roughly 10% to 45%), and the costs above. Everything else is an assumption.

    D = S x d        searches per day that dead-end
    value per day = D x r x c x AOV

- S: searches per day (assumption)
- d: dead-end share = 3/13 = 0.23 (measured, n=13)
- r: share of dead ends that repair actually fixes (assumption)
- c: conversion lift on a repaired search, absolute (assumption)
- AOV: average order value, assumed Rs 1,500 (the catalogue's mean frame price is Rs 1,631 and the median Rs 800, both measured, but order value is not)

Value per day in Rs, with S = 10,000, so D = 2,308:

| r \ c | 0.5% | 1% | 2% |
|---|---|---|---|
| 25% | 4,327 | 8,654 | 17,308 |
| 50% | 8,654 | 17,308 | 34,615 |
| 75% | 12,981 | 25,962 | 51,923 |

Example: 2,308 x 0.5 x 0.01 x 1,500 = Rs 17,308 a day. The value scales linearly with S: 1,000 searches a day gives a tenth of each cell, 100,000 gives ten times.

Cost side, worst case: if every dead-end search needed its own repair, 2,308 x $0.011 = $25.4 a day. Repairs are per distinct cause, not per search, so the real cost is lower, and the index cost is one-off. At an assumed Rs 85 per dollar, $25.4 is about Rs 2,150, below every cell in the table. This is an argument about order of magnitude, not a forecast.

## Model routing actually done

- Tagging: Haiku 5.5 chosen over Nova Lite after comparing both on 20 frames for accuracy.
- Guard: Nova Pro, a different provider's model from the tagger, so the checker does not share the tagger's blind spots.
- Query parsing: the deterministic parser stays, and no model is called. It scored 28/28 on the parser check against 20/28 for Nova Lite, and it costs $0 and runs inside the 1.6 ms search.
