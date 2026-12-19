# Latency, unit economics and impact

Measured numbers come from `uv run python -m eval.benchmark --db data/app_tagged.db` (run 2026-12-19, 755 tagged frames, one Mac, CPU only, JSON in `data/runs/benchmark-20261219-131858.json`). Anything marked assumption is not measured. The calculator at `/economics` (`app/static/economics.html`) uses these numbers; its other inputs are labelled assumptions and are editable.

## Latency (measured)

| measure | n | failures | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|
| cold start (Engine build + first search) | 5 | 0 | 44.7 | 55.0 | 56.3 |
| warm text search, tracing on | 145 | 0 | 4.46 | 8.35 | 20.1 |
| warm text search, tracing off | 145 | 0 | 2.00 | 2.73 | 4.73 |
| photo search, cached frame embeddings | 20 | 0 | 22.8 | 34.6 | 44.3 |
| HTTP round trip, TestClient POST /api/search | 145 | 0 | 6.19 | 11.9 | 17.7 |
| SYNTHETIC 10,000 frames, tracing off | 200 | 0 | 15.1 | 21.8 | 29.5 |
| SYNTHETIC 10,000 frames, tracing on | 200 | 0 | 16.9 | 30.7 | 34.4 |

The machine was busier on this run than on the earlier one (which showed 1.63 ms warm and 11.98 ms at 10,000 frames, tracing off), so absolute numbers moved by about 20% to 70%. Read the table as an order of magnitude.

## Concurrency (measured)

POST /api/search through the in-process ASGI app on the 10,000-frame synthetic catalogue, tracing on, 400 requests per level, N clients each sending the next request as soon as the last returns. No network, one Python process.

| clients | requests/s | p50 ms | p95 ms | p99 ms | errors |
|---|---|---|---|---|---|
| 1 | 52.6 | 17.2 | 30.1 | 33.7 | 0 |
| 4 | 38.1 | 66.3 | 315 | 639 | 0 |
| 16 | 35.1 | 206 | 1,677 | 2,939 | 0 |
| 32 | 31.9 | 508 | 3,195 | 4,595 | 0 |

Throughput does not rise with clients, it falls, and tail latency grows with the queue. One process does about 30 to 50 searches a second here, and the extra clients only wait. This is a single-process, GIL-bound measurement, so scaling out means more processes. That is measured below.

## Scaling out (measured)

`eval/scale_bench.py` starts separate uvicorn processes (not `--workers`) on ports 8041 to 8044, with the 10,000-frame synthetic catalogue, tracing on. 32 concurrent httpx clients run for 20 s, spread round-robin across the ports, same text queries as above. One Mac with 10 cores, other jobs running, so read it as a ratio and not a capacity figure.

| setup | requests/s | p50 ms | p95 ms | p99 ms | errors |
|---|---|---|---|---|---|
| 1 process | 35.4 | 558 | 2,865 | 4,765 | 0 |
| 4 processes, one shared SQLite file | 37.7 | 333 | 3,185 | 5,205 | 0 |
| 1 process (second run) | 33.8 | 535 | 2,972 | 4,671 | 0 |
| 4 processes, a database copy each | 88.2 | 192 | 1,247 | 2,035 | 0 |

Four processes on the same database file gave 1.06x the throughput (1.13x in a repeat run). Four processes with a copy of the file each gave 2.6x. So throughput scales with processes, but not to 4x on this machine, and not at all while they share one SQLite file. The shared file is the limit, most likely write locking from the per-search trace rows, though I did not confirm which write it is. A multi-process deployment needs a database that takes concurrent writers, or traces kept out of the hot path. The 2.6x also includes a busy machine; I did not test whether 4 is the right count. Raw runs are in `data/runs/scale-20261219-*.json` (the file is not tracked).

Notes on what these do and don't show:

- Text searches are the 29 queries in `eval/queries.jsonl`, 5 rounds each. Photo searches use 20 catalogue side photos; the p50 includes embedding the photo with the local CLIP model.
- The 10,000-frame run is synthetic. It copies the 755 real frames under new ids, changes about a third of each copy's tags to another value seen for that trait and jitters the price, so it tests scale and not search quality. The index build for it took 0.4 s.
- Tracing costs about 2.5 ms per search at p50 on 755 frames (4.46 - 2.00) and about 1.8 ms at 10,000 (16.9 - 15.1).
- TestClient runs in process, so the HTTP figure has no network. The cold start is an in-process rebuild, not a fresh interpreter.
- Search is O(frames): 755 frames is 2.00 ms and 10,000 is 15.1 ms (tracing off), about 7.5x for 13x the frames.

## Indexing (one-off per new frame)

Measured: 1,464 model calls cost $1.042 for 755 frames.

    per frame = 1.042 / 755 = $0.00138
    10,000 frames = 10,000 x 0.00138 = $13.80
    100,000 frames = 100,000 x 0.00138 = $138

Existing frames are not paid for again. The cost is per new frame.

## Per search

- Model calls: none per text search. The deterministic parser handles the query, and the vision check is off by default.
- CPU time: 2.0 to 4.5 ms at p50 on 755 frames, 15 to 17 ms at p50 on 10,000 synthetic frames (table above).

## Per repaired dead end

About $0.011 measured: 6 frames tagged plus 4 guard calls.

    6 x 0.00138 = $0.0083 tagging, so the 4 guard calls are about 0.011 - 0.0083 = $0.0027, or $0.0007 each

The guard split is derived from the two measured totals and is not itself a separate measurement.

## Lenskart impact (calculator, not a measurement)

We did not measure conversion. We have no purchase data tied to searches. The only measured inputs are the dead-end rate in blind judging, 3 of 13 queries (23%, and n=13 is tiny, so treat it as roughly 10% to 45%), and the costs and latency above. Everything else is an assumption.

The calculator at `/economics` turns them into monthly model spend, compute hours, reviewer cost and the incremental orders needed to break even. Searches a month, peak factor, repair incidence, dedup rate, margin per order, infra cost and reviewer time are all editable. I am not quoting a rupee-a-day value here, because it would only repeat whatever assumptions were typed in.

### Illustrative 100M searches per month

This is an explicit scenario, not a forecast or capacity claim. It uses the observed 3/13 dead-end share as a rough input, and assumes 100M monthly searches, 2% start a repair, 90% deduplicate, 50% of dead ends are resolved, 1% incremental conversion on resolved dead ends, 1,000 new frames tagged, 5 minutes of review for 43% of new repairs, INR 300 contribution margin per order, INR 85/USD and $200 monthly infrastructure. These assumptions produce 200,000 new repairs, about 11.5M resolved dead ends, and 115,000 incremental orders. Estimated monthly model, review and infrastructure cost is about $27.7k (roughly INR 2.35M), requiring about 7,850 incremental orders to break even. The arithmetic leaves roughly INR 32.1M after those costs under the assumed conversion lift. None of search volume, repair yield, conversion lift, infrastructure cost or the resulting P&L impact is measured. The benchmark covers a synthetic 10,000-frame catalogue on up to four processes on one Mac; the 100M scenario does not show that this service can handle the traffic.

Repairs are per distinct cause, not per search, which is why the dedup rate is an input. The index cost is one-off per new frame.

## Model routing actually done

- Tagging: Haiku 5.5 chosen over Nova Lite after comparing both on 20 frames for accuracy.
- Guard: Nova Pro, a different provider's model from the tagger, so the checker does not share the tagger's blind spots.
- Query parsing: the deterministic parser stays, and no model is called. It scored 28/28 on the parser check against 20/28 for Nova Lite, and it makes no model call and runs inside the 2 ms search.
