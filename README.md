# Lenskart eyewear search by look

Shoppers don't search for "acetate, full rim, SKU 4471". They search for "clear frames", "soft pastel pink", "something between round and square", "a frame for a party". A catalogue has colour and shape fields, but nothing about transparency, pastel, shape blends or style. This project reads the product photos, writes those missing fields down with a confidence, and uses them in search. When a search finds nothing, it records the failed search, looks at the frames that might have been the answer, and fixes the labels itself if the evidence is strong enough. Anything weaker goes to a person.

It's built for two people: a shopper who describes frames in their own words (English, Hinglish, typos), and a catalogue reviewer who needs to trust what the system changed.

## Run it

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and `curl`. The Lenskart CDN refuses Python HTTP clients, so photos are fetched with curl.

```
uv run python -m app.ingest your_catalogue.csv --db data/app.db
APP_DB=data/app.db uv run uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000. The ingest command fetches photos, loads and cleans the catalogue, tags every frame from its photos, and builds the index. It is resumable: run it again after a failure and finished frames are skipped. Add `--no-tag` to load the catalogue without any model calls. Tagging uses Amazon Bedrock through an AWS profile named by `AWS_PROFILE_NAME` (see `.env.example`) and stops at a spend cap (`--cap`, default $2). The cap is checked against logged spend before each call, so parallel workers can overshoot it slightly.

Other pages: `/economics` for the cost calculator, `/ops` for the reviewer queue (set `REVIEWER_PIN` to sign in), `/label` for hand labelling, `/judge` for blind judging of search results. Tests: `uv run pytest -q`.

## How it works

Tagging. Each frame gets two blind model calls, one per photo, with a strict JSON schema. The model never sees the name, colour or any catalogue field, and text inside a photo is treated as data. The answers are merged with pixel measurements: colour family and pastel level are checked against the pixels, and two photos that disagree lower the confidence instead of picking a winner. A side photo that shows a person, a case, or an exact profile can't show shape or transparency, so those traits come from the front photo with reduced confidence. The same call also returns style and occasion words, a decoration type, and what kind of item the photo shows.

Search. If the typed text and the form give different prescription values, it asks which to use instead of picking one. The query is parsed by a deterministic lexicon parser (English, Hinglish, typos, negation, "between round and square", prices, prescriptions). Words like "party", "office", "shaadi" or "funky" become preferences, never hard filters. Hard conditions filter first, then a weighted score ranks what's left. A photo tag replaces the catalogue value only when its confidence is at least 0.8 and it isn't flagged for review; each card says which source it used. Every result is checked again by separate code that re-tests each condition. For the top 3 frames, a second check re-reads the raw answers behind each look condition (both photo views and the pixel measurements, not the merged tag) and removes a frame the raw evidence contradicts. Each check is a `verify_evidence` step in the trace. Style cards say why, for example "Suggestion, party: glossy red, bold cat eye. A model's opinion from the photo, confidence 0.8". Photos in a search are matched with CLIP embeddings, and a photo that doesn't resemble any frame fitting your words is ignored and the page says so.

Dead-end loop. A search that returns nothing, or only after dropping a condition, is saved with the full request (words, size, face shape, prescription). A repair pass tags up to 20 candidate frames, proposes label fixes, asks a second model from a different provider whether the evidence supports each one, and replays the original request. It's marked fixed only if the replay returns frames that meet every condition. If no frame could be tagged, it stays open to retry instead of claiming the shop doesn't stock it.

Guard and policy. Every proposed fix goes through a written policy. Tier 1 (auto-publish) needs two distinct photo signals that agree, nothing against it, confidence at least 0.8, a passing regression check on a staging copy, and a yes from the guard model. The guard sees the product name and notes as quoted data and refuses embedded instructions. Everything else is queued for a reviewer. Two views only count as two when both photos are hashed and different. Frames tagged before that evidence existed were backfilled from the local photo files (`scripts/backfill_image_hashes.py`), and a proposal without distinct hashes goes to the queue. A staging check that crashes blocks the publish. Catalogue rows are never edited: a fix is a graph edge that can be rolled back, and the edges, the fix status and its regression case are written in one transaction. Signed out, `/ops` shows counts, plus the text of failed searches without notes. The customer lookup, a search by shopper id and the trace endpoint don't return stored prescriptions or notes unless a reviewer is signed in. That's the paths I know of, not a proof that nothing else leaks.

Traces and budgets. Every model call writes a row (model, tokens, cost, latency, attempts) and every search stores its steps at `/api/trace/<run_id>`, with one `request_total` step covering the whole request. Bulk tagging and runtime calls (guard, repair, parser) are counted against separate budgets so one can't starve the other. These are checks against logged spend, not hard financial limits. The remaining runtime budget is printed at startup and shown on `/ops`.

Evals. `eval/queries.jsonl` has 29 queries. 16 can be scored against catalogue fields, and `uv run python -m eval.run --system ours|keyword|filter` scores them. Photo-only queries are scored against hand labels where a returned frame has one, and the rest are marked unjudged with a count. `uv run python -m eval.tag_accuracy` scores tags against labels, dev and test apart, with Wilson intervals. `/judge` and `uv run python -m eval.judged` score keyword, filter and our system blind, from a pooled list where the judge can't see which system returned a frame.

## Numbers

All from 755 frames with a front photo, tagged by Claude Haiku 5.5 on Bedrock.

- Cost and speed: $1.04 for the whole catalogue (1,464 calls, about $0.0014 a frame). Per call, median 3.8 s and 95th percentile 4.6 s. 755 frames took 12 minutes with 8 workers and no throttling.
- Tags against 60 hand labels (20 dev, 40 test, one test item excluded as a lens case). Test results, right out of total:

  | trait | test |
  |---|---|
  | pastel | 34/39 |
  | shape (either labelled shape) | 31/37 |
  | colour, "multi" counts a second colour | 23/39 |
  | colour, strict | 15/39 |
  | transparency | 21/39 |
  | shape blend | 7/37 |

- Catalogue colour against the same labels is worse than the photo: 10/40 on test, against 23/39 for the photo tags.
- One real repair on a copy of the database, real tagger and guard: "translucent red cat eye frames" went from 0 matching frames to 2. 4 fixes published, 3 queued, $0.011, 22 seconds. This is a fault-injection test, not a dead end the shop hit by itself: the demo reset deletes the photo tags of the frames that match, so it shows recovering from lost metadata. The untouched tagged database already returns 5 exact results for that query.
- Later repair checks are separate from that earlier $0.011 run. A natural q12 miss used six tag calls ($0.00428); all proposals stayed queued at tier 2 and the search did not recover. A separate two-pass lost-tags drill removed 137 photo-tag rows, used 11 Haiku tag calls and 6 Nova Pro guard calls, published 6 fixes after staging, queued 4 for review and stored 6 regression rows. The drill cost $0.0124156. Its retry ended `fixed`; rerunning the request on that copy returned 5 cards, with `exact_count=1` and 4 labelled close matches. The q12 check plus the two-pass drill cost $0.0166956 combined. Only the lost-tags drill is fault injection; both experiments used disposable copies.
- Alternative tradeoffs were stress-tested across the full photo-backed catalogue on a disposable copy: `cp data/app_tagged.db /tmp/lenskart-alternatives-stress-final.db && nice uv run python -m eval.alternatives --db /tmp/lenskart-alternatives-stress-final.db`. The evaluator simulates “cheaper” with a target 20% below the current listed price and locks each known, non-disputed effective colour, material and rim; it calls the same preloaded selection function as the API and independently checks every emitted card. Of 739 eligible anchor frames, 239 had an exact option under the goal (all strictly cheaper). Among the remaining anchors, 291 had at least one explicitly labeled single concession: 287 had an attribute-lock tradeoff and 9 had a target-price increase (these groups overlap); 209 had no cheaper exact or single-concession option. The median saving was ₹799 for the best exact card per qualifying anchor and ₹300 across 384 emitted lock/target tradeoff cards. All 444 exact cards and 884 tradeoff cards passed the independent constraint check with zero silent violations. These are catalogue entries with a local front photo and price, not a claim about live stock. The current frame can appear only in its own labeled “keep this frame” fallback, never as a cheaper result.
- Shopper memory was checked on a disposable database copy: after shopper A rejected a shown frame, reopening the search engine with A's same id kept it out of A's results; shopper B's results and score stayed the same. Disabling two shared correction edges in a temporary ablation removed that frame for B too. The correction is shared catalogue state; rejection memory remains shopper-specific.
- Blind judging of search results, 13 look and style queries, top 5 per system. The second round added 12 new query-frame pairs; all 12 were judged. Across both rounds, `eval.judged` scores the merged key and newest answer per query-frame pair. One judge (the builder) judged from photos without seeing which system returned a frame. Precision is shown over each system's returned frames and over all 65 possible slots (13 queries x 5), so returning fewer frames does not improve the all-slots score.

  | system | success (4+ of top 5 judged yes) | yes / returned frames | yes / all 65 slots | returned nothing |
  |---|---|---|---|---|
  | ours | 11/13 | 53/55 | 53/65 | 2/13 |
  | filter | 4/13 | 29/45 | 29/65 | 4/13 |
  | keyword | 5/13 | 35/54 | 35/65 | 2/13 |

The sample is small, and query-frame pairs overlap, so these scores are descriptive rather than a significance test. There were no "unsure" answers. One filter frame and two keyword frames were unjudged because the catalogue has no photos for them. The 12 new pairs had no missing judgments.

By query type, style queries (4) scored ours 4/4, keyword 0/4, and filter 0/4. Visual-metadata queries (9: transparency, pastel, hybrid shapes) scored ours 7/9, keyword 5/9, and filter 4/9. Ours had 35/35 judged yes frames on these visual queries; keyword and filter each had 29/45. Ours missed the four-yes success threshold on two visual queries. The overall success difference is based on 13 queries and one judge.
- Parser: the deterministic parser got 28/28 expected conditions on 10 messy requests. Nova Lite got 20/28, taking about 1 second and $0.00007 a query. The deterministic parser stays the default.
- Catalogue-scored eval on the tagged database: 13 of 16, precision@5 0.91. The three misses are q01 ("red cat eye frames": we won't call pink-named frames red, but the eval's gold set trusts the catalogue colour), q22 (a Hinglish query) and q24 (the "gunmetall" typo, where the tags disagree).

## Unit economics

Tagging costs $0.00138 a frame (measured: $1.04 over 755 frames), so about $14 for 10,000 frames. There are no model calls per text search with the deterministic parser. A dead-end repair cost about $0.011 for 6 candidate frames.

Speed, on one Mac with a synthetic 10,000-frame catalogue (copies of the 755 real frames with perturbed tags), tracing on: p50 16.9 ms and p95 30.7 ms for one client. Through the in-process HTTP app, throughput was 52.6 requests/s with 1 client and 31.9 with 32, with p99 of 4.6 s at 32 concurrent clients on one process, and no errors. Across real uvicorn processes (`eval/scale_bench.py`, 32 clients, 20 s): 1 process did 35.4 requests/s (p99 4.8 s), 4 processes sharing one SQLite file did 37.7 (1.06x), and 4 processes with a database copy each did 88.2 (2.6x, p99 2.0 s). So throughput scales with processes, but only about 2.6x for 4 here, and not while they share one database file. `uv run python -m eval.benchmark` and `uv run python -m eval.scale_bench` reproduce it (add `--own-db` for the last row).

What it would cost per month depends on assumptions I can't measure (search volume, repair rate, order margin). `/economics` is a calculator with the measured numbers filled in and the rest editable; see `docs/economics.md`.

## Limits

- Ours loses to keyword on visual-metadata queries (4/9 against 5/9) because it returns too few results. Rounded-rectangle and cat-eye-aviator blends have no stored shape evidence at all.

- Transparency is weak on the held-out labels (21/39) even though it was 18/20 on dev. I haven't found why.
- Shape blend is 7/37. People label a second shape ("round plus oval") much more often than the model offers one, and no threshold fixed it. Treat blend results as rough.
- Style and occasion are the model's opinion from a photo. Cards call them suggestions, and they only ever nudge ranking. They have no ground truth.
- Face-shape advice follows common eyewear guidance. It isn't learned: the purchase data has no face signal.
- The tagger marks the case and cloth photos in this catalogue as non-frames with high confidence, and hides them from shoppers. A reviewer can show any of them again on `/ops`.
- Colour is hard where a frame has two colours. The tag keeps a main and a secondary colour, and hand labels use "multi".
- Models and prices: Haiku 5.5 tags, Nova Pro guards, from the Bedrock price list on the day it was measured. Prices change.

## Data

The Lenskart catalogue, photos, customers and labels are not in this repository. Bring your own CSV with the same columns (`product_id`, `product_name`, `frame_shape`, `frame_color`, `image_url`, `side_image_url`, and so on, see `app/catalog.py`). Keys and AWS credentials are never stored here.
