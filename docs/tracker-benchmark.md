# Tracker benchmark

This is the lab report behind the agent's [tracker](agent/tracking.md). It asks whether screentrack, the Rust tracker, makes the same decisions as the Python reference and runs faster, and whether the IDs are good enough to click on.

## Result

**Faster: yes. Better than simple overlap matching: yes, but narrowly on generated scenes.** The tracking rules passed on a recorded match they had never seen, after failing on the three held-out matches before it. screentrack then reproduced those decisions exactly.

| Question | Answer | Evidence |
|---|---|---|
| Same decisions as Python? | Yes | 0 differing frames on 12 generated scenes and on ten recorded clips (2,987 frames, 96,810 tracked objects) |
| Faster? | Yes, 38 to 59 times | 1.99 ms against 101.54 ms per frame (p95, typical scene) |
| Inside the 20 ms budget? | Yes, narrowly | 17.0 ms: camera analysis 14.7 ms, tracker 2.37 ms |
| Do IDs last longer than with overlap matching (IoU)? | Yes | Same object after 2 s: 95.8% against 93.0% on held-out match 5; 89.0% against 88.8% on generated scenes |
| Do IDs jump to a wrong object? | Rarely | One swap in two minutes of match 5, the same as IoU |

Three limits to keep in mind:

- **The speed-up is against the original Python code.** Most of Python's time goes into NumPy appearance signatures. The live `python` backend now computes them with OpenCV, which was not timed here. The matching step alone is 4 to 8 times faster in Rust.
- **The recorded evidence is small.** Five recorded matches, replayed at 5 frames per second; only match 5 is a passed held-out test.
- **Generated scenes are not real play.** Units move as pasted sprites, and their detections come from the older `aoe2_yolo_v9` weights.

## How the rules got here

A held-out match is judged once. A failed match is then used for tuning, and the next test needs a new recording.

| Match | Role | Same object after 2 s, Python / IoU | Verdict | What it led to |
|---|---|---|---|---|
| 1 | Tuning | 94.5% / 93.9% with the later rules | None | Overlap in the cost, a label penalty, memory that stretches with slow frames |
| 2 and 3 | Held out | 93.7% / 94.4% | Fail on all three checks | Overlap limits for buildings, a 5 s memory for them |
| 4 | Held out | 99.6% / 98.7% | Fail on wrong objects and labels, each from one event | No second choice for a refused ID; two checks restated |
| 5 | Held out | 95.8% / 93.0% | Pass | The rules moved to screentrack `v0.1.0` |

## Generated scenes

Run on arm64 at agent commit `57c4f51` with screentrack `6bbd2c5` (the `v0.1.0` commit), over 12 scenes built from real annotated frames. The JSON of this run is not committed. The two arm64 files in `docs/tracker-benchmark-results/` are earlier runs with older rules, which failed the `target_survival` gate at 18.8% and 86.9%.

### Gates

The limits are in `scripts/tracker_benchmark/gates.toml`.

| Result | Gate | Question | Evidence |
|---|---|---|---|
| pass | parity | Same decisions as Python? | 0 differing frames |
| pass | overhead | Inside the perception budget? | 17.0 ms; Python 116.2 ms; limit 20 ms |
| pass | speed | Faster on real frames? | low 59x (at least 55x); typical 51x (48x); high 48x (46x); peak 38x (37x) |
| pass | spec_target | Meets the original goal? | 1.42 ms in the high band; limit 2 ms |
| pass | target_survival | Do IDs shown to the LLM still work later? | 89.0% against 88.8% for IoU |
| pass | wrong_target | Could an ID point at the wrong object? | 0.00% against 0.00% for IoU |
| pass | recovery | Does one bad frame heal? | Recovers in 0.2 s |
| pass | labels | Does smoothing help? | Accuracy 93.46% against 93.45% raw; flips 3.9 against 4.2 per 1,000 |
| pass | economy_view | Is the agent's picture steadier? | No change: job count error 2.94 against 2.94 |
| pass | event_loop | Does the agent stay responsive? | p99 lag 1.00 ms against 0.96 ms for an idle loop; Python 0.67 ms |
| pass | stability | Does it hold up over a game? | p95 drift -42.4% (frames got faster); memory growth 0.0 MB |

### Identity quality

`raw` has no tracking, `oracle` is perfect tracking, and `iou` matches boxes by overlap alone. Survival is the share of IDs still on the same object after that time. IDF1 scores how consistently each object keeps one ID.

| Contender | Survival 1 s | 2 s | 5 s | IDF1 | IDF1 units | IDF1 static | Switches per 1,000 |
|---|---|---|---|---|---|---|---|
| raw | 0.0% | 0.0% | 0.0% | 3.3% | 4.1% | 2.9% | 1000 |
| oracle | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0 |
| iou | 94.5% | 88.8% | 73.1% | 79.9% | 64.8% | 86.7% | 82 |
| python, screentrack | 94.8% | 89.0% | 72.8% | 83.1% | 76.1% | 86.2% | 25 |

After 5 s IoU is slightly ahead; the trackers' advantage is on units and in far fewer ID switches. The wrong-target rate after 2 s rounds to 0.00% for every contender. Label scores are in the gates table; with perfect tracking the job count error is still 2.86.

### Milliseconds per frame

p95 at steady state, by how crowded the scene is. *Prepare* computes appearance signatures and *match* links boxes to tracks.

| Band | Python prepare | Python match | Python total | screentrack prepare | screentrack match | screentrack total |
|---|---|---|---|---|---|---|
| low | 63.45 | 0.35 | 63.68 | 1.01 | 0.09 | 1.09 |
| typical | 100.50 | 1.07 | 101.54 | 1.84 | 0.17 | 1.99 |
| high | 67.54 | 1.89 | 68.64 | 1.24 | 0.23 | 1.42 |
| peak | 89.05 | 2.33 | 91.11 | 2.03 | 0.34 | 2.37 |

### Checks on the benchmark itself

All four passed, so the gates above can be trusted:

| Control | Evidence |
|---|---|
| The oracle is perfect | IDF1 1.000, survival 1.000 |
| `raw` scores lowest | Survival 0.000 |
| Python against itself shows no speed-up | 0.89x, 1.06x, 1.00x, 0.98x |
| An injected slowdown is caught | 37.4 ms against the 20 ms limit |

## How recorded matches are judged

### The truth

- **Every recorded frame is used to build the truth,** while the tracker sees only five frames a second. Units barely move between recorded frames, so linking is easier.
- **Static objects link automatically,** and looked right throughout the audit.
- **Moving units count only if a person approved the track.** In match 1, 15 of 48 random tracks failed review by eye. The review strips show no tracker output, so they cannot favour one. Approved tracks are in `docs/tracker-benchmark-results/verified/`.
- **Linking stops rather than guesses.** A broken track only skips an object when scoring, while a wrong join would blame a tracker for being right.

### The rules

The latest rules, fixed on 2026-11-09 before match 5 was recorded, are in the `[recorded]` table of `gates.toml`. All clips of a match are pooled.

| Check | Passes when |
|---|---|
| Survival after 2 s | At least IoU's |
| Wrong objects | No more swaps than IoU plus one per clip |
| Labels | Accuracy at most 0.05 points below raw detections, and no more flips |

- **A swap** is one ID pointing at one other object, however long it lasts.
- **A second label on the same spot** counts as not surviving, although a click would land in the same place. It is not counted as a wrong object, and `verdict` prints its share separately.
- **Setup:** detector `aoe2_yolo_v12_nms736`, the Mac game, and a zoom at which a Town Center is 0.9 to 1.15 times its width on the VM. `recorded.py prepare` refuses to detect a new clip with another model.
- **Clips:** two of 60 s, the stillest and the most moving. `recorded.py pick` chooses them from pixel change alone, before any detector or tracker runs.
- **Order:** the tracker file is frozen, the reviewed truth is committed, and only then does `verdict` run, once.

## What each match showed

### Match 1: why IDs broke

Tuning only. One match on the Mac's recording of the VM at 15 fps, two 60 s clips, about 45 detections per frame. Before any fix, 0.0% and 1.5% of IDs survived 2 s.

Almost every break was an ambiguity rejection, and in about 85% of those the rival sat on the same spot under another label. The detector labels one spot twice on nearly every frame, for example `farm` and `mill` on 300 of 300 frames, and the two tracks looked identical to the matcher.

| Contender | Still, 2 s | Moving, 2 s | Moving clip, units only, 2 s | Still / moving, 5 s |
|---|---|---|---|---|
| After the first fix | 80.5% | 65.4% | 53.7% | 78.8% / 53.2% |
| With the rules below | 94.2% | 94.0% | 97.0% | 93.7% / 86.6% |
| `iou` | 94.7% | 92.5% | 88.1% | 92.3% / 81.4% |

- **Overlap in the cost:** `1 - IoU` replaced `distance / allowed`, because a tracked object barely moves between frames.
- **Label penalty:** a label change costs 1.0, so two labels on one spot no longer tie, and a flickering label can still continue its track.
- **Same-label pruning only:** a second label that skips a frame gets its ID back.
- **Adaptive memory:** tracks live for `max(1 s, 3 x frame gap)`. On the still clip 92.8% survive 10 s gaps, where the older rule scored 0%.

Velocity prediction, a ratio test and voted labels did not help and were dropped. Scores before and after the first fix are in `2026-11-01-recorded-match-01.json` and `2026-11-01-recorded-match-01-fixed.json`.

### Matches 2 and 3: failed

Python tracker at `b8752f3`, four clips, 7,947 targets. The last two columns show the same clips after the fixes, which is tuning evidence and not a retest.

| Check | IoU | Python, judged | With overlap limits | And 5 s memory |
|---|---|---|---|---|
| Same object after 2 s | 94.4% | 93.7% (fail) | 94.7% | 96.5% |
| Wrong object | 0.05% (4) | 0.34% (27, fail) | 0.11% (9) | 0.06% (5) |
| Label accuracy | 86.88% | 86.84% (fail) | 86.89% | 86.89% |
| Label flips per 1,000 | 17.1 | 16.9 | 16.6 | 16.6 |

Reviewed units survived better than with IoU on three clips (100% against 95.2%, 97.0% and 73.3%) and tied on the fourth (94.1%), but those are only 20 units. Static objects did slightly worse on match 2 (97.0% against 98.6%, and 94.3% against 96.3%), for two reasons:

- **A missed box gave its ID away.** When a farm's box was missed for a frame, its ID went to a villager standing in it, who walked off with it. Two farms caused 36 of 50 losses on one clip. Now a label change needs 50% overlap, and a pair with a static label needs 10%. A limit of 30% broke matches that should survive a camera pan.
- **A forgotten neighbour looked new.** The tracker forgot a building after a second, so when it came back into view another building's track took it. Static tracks now live for 5 s. Memories of 3 s and 10 s scored within 0.1 points of that.

With both fixes, Python against IoU:

| Match | Same object after 2 s | Wrong objects |
|---|---|---|
| 1 | 94.5% / 93.9% | 5 / 8 |
| 2, static objects | 98.5% / 97.8% | 1 / 4 |
| 3 | 93.8% / 90.1% | 4 / 0 |

A stricter overlap for static objects while the camera is still cut wrong objects to 3, but dropped match 1's survival to 92.9%, so it was left out.

Match 3 is weak evidence. It is the Mac game at about 9.5 fps, the detector found only 14 to 19 objects per frame, and 6 of 11 reviewable unit tracks passed. Full figures are in `2026-11-01-recorded-heldout.json`.

### Match 4: failed on two single events

Judged once on 2026-11-09, with the tracker file at git blob `0f29ad1c`, under stricter rules: no more wrong-object samples than IoU, and labels at least as good as raw.

| Check | Python | IoU or raw | Result |
|---|---|---|---|
| Same object after 2 s | 99.6% | 98.7% | Pass |
| Wrong object | 0.06% (6 of 5,143) | 0.00% | Fail |
| Label accuracy | 99.66% | 99.67% | Fail |
| Label flips per 1,000 | 0.7 | 0.7 | Pass |

Units did far better than with IoU: 100% against 41.7% on the still clip, and 97.1% against 73.3% on the moving one. IDF1 was 89.6 against 78.8, and 92.7 against 84.5.

- **Wrong object:** all six samples were one farm's ID. Its own box was refused as ambiguous, so it took its second choice, the next farm. An ID whose first choice is refused now sits out the frame. With that fix match 4 has no wrong objects, and of matches 1 to 3 only match 2 changed, by 0.1 points of survival.
- **Labels:** one object-frame in about 19,000. Smoothing held "goose" on a deer for one frame too long.

**Two checks changed before match 5,** because single events had decided both fails. Wrong objects now count swaps instead of samples, since samples measured how long a swap lasted. IoU almost never swaps, because it gives up on IDs instead, so "no more than IoU" had meant "none at all". Label accuracy got its 0.05-point tolerance.

### Match 5: passed

Judged once on 2026-11-09. The tracker file was git blob `c712bf45`, still the version in the agent. The clips are the first minute (still) and 80 to 140 s (moving) of a Dark Age start.

| Check | Python | IoU or raw | Result |
|---|---|---|---|
| Same object after 2 s | 95.8% | 93.0% | Pass |
| Wrong object | 1 swap | 1 swap; 3 allowed | Pass |
| Label accuracy | 99.61% | 99.61% | Pass |
| Label flips per 1,000 | 1.4 | 1.4 | Pass |

It passes match 4's stricter rules too, with 1 wrong-object sample in 8,035 for each tracker, so the pass does not rest on the changed checks.

| Clip | Units, Python / IoU | IDF1, Python / IoU | Unit tracks approved |
|---|---|---|---|
| Still | 95.4% / 68.1% | 94.3 / 88.2 | 12 of 24 |
| Moving | 99.1% / 97.4% | 53.8 / 48.4 | 9 of 24 |

The verdict ran on tree `db349ea`. `MOBILE_CLASSES` has since gained five animals (goat, cow, buffalo, horse, rhinoceros), which changes how the truth links tracks, so current code cannot be scored against this review.

## Known weak spots

- **Farms detected as villagers.** In match 1 the detector labelled whole farms `villager` at about 0.8 confidence. Boxes over 80 px made up about a third of `villager` detections. The truth treats them as `not_a_unit`, but they probably skew the agent's worker counts.
- **Match 3's last two swaps.** One comes from a label penalty that outweighs nearly any overlap; halving it fixed both swaps but cost match 1 0.3 points of survival. The other involves boxes about 1,000 px wide over a cluster of buildings, which should be filtered before tracking.
- **Colour in match 1.** The recording passes through a fitted colour table. It is no worse than harmless changes on five of six measures, and misses the sixth by one object.

## Run it again

### Generated scenes

```bash
just tracker-compare --quick       # fewer scenes, printed only
just tracker-compare --no-report   # full run, printed only
```

Set `AOE2_DATA` to the checkout that holds the frames and weights, and `SCREENTRACK` to the screentrack checkout under test. **A full run without `--no-report` replaces this whole file** with its generated tables and writes a JSON file to `docs/tracker-benchmark-results/`.

### Another recorded match

Record from Terminal.app, which needs Screen Recording permission. Ten minutes takes about 10 GB, so start with at least 30 GB free.

1. On the Mac, set Displays > Preset to Internet & Web (sRGB).
2. Record. Try it first with `-t 30` while the game is busy, and expect about 9.5 fps. The fragmented format keeps all but the last two seconds if the recording dies.

   ```bash
   ffmpeg -y -f avfoundation -capture_cursor 0 -framerate 15 -pixel_format nv12 -i "Capture screen 0:none" -t 600 -c:v prores_videotoolbox -profile:v standard -movflags +frag_keyframe+empty_moov -min_frag_duration 2000000 match.mov
   ```

3. Choose the clips with `recorded.py pick --video match.mov --top 66`.
4. Start the detection server, then cut and detect each clip with `recorded.py prepare --top 66`. Leave out `--colour`: no paired capture exists for the Mac game.
5. Draw review strips with `recorded.py strips`, and save the tracks that pass as `verified.json` beside the clip.
6. Run `recorded.py prepare` again to rebuild the truth, commit the review, then judge once with `recorded.py verdict <clips> --name python`.
