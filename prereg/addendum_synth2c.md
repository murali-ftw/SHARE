# Synth2c addendum: parameter-matched SHARE and RGAT on fresh T3 graphs (DRAFT)

Status: **DRAFT, not binding.** It becomes binding once the final text is committed as `prereg/addendum_synth2c.md` and its sha256 is written to `prereg/LOCK_synth2c` by the owner. Until then the test labels of generator seeds 10 to 19 of cell T3 stay closed in code (`synth2.required_lock`). The only open item is the code commit line in section 2, filled at the lock. Nothing may be changed after a test number exists.

Study scope: this tests the spatial (graph) encoder only. It is a capability and parameter-budget test on data built to contain the mechanism SHARE uses, not a superiority claim. Fixed wording for any win: "SHARE beat X in a regime built to contain the mechanism it uses. This shows capability, not general superiority." A win over the matched RGAT continues: "The matched RGAT has hidden size 54 against SHARE's 64, so this comparison changes capacity as well as the attention design."

## 1. Question

In synth2b, SHARE (94,369 parameters) and RGAT (124,833) were equivalent within delta on T3 (+0.0058, delta 0.0269), and RGAT has 32% more parameters, so that result could not separate the shared attention vector from the parameter count. This study asks the question the other way round: at an equal parameter budget, is SHARE's shared attention a better use of it than per-relation attention vectors? Fresh generator seeds are used, because the T3 test labels of seeds 0 to 9 are already opened.

## 2. Code state and start rule

Code commit X (the runner, analysis, the two-line change to `required_lock` in `src/spatial/synth2.py`, and the synth2b report files) is the commit named on the next line:

Code commit: f76e7956e34ecb1f0bb7dfbd19029e8c1f1c139e

The run starts only from a real clone with a clean tree, where X is an ancestor of HEAD, `git diff X..HEAD` touches only `prereg/`, and `prereg/LOCK_synth2c` holds `<sha256>  prereg/addendum_synth2c.md` for the committed addendum. The `required_lock` change makes T3 seeds 10 and above open only with this lock; seeds 0 to 9 still need `LOCK_synth2b` (tested). After X, the synth2b runner refuses to start from a HEAD that includes this change; all 400 synth2b fits are complete and its analysis still runs.

## 3. Data

Cell T3 as in synth2b (thin and noisy: 60 relations, 5,000 rows per relation, the C1 rule: the mean of p over the 2 rows of highest q, 55% junk rows), generator seeds 10 to 19, same generator, same split days (train 100 to 700, validation 800, test 900), the same delta **0.0269** (0.10 x (SHARE no edges - row-oracle), from the synth2b gate of T3). **No new gate is run.** Signal-only check on the new seeds (validation day 800, descriptive, no seed is dropped):

| seed | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|
| oracle NMAE | 0.5854 | 0.6001 | 0.5882 | 0.5857 | 0.6131 | 0.5723 | 0.5968 | 0.6002 | 0.5888 | 0.6013 |
| mean-pred NMAE | 0.8344 | 0.8623 | 0.8359 | 0.8206 | 0.8560 | 0.8366 | 0.8531 | 0.8459 | 0.8384 | 0.8753 |

Seed 0 had 0.6188 and 0.8878.

## 4. Arms and sizes

Five arms, 10 generator seeds, model seeds 0 and 1, **100 fits**: SHARE (hidden 64); SHARE with cohort-shuffled edges (hidden 64, control); RGAT (hidden 64); **RGAT matched** (smaller hidden size); **SHARE large** (larger hidden size). Settings as synth2b (depth 2, fanouts [10, 10], batch 512, AdamW lr 1e-3, weight decay 1e-4, clip 1.0, L1 loss, at most 50 epochs, patience 4, B = 10 bases, fresh process per fit, edge-wise layers).

The two other hidden sizes are set by a **closed rule, with no tuning**: RGAT matched = the hidden size in 16 to 128 whose RGAT parameter count at R = 60 is closest to SHARE's at hidden 64 (94,369), ties to the smaller; SHARE large = the hidden size whose SHARE count is closest to RGAT's at hidden 64 (124,833), ties to the smaller. The runner applies the rule itself and the analysis refuses a record with another hidden size or count. Result, from `synth2c_main sizes` (CPU, no data):

| hidden | SHARE parameters | RGAT parameters | role |
|---|---|---|---|
| 54 | 68,119 | **93,823** | RGAT matched (target 94,369, difference -546) |
| 64 | **94,369** | **124,833** | SHARE, RGAT (as in synth2b) |
| 74 | **125,019** | 160,243 | SHARE large (target 124,833, difference +186) |

## 5. Comparisons

Unit = generator seed (10), model seeds averaged, paired differences signed so that positive means the first arm is better; intervals mean +- t x SD / sqrt(10) with 9 df (t = 2.262 for 95%, 1.833 for 90%). Labels: "difference" (Holm-adjusted p < 0.05 and the 95% interval excludes 0); "equivalent within delta" (the 90% interval strictly inside +-0.0269); otherwise "no detectable difference". Both of the first two can apply at once; the headline then says "equivalent within delta". The word "tie" is not used.

**Primary family (Holm over three):**
1. **SHARE vs RGAT matched (named contrast).**
2. SHARE large vs RGAT (hidden 64).
3. SHARE vs RGAT (hidden 64): the replication of synth2b T3 on fresh seeds.

**Control (unadjusted, outside the family):** SHARE vs its cohort shuffle. If SHARE does not beat the shuffle by more than delta, no claim is made and the report shows numbers without labels.

**Descriptive, no labels:** SHARE vs SHARE large (capacity effect); RGAT vs RGAT matched (what shrinking costs RGAT); parameter counts, seconds per fit, peak memory; the synth2b T3 numbers (seeds 0 to 9) next to these (seeds 10 to 19) for SHARE and RGAT. Absolute NMAE is not compared across seed sets; only paired differences are.

## 6. Hypotheses (written after the synth2b test numbers, before any test number of seeds 10 to 19)

- **H1, control.** SHARE beats its cohort shuffle by more than delta. Opposite: no claim.
- **H2, named contrast, SHARE vs RGAT matched.** **No direction is predicted.** On seeds 0 to 9 at hidden 64 SHARE led RGAT by +0.0058 (equivalent within delta), and shrinking RGAT to hidden 54 could widen or leave that gap. All three outcomes are reportable.
- **H3, replication.** SHARE vs RGAT (hidden 64) is equivalent within delta on the fresh seeds, as on seeds 0 to 9. Opposite: a difference larger than delta in either direction.
- **H4, reverse match.** **No direction is predicted** for SHARE large vs RGAT (hidden 64).

## 7. Claim ladder (wording fixed before the numbers)

1. Only if H1 holds: "The pipeline detects the planted signal on the fresh T3 seeds."
2. "Shared attention is a better use of a parameter budget than per-relation attention" is claimed **only if** comparison 1 is labelled "difference" with SHARE better **and** the mean difference exceeds 0.0269, with the fixed wording above, for this cell only.
3. If comparison 1 is equivalent within delta: "At about 94,000 parameters, SHARE and a smaller RGAT are equivalent here; the parameter saving is real, but the shared attention vector adds no measurable accuracy over a smaller RGAT."
4. If the matched RGAT is better by more than delta: "At equal parameters a smaller RGAT is the better model in this cell."
5. Nothing here is carried to real data or to other cells; T3p is not part of this study.

## 8. Time budget and stop rules

100 fits at about 28 s (synth2b means: SHARE 27.8 s, RGAT 27.2 s) give a little under 1 hour. `TYPICAL_HOURS` is 1.0; the runner **pauses at 2.0 hours**. No fit is rerun without a recorded failure and an explicit `--reopen`. A failed fit is reported. No setting is changed after any test number exists.

## 9. Disclosure

- This study was designed on 2026-12-26 after the synth2b test numbers were known; it is post hoc in that sense. The hypotheses above were written before any test number of seeds 10 to 19.
- The test labels of seeds 10 to 19 were not opened before this lock. The signal-only check in section 3 uses validation day 800 only.
- Hidden sizes come from the closed rule in section 4, evaluated on parameter counts only; no accuracy number of any size exists.
- `synth2.required_lock` was changed after the synth2b code commit (two lines, seeds 10 and above of T3 need this lock); the full suite passes without any edited test.
- T3 is the only cell used here, and it was one of three noisy thin cells tried in synth2b (two dropped at the gates). Variable thickness with noisy neighbours is untested.
- RGAT and RGCN were never run on thin cells at R >= 100; this study does not address that.

## 10. Before locking

1. Fill the code commit line with commit X, the last commit that touches anything outside `prereg/`.
2. Check that the line starting with "Code commit:" occurs exactly once and no placeholder text remains.
