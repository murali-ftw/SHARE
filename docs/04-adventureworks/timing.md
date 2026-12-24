# Timing fits (AdventureWorks step 4, validation only)

SHARE, seed 0, real edges, 3 epochs (as Stage A's G2), fanout 10 per hop, batch 512, CPU, 8 torch threads, this Mac (24 GB). No test label read, no test metric computed. Records: `runs/aw/timing/` (git-ignored). Script: `scripts/04-adventureworks/aw_fit.py --max-epochs 3`.

## Depth

The Stage A coverage rule (prereg/addendum.md section 5) gives, per task ([coverage.md](coverage.md)):

| task | depth by the coverage rule | sampled nodes per seed at that depth (20 val seeds) | at depth 3 |
|---|---|---|---|
| D | 6 | 204,670 | 140 |
| A | 6 | 80,163 | 122 |
| R | 7 | > 379,903 (depth 6; depth 7 not run) | 410 |
| P | 5 | 175,504 | 2,454 |

At the rule depth one batch of 512 seeds holds about 40M to 200M sampled nodes. A single [nodes x 64] float tensor would then be 10 to 50 GB, above the 20 GB stop rule and the Mac's 24 GB of RAM, so the rule depths cannot run. Stage A section 16 freezes depth 3 for Stage B. **All fits here use depth 3. This is a deviation from the coverage rule, for Murali to confirm in the addendum** (SHARE2 `docs/decisions.md`).

## Measured (depth 3)

| task | load + build (s) | seconds per epoch (3 epochs) | mean | batches per epoch | peak RSS (GB) | parameters total / graph layers | one fit, 50-epoch upper bound (min) | 75 graph fits, upper bound (h) |
|---|---|---|---|---|---|---|---|---|
| D | 0.47 | 38.7, 39.1, 38.0 | 38.6 | 77 | 14.953 | 201,841 / 137,904 | 32.2 | 40.2 |
| A | 0.54 | 1.6, 1.5, 1.5 | 1.6 | 4 | 6.32 | 202,161 / 137,904 | 1.3 | 1.6 |
| R | 0.52 | 216.7, 213.1, 202.8 | 210.8 | 167 | 15.763 | 202,161 / 137,904 | 175.7 | 219.6 |
| P | 0.47 | 562.3, 666.2, 609.4 | 612.6 | 3 | 18.152 | 201,265 / 137,904 | 510.5 | 638.2 |

**Projected upper bound (every fit runs 50 epochs; all configurations timed as SHARE real edges): 900 h for 300 graph fits.** Projected typical time needs epochs-to-stop, which the gate fits (step 5) measure: see [gates.md](gates.md).

Notes:
- **P is the slow task.** Its seeds are products, whose 3-hop neighbourhoods are large (2,454 nodes per seed). The validation pass (1,056 seeds) takes 354 to 443 s per epoch, and peak memory is 18.15 GB, within 1.85 GB of the 20 GB stop rule.
- **Global-shuffle fits are not timed.** In Stage A they ran about 2 times slower and used more memory. For P that could cross the 20 GB stop rule.
- **LightGBM** (20 fits per task, 80 overall) is timed in step 5. In Stage A, LightGBM fits took seconds.
- **Graph-layer parameters:** 137,904 for SHARE (B = 10, 72 directed types), equal to `docs/models.md`. The encoder has 63,296 to 64,192 parameters, depending on the task's encoder train rows (vocabulary).
