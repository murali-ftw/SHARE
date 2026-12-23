# Sweep run notes

- 2026-12-23: Part 1 (study-outcome, 50 fits) finished with `PART_1_DONE`. The reproduction gate under `LOCK_sweep` passed (13 epochs equal). All 50 records carry addendum sha256 `e6120e41…0bc235b`, code commit `5ccdb95` and run commit `74b6569`; the highest peak RSS was 11.7 GB.
- 2026-12-23: The Part 1 report was produced with `spatial.sweep_analysis --task study-outcome`, as §2 of the addendum says, and committed at Murali's request on the side branch `sweep-part1-report`, before Part 2 ran. This departs from §2 ("committed only after both parts have finished"). It is not on `testing`, so the runner's X..HEAD rule still holds for Part 2. No setting, seed, arm, comparison or analysis choice changed.
