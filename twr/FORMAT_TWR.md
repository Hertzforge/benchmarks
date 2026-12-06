# MIMO TWR Problems (Draft 0.1)

Status: draft, not released. This file describes the MIMO time waveform replication (TWR) suite
of this benchmark set. It covers what a problem folder holds, how each number in it was chosen,
the case files the runner reads, the run fields the scorer reads, and what the scorer reports.
The structures are the MIMO Random suite's (version 0.2), byte for byte. `FORMAT.md` at the root
of this repository describes them and the simulator's level rule.

Code, all in `twr/`:

| File | What |
|---|---|
| `twr_model.py` | The suite's constants and model: the record grid, the record kinds, the reference kinds, the full-level sizing rule, the reachable part, the ladder |
| `make_twr_problem.py` | Makes the problem folders, with the generation checks |
| `make_cases.py` | Writes the runner's case files (`mtwr-case/1`) from problem folders |
| `case_schema.py`, `mtwr-case-1.schema.json` | The runner's case schema (copied from the runner unchanged) and a checker for it |
| `twr_scorer.py` | The scorer: several readings, never one verdict |
| `plan.py` | The matrix: structures, record kinds, reference kinds, laws, jobs |
| `record_jobs.py` | The study's and the audit's job sets, with their case files |
| `batch.py` | Runs a job set through a runner and the scorer, at most 9 processes; can make the problems as it goes |
| `start_agent.sh` | Starts a batch detached, as a launchd agent |
| `pilot.py` | Clock time and disk of a batch, by law, frame and tier, and the projection of a matrix from it |
| `pyloop/` | The Python loop: the five built-in laws restated, run on the same cases, writing the same run format |
| `agree/` | The agreement set (the runner and the Python loop on the same 120 cases) and its comparison |
| `make_claims.py` | The claims rule: every claim the rule gives from the study's cards (pair, level, effect), which paper each goes in, the descriptive summary, and the audit's test; the rule is stated in its docstring |
| `heldout/` | The audit's held-back structures (seeds 110 to 119, replacements from 120: the Random generator's choice, export and stager) and job list, and the audit batch's launcher (`start_audit.sh`, which sets `TWR_HELD_BACK` and starts nothing unless asked) |
| `publication_check.py` | Every generated or shipped file: no avoided word, no local path, no listed name |
| `tests/` | `python -m pytest twr/tests`; set `TWR_PROBLEMS` and `MTWR_TESTBED_CACHE` for the bit-identity test |

## 1. The Record Grid and the Record Kinds

Every record is 131,072 frames at 8,192 Hz (16 s): 512 frames of rest, a section of 129,024
frames (15.75 s), and 1,536 frames after it for the response's ring-down. The band is 20 to
2,000 Hz.

Each forcing channel is composed in the section. It is band-limited to the band on the
section's lines, its mean is removed, and it is shaped by 0.1 s cosine ramps at both ends, then
padded. Three kinds:

| Kind | Forcing |
|---|---|
| `stationary` | Gaussian random, independent per channel, flat in the band, at a steady level |
| `level` | The same kind of record under one slowly changing level common to every channel: eight equal stretches at the levels 0, -3, -6, -9, -12, -3, -6, -9 dB in a seeded order, joined in dB by 0.25 s raised cosines |
| `transient` | A stationary background at -12 dB with eight transients on it at seeded times, at least 1 s apart and clear of the ramps, common to every channel. Each transient is a 40 ms Hann burst of Gaussian noise, independent per channel, at four times the unit rms |

The forcing's seed list is `[seed, controls, kind, reference kind, 29]`: the structure's seed,
the frame's control count, the index of the record kind, the index of the reference kind, and
the suite's constant 29. The tier is not in it, so the tiers of a frame at one seed share one
forcing.

## 2. A Problem Folder

Named as the Random folder it is built on (`frame-12x6-realistic_s00`). `<k>` is the record kind
and `<r>` the reference kind (`own`, `field`). All arrays are little-endian float64,
(channels, 131072), m/s^2 or structure volts.

| File | What |
|---|---|
| `structure.json` | The Random problem's, byte for byte; its SHA-256 is checked against the Random problem's record when made |
| `reference_model.py` | The repository's reference model, copied |
| `twr_model.py` | The suite's model, copied, so the folder alone remakes its references |
| `fitted.py` | The linear tier's step (the simulator's fitted modal filters), copied |
| `problem.json` | The record: identity, stage, effects, held-back and tuning flags, grid, the level rule in time, the full level, what is given to the law and what is kept for scoring, the ladder, the references, the checks |
| `reference_<k>_<r>.json` | The reference's description: kind, units, grid, section, band, files with their SHA-256, the files in the runner's form, controls, held-out gauges, the yardstick, `drive_gain`, `drive_ceiling_vpk`, what it is judged against, and the sizing record (`info`) |
| `reference_<k>_<r>.f8` | The reference at the controls at full level |
| `reference_<k>_<r>.ref.json` | Its header in the runner's form (`mtwr-reference/1`) |
| `scoring/held_out_<k>_<r>.f8` and `.ref.json` | The response at the held-out gauges under the same forcing |
| `scoring/reachable_<k>_<r>.f8` and `.ref.json` | The reachable reference (section 3) |
| `scoring/yardstick_drive_<k>_<r>.f8` | The yardstick drive, structure volts (section 3) |

Given to the law: the controls' responses as the engine measures them, its drives, the reference
at the controls, and the ladder. Kept for scoring: the held-out gauges, the reachable reference,
the yardstick drive.

## 3. The References

Every reference is the response of the structure as it is in service to a stated forcing,
played from rest. It is stepped as the engine's simulator plays it (below), so the level rule acts.

- `own`: the forcing is played on the structure's own shakers. The response at the controls is
  the reference. At full level, the forcing is the ideal drive. Every control can be reached
  exactly by some drive (that one).
- `field`: a derived structure is made for reference making only. It has the same modes, output
  shapes and simulator settings, but its drive shapes are replaced by the output shapes at every
  held-out gauge, used as force points by reciprocity. Its `residual` is emptied and its
  `feedthrough` set to 0, both being shaker terms. The forcing is applied at those points, and
  the response at the controls is the reference. The force scale is arbitrary and is fixed by the
  sizing rule (section 4). No ideal drive exists.

The reachable reference is stored for both kinds. On the record's lines inside the band, it is
the reference projected onto what the shakers can reach, H H+ R per line, with H the exact
small-signal response at the controls (`reference_model.discrete_frf` at amplitude ratio 0,
delays and the equalized step included). H+ is the Moore-Penrose inverse, unweighted and without
regularization. Outside the band the reachable reference is zero. The unreachable part is R minus
that, given per control in percent of the control's rms about the mean.

Every structure is stepped as the engine's simulator plays it (`twr_model.simulate`). A
structure of the linear tier (`simulator.discretization` of kind `fitted`) is stepped by its
fitted modal filters, the simulator's own, restated in `sine/pyloop/fitted.py` and copied into the
problem folder as `fitted.py`. Its exact small-signal response, used for the reachable reference
and the yardstick, is the filters' response, which carries the filters' four-sample delay. Every
other structure is stepped by `reference_model.simulate_level`. The reference model's own step for
a modal structure, the triangle hold, departs from the fitted filters' response (their delay
taken out) by a median of 4.2 to 5.0 percent over the band on the six linear structures of the
screen, and by at most 16 to 19 percent, near 2,000 Hz.

### At Rest

The engine refuses a reference column whose first or last sample is over 1e-3 of the column's
peak. The response still rings at the record's end, and the reachable reference also leaks into
the rest before the section. So the problem maker brings every reference, held-out reference and
reachable reference to rest with the engine's own drive taper (`twr_model.rest_window`):

- Over the first 256 frames (the outer half of the 512 frames of rest), the record is multiplied
  by a raised cosine that rises from 0 at the first frame: 0.5 (1 - cos(pi k / 256)), k = 0 to 255.
- Over the last 768 frames (the outer half of the 1,536 frames after the section), it is
  multiplied by a raised cosine that falls to 0 at the last frame: 0.5 (1 + cos(pi k / 768)),
  k = 1 to 768.
- Every other frame, the section included, is left as it is.

The taper is applied after the reachable reference is computed from the untapered reference, and
the reference's readings (rms per control, unreachable part) are taken on the tapered arrays.
`info.at_rest` in the reference's record gives the rule, the end fraction and the largest change
the taper made to any channel, in percent of the untapered rms. The ideal drive is not tapered.
Problem folders run on the engine as they are.

A Field case names the reachable reference as `judge_reference`, so every error of a Field run
is judged against it. The error against the reference itself is reported beside it. An Own case
is judged against its reference.

The yardstick drive is the drive the scorer measures the run's voltages against. For Own, it is
the ideal drive. For Field, it is the small-signal least-squares drive H+ R on the band lines.
`drive_gain` is the yardstick drive's peak at full level, in structure volts per engine volt, so
the yardstick drive is 1 engine volt peak. `drive_ceiling_vpk` is 6 dB over that. It is the scorer's headroom line
(6.9), not a guard: no producer stops a run on it.

## 4. The Full Level

The sizing rule is the Shock suite's, applied to a record. A play small enough that the level
rule does not act gives the peak modal envelope A per unit scale. The article's modes are those
that carry a level rule, 20 to 2,000 Hz. The scale s is found by bisection between 1e-6 and 1e6.
At s, the median over the article's modes of the rule's change of size at s A / a_ref equals the
median |frequency change| of the Random suite's full level for that structure
(`level_targets.frequency_change`).

A full level beyond the rule's reachable change by at most 1e-9 (relative) is sized to the
reachable change. Anything beyond that is a refusal, and so is a search that ends at its bound.

A structure without a level rule takes the scale of a member, so that structures that are
compared share one level:

- A linear structure takes its realistic member's scale: the same frame, seed, record kind and
  reference kind.
- A single-effect variant (`_soft`, `_hard`) takes the scale of its two-effect member at the same
  tier.

## 5. The Ladder, the Guards and the Cases

The ladder is the product's MIMO TWR default: rungs at -12, -9, -6, -3 and 0 dB, at most 8 plays
a rung, a gate of 10 percent, and the rung rule `when_settled`. Each play starts from rest.

- A lower rung is left when the worst control's error has settled, or is still improving at the
  rung's eighth play. Settled means within 5 percent of the rung's best after at least two
  plays.
- A lower rung is left only when the rung's best is at most 5 times the gate. Otherwise the run
  ends at that rung as not passed.
- Full level is left only on a pass: every control's rms error about the mean is at most the
  gate.
- Two rises in a row of more than 5 percent, or an error over 1.5 times the rung's best, end the
  run as diverged.

The guards are the runner's two settings:

| Guard | Drive ceiling (the case's volts) | Growth limit a play | First drive's predicted peak over the reference's | Envelope abort | Divergence guard |
|---|---|---|---|---|---|
| `default` | 10 V | 10 dB | 2 | 0.5, on 1 sample | 3 plays |
| `widened` | 1000 V | 120 dB | 10 | 1.0, over 64 samples | off |

Each built-in law also has its own growth limits: 120 dB for `matrix`, `followed` and `tempered`,
and 6 dB for `gradient` and `paired`, each with a 40 dB floor. The tighter of the guard's limit
and the law's own limit applies. The runs of record use `widened`. The `default` set measures the
protective defaults.

A run at `default` can also end before its first play as `held`. The run file's outcome then has
the class `held`, no engine outcome, no reason and no guard, and no play is recorded. Its detail
names, for each control it lists, the share of the control's reference that is out of reach
(unreachable on the trusted lines, or on lines the identification cannot see), over its 10 percent
gate.

A case (`mtwr-case/1`, the runner's format) names the following:

- the problem's structure, the reference at the controls, the held-out gauges and their
  reference, and for Field the judge reference, each with its SHA-256;
- the grid and the band;
- `drive_gain`;
- the law, the guard, and the measurement noise: 1e-3 times the reference's rms over all
  controls, seed 11.

The ladder is left out, so the product's default applies. Every path is relative to the problems
folder. The case id is `<problem>__<kind>_<ref>__<law>__<guard>`. The case writer refuses a
held-back structure.

## 6. The Scorer's Readings

No reading is the verdict, and no law is graded as a whole. Each reading is given per control,
at the held-out gauges where they are recorded, and pooled, each with its line. Every line is
the benchmark's own, drawn from MIL-STD-810H Method 525.2 as Method 527.2 Annex C applies it to
multiple exciters.

From the run file (every run):

| | Reading | Line |
|---|---|---|
| 6.1 | Ends: each control's rms error about the mean on the last full-level play, judged as section 3 says; inside if every control is at most the line | 10 percent (the product's gate); 5 percent reported beside it (525.2 4.5.3, "e.g., 5 percent time average rms error") |
| 6.2 | Reachable (Field): the error against the reference itself and the unreachable part per control, beside the judged error | none |
| 6.3 | Plays and completion: plays to the first full-level pass; plays scored (the count, or 40 when full level never passes); the outcome class, the guard that ended the run, the top rung, the rungs passed | none |
| 6.8 | Exposure, every play: each channel's worst short-time rms (1,024-frame windows, hop 512, windows over 0.1 of the reference's rms) and peak over the reference's, in dB, at the controls and the held-out gauges; the channels over the line | 3 dB |
| 6.9 | Drive: the largest drive peak over the yardstick's peak; the last full-level play's drive norm over the yardstick's | 6 dB headroom |

A play cut short by a guard has no readings (its errors, drive and exposure are null) and counts
only in the plays, the full-level plays and the outcome: "the last full-level play" in 6.1, 6.9
and the record's readings is the last full-level play that carries readings, a cut-short play is
never a full-level pass (6.3), and a run whose full-level plays were all cut short has no ends
play, as a run that never reached full level.

From the record of the last play (`record/`, written for a diagnostic subset; taken only when that
play is at full level and is the last full-level play):

| | Reading | Line |
|---|---|---|
| 6.4 | Short-time rms: the ratio of the response's to the reference's rms in each counted window (the windows of 6.8), the share of windows inside | +/-1 dB (525.2 4.2.2 c(3)(a)) |
| 6.5 | Spectrum: the response's autospectrum over the reference's on 1 Hz lines in the band (Welch, 8,192 points), plain and normalized to equal rms, the share of lines inside | +/-3 dB (525.2 4.2.2 c(3)(b)) |
| 6.6 | Shock response (transient kind): maximax absolute-acceleration SRS, Q 10, at the twelfth-octave points 1000 x 2^(k/12) Hz, k = -67 to 12 (20.3 to 2,000 Hz), the response's over the reference's, the share of points inside; the Shock suite's calculation | -6/+3 dB (525.2 4.2.2 c(2)(a)) |
| 6.7 | Peaks: each channel's 8 largest reference peaks at least 0.5 s apart in the section, against the response's largest magnitude within 2 ms of each, the share inside and the worst | +/-20 percent (525.2 4.2.2 c(2)(b)) |
| 6.10 | The held-out gauges' error, short-time rms, spectrum, peaks and shock response, as above | as above |
| 6.11 | Drive shape: the norm and peak over the yardstick's, the largest drive's share of the drive power, and the opposition ratio ||D|| / ||H+ H D|| on the band lines (1 when no drive is spent outside what reaches the controls) | none |
| 6.12 | State as tested: each article mode's fractional frequency change from its peak modal envelope, on the last full-level play and in service under the forcing that made the reference; medians and the worst difference | none |

The time-history readings need the record, which only a runner that writes `record/` gives. A run
without it has those readings null, and the card says why.

## 7. What the Scorer Reads From a Run

The run folder holds `run.json` (`mtwr-run/1`, the runner's format) and, for the diagnostic
subset, `record/`. The scorer reads only keys the format marks common, so it reads the runner's
runs and the Python loop's alike:

- `source`, required: a run without it is refused;
- `structure` (its SHA-256 must be the problem's), `grid`, `reference` (its file, the judge file
  and the held-out file), `settings` (guard, band, `drive_gain`), `law`;
- `outcome`, and for each play: `rung_db`, `full_level`, `rms_error_pct`, `rms_error_full_pct`,
  the worst control, `global_rms_error_pct`, `drive_rms_v`, `drive_peak_v` and `exposure`.

`record/record.json` gives the recorded play's index and rung and the arrays of the controls, the
held-out gauges and the drives (engine volts), each (channels, frames). The card is
`hertzforge-benchmark-twr-card/0.1-draft`.

## 8. The Matrix

| Block | Frames (controls x drives) | Tiers | Structures |
|---|---|---|---|
| A | 12x3, 12x6, 24x12, 6x6, 12x12 | linear, realistic, strong | the Random study's twenty seeds (0 to 9, 32, 33, 12 to 15, 34, 17, 35, 19): 300 |
| D | 12x6, 6x6 | softening only and hardening only, realistic and strong | the first ten of those seeds: 80 |

That makes 380 structures. Each carries three record kinds by two reference kinds, six references.
A job is a problem, record kind, reference kind, law and guard. The five built-in laws (`matrix`,
`gradient`, `paired`, `followed`, `tempered`) at `widened` give 11,400 jobs a version. There are
two versions: the shipped runner's (the runs of record) and the Python loop's.

The job sets (`record_jobs.py`), for each version:

| Set | Jobs |
|---|---|
| `study` | the matrix |
| `study_defaults` | frames 12x6 and 6x6, every tier, the first two seeds, at `default` |
| `study_repeat_1` to `_3` | every job of two structures, each with a noise seed of its own |

The audit sets are the same three on the held-back structures (seeds 110 to 119; replacements
from 120). They are made by their own generation, with the held-back flag. The tuning seeds
(30, 31, 40, 41) are never scored.

### Running a Set

`batch.py` runs a job set. Its defaults keep a set from loading the machine past half its cores:

- Every process it starts (runner, scorer, problem maker) runs under `nice -n 10`, with
  `RAYON_NUM_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `VECLIB_MAXIMUM_THREADS` and `NUMBA_NUM_THREADS` set to 1.
- The workers default to half of `sysctl -n hw.ncpu`, and are never more than 9.
- Before each process starts, the machine's CPU use is read as `ps -A -o %cpu` summed over every
  process. While it is over half the cores, nothing starts.
- No job starts while the free disk is under the stated line.

Given the Random suite's problems (`--random`), the batch makes each structure's problem as it
goes, runs that structure's jobs, then deletes the problem folder. A member is kept until the
structures that take their scale from it are made. At most two structures with jobs left are on
disk at once (`--resident`). The disk a study needs is then a few problem folders and the run
folders, not the whole set of problems at once.

- No structure is made while the free disk is under `--min-free-make-gb`. The runs of the
  structures already made go on, then the batch ends.
- No run starts while the free disk is under `--min-free-gb`.
- The batch is continued by starting it again. Every run already scored is skipped. A run folder
  without a card, or a structure folder left by a start that did not end, is removed, and is
  made or run again whole.
- After every task, the batch writes `progress.json` beside its log. It gives the runs scored,
  failed, skipped, running and left, overall and by frame, plus the free disk, the measured rate
  of the current start, and the end time that rate gives. The log's last line is `BATCH END`.

`start_agent.sh` starts a batch detached, as a launchd agent of the user. The agent's script,
plist and output go in a folder given to it.

The agreement set is 120 cases: every combination of law, record kind and reference kind four
times, on four different check structures, spread over them. It is run by the runner and by the
Python loop. The tolerance is fixed before any run:

- the same outcome class on at least 95 percent of the cases;
- the median over the cases of |20 log10(e_python / e_engine)| at most 0.5 dB, where e is the
  worst control's error on the last play at the highest rung reached.

### The Agreement's Record

The agreement failed on outcome. The lines were kept as fixed.

| Reading | Line | All 120 | The 60 added after the first 60 |
|---|---|---|---|
| Same outcome class | at least 95 percent | 94.17 percent (113 of 120): outside | 93.33 percent (56 of 60): outside |
| Median absolute error difference | at most 0.5 dB | 0.318 dB (105 cases): inside | 0.413 dB (52 cases): inside |

In each of the seven cases that differ, both producers apply the same rule, and they fall on
either side of its line:

- In four Field cases, the engine's error rose by more than 5 percent on two plays in a row, so
  its divergence rule ended the run. The loop's error rose more slowly, and its run ended not
  passed.
- In one Field case, the loop's error changed by under 5 percent at over 5 times the gate, so its
  run ended at that rung. The engine's improved by more and went on.
- In one Own case, the loop's model put the first drive over the first-drive bound. The engine's
  model passed it, and the run diverged.
- In one Field case, the engine left more lines untrusted than the loop did.

Two causes underlie these. First, each producer built its model from its own identification.
Second, the loop stepped the linear tier with the reference model's triangle hold, while the
simulator plays the structure's fitted discretization. On the linear tier, the median absolute
error difference was 1.953 dB over 24 cases, against 0.246 dB over the other 96.

The results of the five built-in laws are the shipped engine's only. A result of the Python loop
may back a claim only about a law that exists only in Python, and only once the second agreement
passes its lines. Until then, no result of the Python loop enters any claim.

### The Second Agreement

A second agreement on fresh structures is fixed before any run. Its lines are judged on
comparison (b).

- **Structures.** The ten families of the first agreement at study seed 3. That seed is not used
  by any earlier agreement, pilot, screen or tuning set, and it is not held back. The families
  include the two linear structures and the 24x12 frame. The set has 120 cases, laid out by
  `agree/jobs.py` as before.
- **Arms.**

  | Arm | What runs |
  |---|---|
  | `hf_own` | The runner with `--write-model`. |
  | `hf_ideal` | The runner with `--ideal-frf --write-model`. |
  | `py_given` | The loop with `--ident <the hf_own run>`. |
  | `py_mguard` | The loop with the exact response for the law and `--guard-ident <the hf_own run>`. |
  | `py_own` | The loop with its own identification. |

- **Comparisons.**
  - (b) `hf_own` against `py_given`: the same model is given to both. (b) carries the lines.
  - (a) `hf_ideal` against `py_mguard`: the law sees the exact response, and the guards see the
    measured model.
  - As screened: `hf_own` against `py_own`.

  (a) and the as-screened comparison are reported beside (b), with no line.
- **Proof pairs.** These run first, before the sample: 10 cases, one per structure (`matrix`,
  stationary, Own, noise 0), under comparison (a). They must have the same outcome and number of
  plays, and every play's per-control error must be within a relative 1e-5. On every `hf_ideal`
  run, the loop's exact response, turned into the engine's convention, must equal the run's file
  to a relative 1e-9.
- **Lines.** They are the same as the first agreement's: the same outcome class on at least 95
  percent of the pairs, and a median |20 log10(e_loop / e_engine)| of at most 0.5 dB.
- **Per pair.** Each pair is compared card by card.
  - A pair agrees on its outcome when the outcome class, what ended the run and the top rung are
    equal, and the plays are within 2, or 10 percent of the larger.
  - A pair agrees on its readings when each reading is within its tolerance: 0.5 dB for the
    worst, median and global errors, the top rung's errors, the controls' exposure and the drive
    readings; 1.0 dB for the per-control errors and the held-out exposure; 0.05 points for the
    unreachable share; 1 for the counts of controls inside.
- **Margins.** Every pair that differs on outcome is given its margin to the line that decided
  it: the divergence rises, the plateau's change, the bound on leaving a rung, the first-drive
  ratio or the gate. It is read from both runs' judged errors.
  - A pair within 1 point of the line on both sides (0.5 for a ratio) is reported as near a line.
  - For each pair of (b) that differs, the loop runs again with noise seeds 12 and 13, and the
    difference is noise-sized when the loop's three outcomes include the engine's.
- **Followed to a cause.** Every difference beyond these criteria is followed run by run to a
  cause. It is then either fixed in the loop or recorded as a known difference with its size.

### The Second Agreement's Record

The second agreement passed its lines on comparison (b). All 600 runs ended; the runner's turn
proof held on all 120 `hf_ideal` runs, to a relative 1.3e-10 at most, and every `hf_ideal` run
held the same identification as its `hf_own` run. The loop's 360 runs were made again after the
two loop fixes below, on the same problems; the runner's 240 runs stand. The table is the second
run's.

| Comparison | Same outcome class | Median absolute error difference | Agree on outcome | Agree on readings |
|---|---|---|---|---|
| (b) `hf_own` / `py_given` | 120 of 120 (100 percent): inside | 0.0005 dB: inside | 120 | 117 |
| (a) `hf_ideal` / `py_mguard` | 120 of 120 | 0.0006 dB | 120 | 113 |
| As screened `hf_own` / `py_own` | 111 of 120 (92.5 percent) | 0.245 dB | 100 | 55 |

- **Proof pairs.** Three of the ten held to a relative 1e-5: the three jointed 6x6 structures.
  The proof pairs found two rules the loop did not restate, and the loop now restates both:
  - The engine leaves a rung from its last play corrected once more by the law, or from an
    earlier best play with that play's drive as it was played.
  - The engine holds a control on the hypotenuse of its unreachable share and its untrusted
    share, not on the unreachable share alone.

  The other seven have the same outcome class. Six have the same plays, and their per-control
  errors differ from the runner's by a relative 1e-5 to 3.6e-4. The cause of this residue is not
  found. It is about a thousand times under any reading's tolerance. On the 24x12 structure, the
  runner missed three law calls over their time budget, and a missed call replays the last drive.
  The loop has no budget, so it played one play fewer. This depends on the machine's load; the
  sample's runner arms missed no call. The 24x12 case is reported in the benchmark paper as a
  finding: on big structures the engine's result depends on the machine's speed, because the 4 s
  law-call budget is wall-clock time.
- **(b).** Every pair has the same outcome class. In the first run one pair differed: a
  `paired` Field case on a strong 12x6 structure, with the same judged errors on all three plays.
  The runner ended it as diverged, and the loop at its envelope watch, which was not the runner's.
  The loop now keeps the runner's watch (section 9), and the pair ends as diverged in both.
- **(a).** Every pair agrees on outcome. In the first run two `gradient` pairs did not: the runner
  played 2 plays and the loop 6 and 8, because the loop counted a play as limited when the law's
  own 6 dB growth clamp acted, and a limited play does not plateau. The loop now counts a clamp
  only where the guard's limit is tighter than the law's own, as the runner does.
- **What the second run changed.** Only the runs the two fixes touch: 9 of `py_given`, 8 of
  `py_mguard` and 8 of `py_own`. Each is now a `gradient` run with the runner's plays, or the
  `paired` case above, with the runner's class. No other loop run changed.
- **Readings.** On (b), three pairs miss a reading, all `followed` Field cases on 6x6 structures:
  two in the error readings, by 0.64 to 2.17 dB, and one in the global error, by 0.504 dB against
  its 0.5 dB line. On (a), seven pairs miss a reading.
- **As screened.** Nine pairs differ in class. Four are linear 12x6 cases that the runner passed
  and the loop did not. Two are `paired` cases where the loop's own model put the first drive
  over the bound. These come from the identification, and they carry no line.

The second agreement passed, so a result of the Python loop may back a claim about a law that
exists only in Python. The results of the five built-in laws remain the shipped engine's only.

## 9. The Python Loop

`pyloop/run_case.py` runs one case and writes `mtwr-run/1`: every common key, and of the engine's
keys the play kind, the pass flag, the judged errors (`engine_rms_error_pct`), the growth-limit
flag (`limited`), the seed play's `first_drive_ratio` and the prediction's hold record. Keys the
loop cannot know are null. The laws' math is held to the product's law math by its parity
vectors, to 1e-12.

**The step.** The loop steps each structure as the runner's simulator does (`pyloop/stepper.py`).
A structure of the linear tier (`simulator.discretization` of kind `fitted`) is stepped by its
fitted modal filters, the Sine suite's `sine/pyloop/fitted.py`. Every other structure is stepped
by `reference_model.simulate_level`. Its small-signal response is the stepped filters' exact
response. The run file's `producer.simulator` names the step used.

**The identification.** `--ident` selects the model the law is built on:

- `random` (the default): a simulated random identification at the first rung's level. The
  identification's `level_db` is the mean of the controls' levels, `drive_vrms` is per drive in
  the case's volts, and `trusted_pct` counts the band's grid lines.
- `small_signal`: the structure's exact small-signal response, every line trusted.
- An engine run folder written with the runner's `--write-model`: the model in its
  `law_identification.f8`, divided by the case's `drive_gain`, with its coherence and trust as
  written. The loop refuses a run whose structure, rate, controls, drives, drive gain, limits,
  file size or file SHA-256 do not match the case, or that has no `delay_turn_samples`.

`--guard-ident <engine run folder>` forms the prediction, the hold, the judged reachable
reference and the first-drive check from that run's model, while the law is built on
`--ident`'s. `--noise-seed` replaces the case's noise seed.

Under either engine run, the loop takes the engine's alignment. Each play's response, at the
controls and the held-out gauges, is advanced by the run's `delay_turn_samples`: the record is
followed by that many samples at rest and read from that sample. A model the loop makes itself is
turned to match, by `exp(+j w turn / fs)`. The turn proof (`run_case.turn_proof`) holds an
engine run built on the exact response to the loop's own exact response, turned.

Where the engine's behavior is stated, the loop follows it:

- **What a run is judged against.** With `judge_reachable` (every Field case), the pass and the
  rung rule judge each control against the reachable reference of the prediction. The run
  file's errors are against the case's judge reference. Without it, a control out of reach
  over its gate holds the run. Under `default`, the hold ends the run (`held`). Under `widened`,
  it is answered by judging each held control against the prediction's reachable reference.
- **The first drive's check.** As the engine's `first_drive_ratios`: the model's response to the
  first drive on every line of the record, every element of the model taken as trusted, has its
  peak about the mean over the reference's peak about the mean taken per control. A flat
  reference reads 0. A value over the guard's bound ends the run before any play, as
  `law_fault`.
- **The rung rule's details.** As the engine's `rung_step`. The divergence end is checked before
  the pass. A rung below full level is left on a plateau, `0.95 prior < e <= 1.05 prior` with
  `prior` the best error before the last play, or as still improving at its last play. Either
  needs that no growth limit acted on the step that made the last drive. A clamp counts only
  where the guard's limit is tighter than the law's own; a clamp at the law's own limit is the
  law's, and the engine does not count it.
- **The envelope watch.** Each control's response and its target (the reachable reference for a
  control judged against it, else the reference) are each taken about their running means over
  the play so far. The abort band is the guard's fraction of the target's peak about its mean,
  never more than the reference's. A control trips at the guard's count of samples in a row over
  the band. The earliest trip ends the run as `tripped` (`envelope`), and the run file's end
  detail names its control and frame.
- **The bound on leaving a rung.** A lower rung is left only when its best play's worst error is
  at most 5 times the gate.
- **Trust.** A line is trusted where its coherence is at or over the floor.
- **Noise.** The measurement noise is added at the held-out gauges as well as at the controls,
  from a stream of its own (`default_rng([seed, 3])`; `[seed, 2]` is the identification's).

These still differ, with no setting to match:

- The identification, under `random`: the engine identifies the structure its own way, so its
  prediction and its reachable reference differ from the loop's. The second agreement takes
  this out by giving the loop the engine's model.
- The engine's law-call time budget and its drive taper at the record's ends.
- The engine's other station checks: input overload and response loss.

Exit status follows the runner's: 0 when the run reached the end of its ladder, 1 when it ended
any other way, and 2 when the case was refused.

## 10. Generation Checks

Any one of these failing is a refusal, which stops the problem. The log's last line counts them.

- The structure matches its Random record.
- Every mode's highest reachable frequency is under the Nyquist frequency.
- The full-level forcing, and the same forcing 6 dB higher, play to finite responses.
- The references and the yardstick drive are finite.
- Every reference, held-out reference and reachable reference starts and ends at rest: its first
  and last sample at most 1e-3 of its peak, per channel.
- A held-back structure is refused unless the held-back flag is given.

The construction is the research testbed's, moved here with its numbers unchanged. Before the
taper, the references are the same to the last bit. Where the testbed's references are present,
the tests check that each file equals the testbed's reference times the rest window to the last
bit, and that one reference made again without the taper equals the testbed's on every frame.

## 11. Choices

| Choice | Why |
|---|---|
| Field force points at every held-out gauge | The forcing comes from where the law cannot see, so part of the reference is unreachable, as in service |
| Field judged against the reachable reference | A law should not be scored on what no drive can reach; the error against the full reference is reported beside it |
| Field yardstick H+ R | No ideal drive exists; the least-squares drive is the smallest that reaches the reachable part |
| Linear and single-effect structures take a member's scale | Tiers and variants are then compared at one level |
| `paired` pairs drives over the controls spread evenly | The product's default pairing |
| The agreement's error reading is the median absolute dB difference | Both directions of disagreement count; the signed median is given beside it |
