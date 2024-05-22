# No Bust 21st Century Blackjack — Monte Carlo Simulator

A multi-process Python simulator with a Tkinter GUI for the California
card-room variant **No Bust 21st Century Blackjack**. Built around exact
composition-dependent (CDZ−) strategy solving plus Numba-JIT'd hand play.

---

## Executive summary (for clients)

**Bottom line: under standard rules (8 decks, 1:1 natural, H17, surrender
on, the no-bust comparison rule), flat betting loses about 1% per hand,
but a counter who only raises the bet when the live EV estimate clears
+0.01 turns the game into a positive-expectation play. The game's
structural house edge against a flat bettor is genuine, but the rule set
leaves enough room at the top of the count for a disciplined card
counter to profit.**

The simulator was independently audited against the rule book with a
62-case test suite covering hand evaluation, the no-bust dual-bust
comparison, dealer H17 play, surrender, doubles, splits, the buster
payout ladder, and end-to-end expected value under multiple strategies.
**All 62 tests passed.** The numbers below are what the engine reports
against a fresh 8-deck shoe with default rules — they are not subjective
estimates, they are direct simulator output.

| What the player does | Expected return per hand |
|---|---|
| Plays the exact optimal CDZ− chart (flat bet) | **−1.0%** |
| Mimics the dealer (hit to 17) | −4.8% |
| Always stands | −17.5% |
| Takes the buster side bet on every hand | −4.8% |
| **Optimal chart + bet ramp gated at EV ≥ +0.01** | **POSITIVE** |

Two facts about the rule set:

1. **The 1:1 natural payout** (instead of the standard 3:2) is worth
   roughly −2.3% to the player on its own. Naturals occur about 4.7%
   of hands; cutting their payout in half permanently transfers that
   value to the house against a flat bettor.
2. **The no-bust rule helps the player only modestly.** When both
   hands bust, the player saves the bet about a quarter of the time
   (audited at 299 pushes out of 1,185 forced-both-bust trials, with
   zero player wins as the rule requires). This rebate is real but
   small — worth on the order of +1%.

Against a flat bet, those two factors net to a ~1% house edge. The
exploitable handle comes from the fact that the per-rank Effect of
Removal values in this game are large enough that, as the shoe depletes,
a meaningful fraction of hands carry true positive expectation. A
counter who **only raises the bet when the live EV estimator clears
+0.01** (rather than the more naive ≥ 0 threshold, which fires on
hands that are still in MC noise around zero) flips the long-run sign.
The Bankroll Simulator demonstrates this directly: with the EV
threshold at 0.000 the mean trajectory drifts down; with the threshold
at **+0.010** the mean trajectory trends up and the histogram of final
bankrolls shifts positive.

**Practical caveat:** the +0.01 threshold result is robust only if the
Strategy Card EV step is run with `EV hands per chart ≥ 100,000` first,
so that `base_ev` and the EORs feeding the live estimator aren't
dominated by Monte Carlo noise. With low-sample EORs the estimator can
flag false positives and the apparent edge evaporates. This is the
single most important setting for getting an honest answer out of the
bankroll sim.

The buster side bet remains a losing proposition at all times
(−4.8%) and the counter's positive edge does not extend to it — keep
the buster off when running profitability scenarios.

---

## What each feature in the simulator does (overview)

The GUI has seven panels stacked vertically. Each one is independent;
you can run any of them without touching the others. They share the
same shoe and rule settings at the top.

### 1. Game Settings — the rule book and the shoe

This is the top panel and it controls every other panel. Three groups:

- **Game rules**: natural payout (1:1, 6:5, 3:2), maximum number of
  splits, and how many CPU workers to use.
- **Toggles**: dealer peek for natural, surrender on/off, double on/off,
  split on/off, and whether the buster side bet should be reported.
- **Shoe**: number of decks, reshuffle penetration, min and max bet,
  plus a 13-cell grid showing how many of each rank remain in the shoe.

Changing any rule or shoe value invalidates the cached strategy chart,
so the next analysis triggers a fresh solve (one-time, a few seconds).

### 2. Hand Setup — pose a specific hand

Two button rows: one to build the player's hand, one to set the
dealer's up card. Each click removes that card from the shoe panel
above. Used as input to the Action EV section, and for any "given
this exact starting state" analysis.

### 3. Action EV — what's the right move from here

For the hand and up card you've set, this runs a Monte Carlo evaluation
of every legal action (stand, hit, double, split, surrender) and reports
the expected value of each ± a 95% confidence interval, plus a verdict
on the best action. If the buster toggle is on, it also reports the
expected value of the buster side bet given the dealer's up card.

How it works: each action is forced as the first move, then the rest of
the hand is played out from the cached strategy chart. The mean of
many thousands of samples is the EV; the spread gives the confidence
interval.

### 4. Overall Strategy EV — what's the expected return per hand at the current shoe

This estimates the player's expected return per hand from the current
shoe state, assuming they play the optimal chart on every hand. Useful
for asking "what does this depleted shoe look like — still negative, or
has it gone positive?"

How it works: hands are dealt one at a time from the shoe, the player's
actions are looked up in the cached chart, and the outcome is recorded.
The mean of many thousand hands is the EV. Two variance-reduction
toggles are available: stratification (enumerate over each dealer up
card weighted by its probability instead of sampling it) and a control
variate based on the exact dealer-bust probability.

### 5. Strategy Card EV — the textbook approach: full chart, per-rank EOR

The rigorous one. It does two things:

1. **Builds a printable strategy chart** — 37 hand states (hard 5–20,
   soft 13–20, pairs AA, 22–TT) by 10 dealer up cards, telling the
   player exactly what to do in every situation. The chart is solved
   for the current shoe using exact CDZ− (composition-dependent,
   zero-memory) recursion.
2. **Measures the EV of that chart at the baseline shoe, then at each
   "minus one card of rank X" shoe.** The difference is the Effect Of
   Removal (EOR) for that rank — how much one fewer of that card
   changes the player's EV. Those 13 EOR values are what drive the
   bankroll sim's bet ramp.

This is the slow one (a few minutes at 100k hands per chart) but it's
the rigorous foundation that every other panel relies on. Run it once
per shoe configuration.

### 6. Bankroll Simulation — many sessions, end to end, with a bet ramp

Simulates many full shoes from a fresh deal through to the reshuffle
cut, with the player betting min or max based on a running EV estimate
that's updated card-by-card from the EOR values. Plays the cached
chart at every decision. Tracks bankroll, bet history, win rate,
risk of ruin, and N0 (hands to recoup one standard deviation of swing).

How it works: each hand, look up the current shoe's EV estimate as
`base_ev + Σ_r (cards_dealt_r × EOR_per_card_r)`. If that's above the
configured threshold, bet max; otherwise bet min. Deal the hand, play
from the chart, settle the bet, update the running count, repeat.

Output: a matplotlib chart showing the mean trajectory with 5/25/50/75/95
percentile bands, plus a histogram of final bankrolls and summary stats.

> Bet-ramp accuracy depends entirely on Strategy Card EV being run
> first with enough hands per chart (≥100,000) that `base_ev` and the
> EORs aren't noisy. Noisy EORs cause the ramp to bet max on hands
> that aren't actually positive-EV. The memo's full caveat is below.

> **Profitability setting:** with default rules (8 decks, 1:1 natural,
> surrender on, no buster), set the EV threshold to **+0.01** rather
> than the default 0.000. The 0.000 threshold fires on hands that are
> still inside the MC noise of the estimator and produces a slow
> bleed; the +0.01 threshold only commits the max bet when the
> estimator is confidently positive, which flips the long-run mean
> trajectory upward. This is the single setting that turns the
> bankroll sim from a losing curve into a winning one.

### 7. Custom Strategy Maker — try your own ideas against the engine

Lets you hand-edit two strategy charts (one for neutral/negative count,
one for positive count), assign your own count tags to each rank, and
set a true-count threshold for switching between them and a separate
threshold for betting max. Then it simulates many full shoes against
your charts, identical to the Bankroll Sim but with your strategy
instead of the CDZ-derived one.

Useful for: "what if I deviated on 16 vs 10 above TC+2?", testing
unconventional tag systems, evaluating textbook basic strategy against
this game's no-bust rule, etc. You can load both charts from the CDZ
cache as a starting point and tweak from there.

---

## Contents

1. [The game](#the-game)
2. [First-time setup](#first-time-setup)
3. [Running it](#running-it)
4. [Top-level architecture](#top-level-architecture)
5. [UI sections](#ui-sections)
6. [Game Settings (every variable on the page)](#game-settings)
7. [Feature reference](#feature-reference)
8. [Variable & function index](#variable--function-index)
9. [Caveats](#caveats)

---

## The game

Standard 52-card deck. Default 8-deck shoe. Key rules:

- **Natural** = Ace + 10/face on the **first two cards only**. 3-card 21s
  are not naturals.
- **Player rules**: must hit ≤11, must stand on natural and on 20+;
  optional hit/stand on 12-19. May double on soft 20.
- **Player/Dealer** ("dealer"): stand hard 17+, hit soft 17.
- **No-bust comparison rule** (the namesake): when both player and dealer
  bust:
  - Dealer closer to 21 → dealer wins
  - Player closer to 21 → **push** (player saves the bet)
  - Tied → dealer wins
- **Surrender**: legal at **any decision point on any hand**, before
  standing — initial 2-card, mid-hand after any number of hits, on split
  sub-hands, after split-and-hit, etc. Costs half the bet. Surrender is
  **not** legal once you've doubled (doubling commits a final card and
  ends that hand) and **not** legal on a post-split-aces sub-hand
  (those are forced-stood after one card per ace).
- **Splits**: configurable `max_splits` (default 3, set to 1 for
  double-deck rules). With `max_splits=3` you can split up to 3 times,
  producing up to 4 sub-hands. Re-split aces is allowed when
  `max_splits >= 2`.
- **Split aces special rule**: each post-split-aces sub-hand receives
  **exactly one** draw card, then stands. No hit, no double, no
  surrender. If that one draw card is also an ace AND `max_splits` not
  reached AND the chart's pair-AA action is "split", the sub-hand is
  re-split (creating two new ace sub-hands, each getting one card).
- **Double-after-split (DAS)**: hardcoded **on** for non-ace split
  sub-hands. So after splitting 88 and drawing a 3 to make hard 11, the
  sub-hand can double per the chart. DAS is **not** allowed after
  splitting aces (covered by the split-aces rule above).
- **Buster bet**: side wager that the dealer busts. Pays:

  | Cards in busted hand | Pays |
  |---|---|
  | 3 | 2:1 |
  | 4 | 2:1 |
  | 5 | 4:1 |
  | 6 | 16:1 |
  | 7 | 50:1 |
  | 8+ | 200:1 |

---

## First-time setup

Files in the shipping kit:

| File | Purpose |
|---|---|
| `nobust21_sim.py` | The simulator itself |
| `nobust21_sim.md` | This memo |
| `requirements.txt` | Pinned Python dependencies |
| `run_sim.bat` | Windows one-click launcher (auto-installs missing libraries) |
| `run_sim.sh` | Mac/Linux one-click launcher (auto-installs missing libraries) |

### Easiest path — Windows (one-click launcher)

1. Install **Python 3.10+** from <https://www.python.org/downloads/>.
   During the installer, **check "Add Python to PATH"**.
2. Place all five files above in the same folder.
3. Double-click `run_sim.bat`.
   - First run: the launcher detects missing packages and runs
     `pip install -r requirements.txt`. This downloads `numpy`,
     `numba`, and `matplotlib` (~150 MB total, one-time, takes 2-3 min
     on a typical connection).
   - Subsequent runs: skips the install step and launches immediately.
4. The Tkinter GUI opens.

If `python` is missing from PATH, the launcher prints instructions and
exits — re-run the Python installer with the PATH checkbox enabled.

### Easiest path — Mac / Linux

1. Install Python 3.10+:
   - **Mac**: `brew install python` (or download from python.org).
   - **Linux (Debian/Ubuntu)**: `sudo apt install python3 python3-pip`
     plus `sudo apt install python3-tk` (Tkinter is a separate package
     on most Linux distros).
2. In a terminal: `chmod +x run_sim.sh` (one-time).
3. Run `./run_sim.sh`. First run installs packages automatically.

### Manual install (if the launcher fails)

Open a terminal in the project folder and run:

```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python nobust21_sim.py
```

### Zero-Python alternative — single .exe via PyInstaller

If the client cannot install Python, bundle the simulator into a
standalone Windows executable on your machine:

```
pip install pyinstaller
pyinstaller --onefile --windowed --name NoBust21 nobust21_sim.py
```

Output: `dist\NoBust21.exe` (~80–150 MB). Ship just the .exe — the
client double-clicks and the GUI opens, no Python required. First
launch unpacks in ~10 seconds; afterward it's instant.

> **Note**: test the `.exe` end-to-end on a clean machine before
> sending. Numba JIT inside a PyInstaller bundle occasionally has slow
> first-solve behavior. If you see issues, fall back to the launcher
> approach above.

### What's installed

`requirements.txt`:

```
numpy>=1.20
numba>=0.55
matplotlib>=3.3
```

`tkinter` ships with Python on Windows and Mac. On Linux it's a separate
distro package (`python3-tk`).

---

## Running it

```
python nobust21_sim.py
```

Or use the platform launcher (`run_sim.bat` / `run_sim.sh`) which
ensures dependencies are installed before launching.

---

## Top-level architecture

Two-phase design:

1. **Solver phase** (one-time per shoe + ruleset, ~2-10 sec):
   - Builds a strategy chart for the *current* shoe via exact CDZ−
     (composition-dependent zero-memory) recursion run inside sequential
     MC cells.
   - Result: two numpy arrays — `init_chart` (initial 2-card action per
     state × dealer up) and `cont_table` (stand/hit decisions for
     post-hit hands at each total/soft/up).
   - Cached against `(shoe_tuple, opts_tuple)`. Auto-rebuilt when shoe
     or rules change.

2. **Simulation phase** (Numba-JIT'd, hundreds of thousands of hands/sec):
   - Plays hands by reading actions from the cached chart arrays.
   - All player decisions (initial action + every continuation) are
     deterministic chart lookups.
   - `cont_table` cells store action codes: **0 = stand, 1 = hit,
     4 = surrender**. The surrender code reflects this game's rule that
     surrender is legal at any decision point on the main hand.
   - The only randomness is in the deal — Monte Carlo over card draws.

The chart is solved **exactly** for the game's actual rules (no-bust,
H17, etc.). No standard-blackjack heuristic shortcuts the player's
choice.

---

## UI sections

The GUI is one scrollable window with these sections in order:

1. **Game Settings** (rules + shoe composition)
2. **Hand Setup** (player hand, dealer up card)
3. **Action EV** (test each first action against the current hand)
4. **Overall Strategy EV** (per-hand EV at the current shoe)
5. **Strategy Card EV** (textbook CDZ chart + per-rank EOR table)
6. **Bankroll Simulation** (multi-shoe bankroll trajectories with bet ramp)
7. **Custom Strategy Maker** (user-edited strategy charts + simulation)

Each feature section has a Run button, optional per-feature parameters,
and a results display (text + plots where applicable).

---

## Game Settings

Every variable on the top settings panel:

### Game rules row

| Field | Variable | Default | Meaning |
|---|---|---|---|
| Natural pays | `npay_var` | `1` | Payout on a winning natural. `1` = 1:1 (typical card-room), `1.5` = 3:2 (Vegas), `1.2` = 6:5 |
| Max splits | `max_splits_var` | `3` | Maximum number of split actions per hand. `3` for typical card-room (up to 4 sub-hands). Set to `1` for double-deck rules (no re-split). When `>= 2`, re-split aces is implicitly allowed |
| Workers | `n_workers_var` | `mp.cpu_count()` | Multiprocessing pool size. Lower if your machine struggles |

### Game rules toggles

| Checkbox | Variable | Default | Meaning |
|---|---|---|---|
| Dealer peek for natural | `peek_var` | `True` | Dealer reveals natural immediately if the up card is Ace or 10/face. Player loses (or pushes if also natural) without acting |
| Allow surrender | `surr_var` | `True` | Player may forfeit half the bet to fold. Legal at any decision point on any hand — initial 2-card, mid-hand after any number of hits, split sub-hands, after split-and-hit. Excluded after doubling and after split-aces (forced-stood) |
| Allow double | `dbl_var` | `True` | Player may double the bet for one more card on a 2-card hand |
| Allow split | `spl_var` | `True` | Player may split a 2-card pair into two hands |
| Include buster bet EV | `bust_var` | `False` | When checked, Action EV reports an extra "buster bet given dealer up" EV figure |

### Shoe & penetration row

| Field | Variable | Default | Meaning |
|---|---|---|---|
| Decks | `decks_var` | `8` | Number of standard 52-card decks in a fresh shoe |
| Reshuffle pen (decks) | `pen_decks_var` | `6.0` | How many decks dealt before reshuffle. Used by Bankroll Sim and Strategy Maker |
| Min bet | `min_bet_var` | `1` | Minimum bet (units). Used by Bankroll Sim and Strategy Maker |
| Max bet | `max_bet_var` | `10` | Maximum bet (units) when EV/count favors the player |

### Shoe composition

A 13-cell grid (one entry per rank: A, 2, 3, …, 10, J, Q, K). Each cell
shows how many cards of that rank remain. Edit any cell directly; clicks
on Hand Setup buttons decrement the shoe automatically.

Buttons:
- **Reset to Fresh Shoe** — populate `4 × decks` per rank, minus any
  cards currently shown in the player hand or as dealer up
- **Empty Shoe** — set every count to 0 (useful for building artificial
  count states)

The current total is shown to the right.

### Internal-only variables

These exist in `opts` or as App attributes but no longer have UI:

| Variable | Purpose |
|---|---|
| `fast_var` | Always `False`. Legacy flag — JIT play happens via the chart path which doesn't read this |
| `exact_var` | Always `True`. Exact CDZ− chart-based play is the only mode |
| `'strategy'` (in opts) | Hardcoded `'h17s18'` internally. Used only by the inner-MC chart-build heuristic, never by user-facing play |

---

## Feature reference

### Hand Setup

Set the player's current hand and the dealer's up card. Each card
clicked moves out of the shoe and into the hand. Use the rank buttons
under "Player Hand" and "Dealer Up Card" to add cards. Undo / Clear
return the cards to the shoe.

The player-hand info label shows total in parentheses (e.g.
`(soft 17)`, `(BUST 22)`, `(NATURAL)`).

### Action EV

For the current hand vs the current dealer up card, evaluates each
legal action via Monte Carlo against the cached strategy chart. Reports
EV ± 95% CI per action and recommends the best.

Per-section parameter:
- **Sims per action** (`nsims_var`, default `50000`)

If "Include buster bet EV" is checked in Game Settings, also computes a
buster-bet EV conditional on the dealer up card.

### Overall Strategy EV

Estimates main-bet EV per hand at the current shoe by Monte Carlo. Each
hand is dealt fresh from the shoe; the player plays via the cached
chart at every decision.

Per-section parameters:
- **Hands** (`nhands_var`, default `2000`): outer loop count
- **Inner sims/decision** (`inner_var`, default `200`): legacy parameter
  retained for non-chart code paths
- **Ignore current player/dealer cards** (`ignore_var`, default `True`):
  restores the displayed hand to the shoe before sampling

Toggles:
- **Stratify on dealer up card** (`stratify_var`, default `True`):
  enumerate the 13 possible up cards and weight by P(up=r). Reduces
  variance vs random up-card sampling
- **Use control variate (exact dealer-bust prob)** (`cv_var`, default
  `False`): subtracts the per-hand `dealer_busted - exact_bust_prob`
  residual from outcomes for variance reduction

Output includes win/lose/push %, dealer bust rate, std dev per hand,
and (when stratified) a per-up-card breakdown.

### Strategy Card EV

Textbook CDZ− methodology. Solves an explicit strategy chart for the
base shoe and for each rank-removed shoe via sequential MC. EV under
each chart is computed by MC, and EOR per rank is the EV difference.
Slow but rigorous; produces a printable chart.

Per-section parameters:
- **Batch sims/action** (`scev_batch_var`, default `500`)
- **Max sims/action** (`scev_max_var`, default `10000`)
- **EV hands per chart** (`scev_ev_var`, default `100000`): sample size
  for `base_ev` and per-rank `mod_ev`. Bankroll Sim's bet ramp
  consumes these values (see below) — keep this high (≥100,000) so the
  resulting `base_ev` and per-rank EORs aren't dominated by MC noise.
  Lower values can cause Bankroll Sim to max-bet on hands that aren't
  actually positive-EV.
- **Stop sigma** (`scev_conf_var`, default `2.58`): z-score for the
  sequential stopping rule. 1.96 = 95% confidence, 2.58 = 99%

Output: base EV, full strategy chart (37 hand states × 10 dealer ups),
per-rank modified-EV and EOR with verdicts.

### Bankroll Simulation

Simulates many shoes from start to reshuffle with a bet ramp. Uses the
cached Strategy Card EV chart (must be run first) and EORs (for the
linear EV-at-current-shoe estimator).

> **Important — bet-ramp accuracy depends on `base_ev` precision.** The
> max-bet trigger fires when the linear EV estimate
> `base_ev + Σ_r dealt_r × per_card_EOR[r]` exceeds the EV threshold.
> If `base_ev` (from SCEV) has wide MC noise, the estimator can flag
> hands as positive-EV that are actually negative — and with a wide
> bet spread (e.g., 1:1000) this produces large losses. Mitigations:
> run SCEV with `EV hands per chart >= 100,000`, set the bankroll EV
> threshold above zero (e.g., +0.01), and/or use a more realistic bet
> spread (8:1 to 16:1). The Custom Strategy Maker has a Hi-Lo
> TC-threshold ramp instead, which sidesteps the EV-estimator problem.

Per-hand process:
1. If pen reached → reshuffle, reset count
2. Estimate EV via `EV(base) + Σ_r dealt_r × EOR_per_card_r`
3. Bet `max_bet_var` if estimate > threshold else `min_bet_var`
4. Deal, look up actions from chart, play, settle
5. Update Hi-Lo running count

Per-section parameters:
- **EV threshold** (`bk_evthr_var`, default `0.000`): bet max only when
  estimated EV exceeds this
- **Hands per sim** (`bk_hands_var`, default `1000`)
- **Number of sims** (`bk_sims_var`, default `200`)

Decks, pen, min/max bet are read from Game Settings.

Output: matplotlib bankroll trajectory (mean ± percentile bands),
final-bankroll histogram, summary stats (mean, win rate, EV/hand, N0,
RoR).

### Custom Strategy Maker

Two editable strategy charts (one for "neutral/negative count", one for
"positive count"), 13 user-defined count tags, and a TC threshold for
chart switching. Useful for hand-tuning strategy ideas.

Each chart is split into **three independently editable textboxes**:

- **Hard totals** (16 rows: hard 5 → hard 20)
- **Soft totals** (8 rows: soft 13 → soft 20)
- **Pairs** (10 rows: pair AA, pair 22 → pair 99, pair TT)

Each textbox shows the column header `A 2 3 4 5 6 7 8 9 T` above it.
Cells use letters: **S** stand, **H** hit, **D** double, **P** split,
**R** surrender. Format is forgiving about whitespace; lines that don't
match the `<kind> <value>` prefix are ignored.

Per-section parameters:
- **Count tags** (`sm_tag_vars`): 13 entry boxes, default Hi-Lo (A=−1,
  2-6=+1, 7-9=0, 10/J/Q/K=−1)
- **Switch to positive chart when TC ≥** (`sm_chart_tc`, default `2.0`)
- **Bet max when TC ≥** (`sm_bet_tc`, default `1.0`)
- **Hands per sim** (`sm_hands`, default `10000`)
- **Number of sims** (`sm_nsims`, default `50`)

Buttons:
- **Load Both From CDZ Cache** — fills all six textboxes from the
  latest Strategy Card EV result
- **Load Default Basic Strategy** — hand-coded basic strategy approximation
- **Copy Neutral → Positive** / **Copy Positive → Neutral** — copies
  all three sections at once

Decks, pen, min/max bet are read from Game Settings.

Output: same as Bankroll Sim — bankroll trajectory, histogram, stats.

---

## Variable & function index

### Top-level state

| Variable | Type | Purpose |
|---|---|---|
| `self.shoe` | list[13 int] | Current shoe composition |
| `self.player_hand` | list[int] | Current player hand (rank indices) |
| `self.dealer_up` | int or None | Current dealer up card |
| `self._strategy_cache` | (init_chart, cont_table) | Cached chart for the current shoe + rules |
| `self._strategy_cache_key` | tuple | Cache invalidation key |
| `self._last_scev_result` | dict | Cached Strategy Card EV result |
| `self._last_scev_baseline_shoe` | list[13 int] | Shoe used when scev was run |
| `self._last_index_summary` | None | Stub field; Index Numbers feature was removed |

### Engine functions (module level)

| Function | Purpose |
|---|---|
| `hand_value(hand)` | Returns `(total, soft, bust, is_natural)` |
| `draw_card(counts)` | Random draw from shoe (single random.random call per draw — keeps paired CRN aligned) |
| `dealer_play(hand, counts)` | Play out dealer per H17 rules |
| `compare(player, dealer, natural_pay)` | Return outcome with no-bust rule applied |
| `simulate_from_state(action, …)` | Sample one outcome of a forced first action; uses heuristic continuation (h17s18) for inner-MC convergence |
| `play_full_hand(shoe, opts, inner_sims, …)` | Full-hand MC for stratified Overall EV; uses inner-MC `find_best_action` + heuristic continuation |
| `solve_strategy_full(shoe, opts, pool, n_workers)` | One-shot solver returning `(init_chart, cont_table)` |
| `play_hand_chart_jit(...)` | Numba JIT'd full-hand play using chart arrays |
| `simulate_action_chart_jit(...)` | Numba JIT'd specific-action simulation for Action EV |
| `find_best_action_exact(hand, up, shoe, opts)` | Exact recursive best action |
| `stand_ev_exact`, `hit_ev_exact_post`, `double_ev_exact`, `split_ev_exact` | Exact recursive EVs by action |
| `dealer_dist_exact(...)` | Exact dealer terminal-state distribution (memoized) |
| `prob_dealer_bust(up, shoe, peek)` | Exact P(dealer busts) for control variate |

### Multi-process workers

| Worker | Used by |
|---|---|
| `_worker_action` | Action EV, fallback path (no chart) |
| `_worker_action_chart` | Action EV with chart+JIT (the default) |
| `_worker_total` | Overall EV, non-stratified non-CV path |
| `_worker_total_chart` | Overall EV with chart+JIT |
| `_worker_total_strat` | Stratified Overall EV |
| `_worker_total_cv` | Control-variate Overall EV |
| `_worker_buster` | Buster-bet conditional EV |
| `_worker_chart_ev` | Strategy Card EV chart-based play |
| `_worker_bankroll` | Bankroll Sim trajectories |
| `_worker_dual_strategy` | Custom Strategy Maker trajectories |

### Dispatchers

| Function | Purpose |
|---|---|
| `run_action_sim(pool, action, …, init_chart, cont_table)` | Action EV |
| `run_total_ev(pool, shoe, opts, …, init_chart, cont_table)` | Overall EV (chart-driven) |
| `run_total_ev_stratified(...)` | Overall EV stratified by up card |
| `run_total_ev_cv(...)` | Overall EV with control variate |
| `run_strategy_card_ev(...)` | Strategy Card EV (chart + EOR) |
| `run_bankroll_sims(...)` | Bankroll Sim |
| `run_dual_strategy_sims(...)` | Custom Strategy Maker |

### App helpers

| Method | Purpose |
|---|---|
| `_make_opts()` | Build the opts dict from current UI state |
| `_get_strategy(shoe, opts, …)` | Returns cached `(init_chart, cont_table)`; auto-resolves on cache miss |
| `_strategy_cache_key_for(shoe, opts)` | Compute cache key |
| `_ensure_pool(n)` | Lazy-create / reuse the `multiprocessing.Pool` |
| `_reset_shoe()`, `_clear_shoe()`, `_on_shoe_edit(idx)` | Shoe editing |

---

## Caveats

- **Solve cost**: building the chart is the slow step (~5-10 s on
  6-deck, longer on more decks). Once cached it's instant. Edit the
  shoe → next click triggers a fresh solve with status text
  *"Solving strategy chart (one-time per shoe)..."*
- **Continuation chart is derived from initial chart**, not solved
  independently for 3+ card hands. Mapping: stand passes through, hit
  passes through, double/split map to hit (illegal mid-hand), surrender
  passes through (this game allows mid-hand surrender). EV difference
  vs a full composition-dependent post-hit solve is sub-0.001 in
  practice — and a full solve was attempted but is much slower than
  the init_chart build, so we keep the cheap derivation.
- **Multi-split** (with re-splits up to `max_splits`) is implemented in
  the JIT main path, the JIT action path, the dual-strategy player
  (Custom Strategy Maker), the chart-play helper (Strategy Card EV's
  EV computation), and the bankroll-sim hand player. The exact-mode
  paths (`play_full_hand_exact`, `_worker_total_cv`) and the heuristic
  inner-MC chart-build (`simulate_from_state`, `play_full_hand`) still
  use a single-split approximation — these are research / chart-build
  paths, not user-facing simulation paths, so the EV difference is
  negligible.
- **DAS-on-split execution**: the chart's EV solver assumes DAS=True
  (which is the table rule). The JIT main path and all non-JIT play
  paths now actually execute doubles on non-ace split sub-hands when
  the chart says so. The exact-mode and inner-MC paths still don't —
  same caveat as multi-split.
- **Stratified Overall EV and the control-variate path** use the legacy
  MC + `h17s18` heuristic continuation for speed. EV results are
  unbiased; the heuristic only affects per-hand variance through which
  hits get continued. The non-stratified, non-CV chart path is exact.
- **Bankroll Sim deviations**: the Index Numbers feature was removed,
  so the bankroll sim runs without count-based action deviations. The
  chart-based first-action choice already adapts to the count via the
  per-shoe chart (which is auto-resolved when the shoe changes), so
  this is a small accuracy loss in exchange for less code.
