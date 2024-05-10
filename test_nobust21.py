#!/usr/bin/env python3
"""
Comprehensive test suite for nobust21_sim.py.

50+ test cases covering:
  - hand_value (hard/soft/bust/natural)
  - compare (incl. the No-Bust dual-bust rule)
  - dealer_play (H17)
  - JIT vs Python parity
  - get_valid_actions
  - buster payouts
  - simulate_from_state (stand/hit/double/split/surrender)
  - End-to-end EV: stand-on-everything, mimic-the-dealer, chart play
  - Theoretical sanity bounds for player EV

The "unbeatable" report from the user is what we're trying to root-cause:
we run multiple independent sanity checks against the rule book to find
where (and in which direction) the engine drifts.
"""
import math
import random
import sys
import numpy as np

import nobust21_sim as sim

# ---------- tiny test harness ---------------------------------------------

_PASS, _FAIL = [], []


def _ok(name):
    _PASS.append(name)
    print(f"  PASS  {name}")


def _bad(name, msg):
    _FAIL.append((name, msg))
    print(f"  FAIL  {name}: {msg}")


def check(name, cond, msg=""):
    if cond:
        _ok(name)
    else:
        _bad(name, msg or "assertion failed")


def check_close(name, got, want, tol=1e-9):
    if abs(got - want) <= tol:
        _ok(name)
    else:
        _bad(name, f"got {got!r}, want {want!r} (tol {tol})")


def section(title):
    print(f"\n=== {title} ===")


# ---------- helpers --------------------------------------------------------

def hv(hand):
    """hand_value wrapper that takes ranks 0..12."""
    return sim.hand_value(hand)


def fresh_shoe(decks=8):
    return [4 * decks] * 13


DEFAULT_OPTS = dict(
    peek=True, natural_pay=1.0, strategy='h17s18',
    allow_double=True, allow_split=True, allow_surrender=True,
    max_splits=3,
)


# ==========================================================================
# 1. hand_value: hard / soft / bust / natural
# ==========================================================================
section("hand_value")

# Card index reminder: 0=A, 1..8=2..9, 9..12=10/J/Q/K (all value 10).

# 1
check_close("hv hard 5 (2+3)", hv([1, 2])[0], 5)
# 2
check_close("hv hard 20 (10+T)", hv([9, 10])[0], 20)
# 3 - soft 17 (A+6)
t, s, b, n = hv([0, 5])
check("hv soft 17 total", t == 17 and s and not b and not n)
# 4 - hard 17 after busting soft (A+6+10)
t, s, b, n = hv([0, 5, 9])
check("hv A+6+T => hard 17 not soft", t == 17 and not s and not b)
# 5 - bust 22 (10+10+2)
t, s, b, n = hv([9, 10, 1])
check("hv 10+T+2 bust 22", t == 22 and b)
# 6 - natural Ace+J
t, s, b, n = hv([0, 10])
check("hv natural A+J", t == 21 and s and n and not b)
# 7 - 3-card 21 is NOT natural
t, s, b, n = hv([0, 4, 8])  # A+5+9 = 15 soft? 1+5+9=15, +10 = 25 -> hard 15. Try 7+4+0 -> 7+4+1=12 +10=22 bust; need 21 with 3 cards: 0,5,4 = 1+6+5=12+10=22 bust; try 7,8,5 = 8+9+5=22 bust; try 7,7,6 = 8+8+6=22 bust. 3+10+8 = 4+10+8 -> wait ranks vs vals. Use [9,4,0] = 10+5+1=16 +10=hard 16? 16+10=26 too big so total=16, ace forces hard. Hmm. Use ranks [9,3,7] = 10+4+8 = 22 bust. Easy: [1,2,9]=2+3+10=15 not 21. Try [4,5,9]=5+6+10=21 hard. yes!
# Use 5+6+T = ranks [4,5,9]:
t, s, b, n = hv([4, 5, 9])
check("hv 3-card 21 not natural", t == 21 and not s and not n and not b)
# 8 - pair AA hand_value = soft 12
t, s, b, n = hv([0, 0])
check("hv pair AA soft 12", t == 12 and s and not b and not n)
# 9 - two aces + nine = soft 21 (two aces, one counted as 11)
t, s, b, n = hv([0, 0, 8])
check("hv A+A+9 = soft 21", t == 21 and s and not b)
# 10 - bust by huge margin
t, s, b, n = hv([9, 10, 11, 1])  # 10+10+10+2 = 32
check("hv quadruple bust 32", t == 32 and b)


# ==========================================================================
# 2. compare: standard outcomes
# ==========================================================================
section("compare: standard outcomes")

# 11 - both 20, push
check_close("compare push 20=20", sim.compare([9, 10], [11, 12], 1.0), 0.0)
# 12 - player 20 > dealer 18
check_close("compare win 20>18", sim.compare([9, 10], [9, 7], 1.0), 1.0)
# 13 - player 18 < dealer 20
check_close("compare lose 18<20", sim.compare([9, 7], [9, 10], 1.0), -1.0)
# 14 - player bust, dealer stands
check_close("compare player bust, dealer stand", sim.compare([9, 10, 1], [9, 10], 1.0), -1.0)
# 15 - player stands, dealer busts
check_close("compare player stand, dealer bust", sim.compare([9, 10], [9, 10, 1], 1.0), 1.0)
# 16 - natural vs no-natural pays natural_pay
check_close("compare natural pays 1.0", sim.compare([0, 9], [9, 7], 1.0), 1.0)
check_close("compare natural pays 1.5", sim.compare([0, 9], [9, 7], 1.5), 1.5)
# 17 - both natural is push
check_close("compare nat vs nat = push", sim.compare([0, 9], [0, 10], 1.0), 0.0)
# 18 - dealer natural beats player 21 (3-card)
check_close("compare 3-card 21 vs dealer nat = loss", sim.compare([4, 5, 9], [0, 9], 1.0), -1.0)


# ==========================================================================
# 3. compare: NO-BUST RULE (the namesake)
# ==========================================================================
section("compare: no-bust rule (both bust)")

# Both bust: dealer closer to 21 (i.e. dealer's bust total is LOWER) -> dealer wins.
#            player closer (player's bust total LOWER) -> push.
#            tied bust totals -> dealer wins.
# Note: hv([9,10,3]) = 10+10+4 = 24, hv([9,10,4]) = 10+10+5 = 25, hv([9,10,1]) = 22.

# 19 - P25 vs D24 -> dealer closer -> dealer wins
check_close("both-bust P25 vs D24 -> dealer wins",
            sim.compare([9, 10, 4], [9, 10, 3], 1.0), -1.0)
# 20 - P24 vs D25 -> player closer -> push
check_close("both-bust P24 vs D25 -> push",
            sim.compare([9, 10, 3], [9, 10, 4], 1.0), 0.0)
# 21 - tied bust 24 vs 24 -> dealer wins
check_close("both-bust tied 24 vs 24 -> dealer wins",
            sim.compare([9, 10, 3], [9, 10, 3], 1.0), -1.0)
# 22 - P22 vs D32 (10+10+10+2) -> player closer -> push
check_close("both-bust P22 vs D32 -> push",
            sim.compare([9, 10, 1], [9, 10, 11, 1], 1.0), 0.0)
# 23 - P32 vs D22 -> dealer closer -> dealer wins
check_close("both-bust P32 vs D22 -> dealer wins",
            sim.compare([9, 10, 11, 1], [9, 10, 1], 1.0), -1.0)


# ==========================================================================
# 4. JIT parity for hand_value
# ==========================================================================
section("JIT parity: hand_value")

def jit_hv(hand):
    arr = np.zeros(12, dtype=np.int8)
    for i, c in enumerate(hand):
        arr[i] = c
    return sim.hand_value_jit(arr, len(hand))


# 24 - random hands
random.seed(42)
parity_fail = []
for _ in range(50):
    n_cards = random.randint(1, 6)
    h = [random.randint(0, 12) for _ in range(n_cards)]
    py = sim.hand_value(h)
    jt = jit_hv(h)
    # Compare element-by-element (booleans from jit may differ slightly in type)
    if (py[0] != jt[0] or bool(py[1]) != bool(jt[1])
            or bool(py[2]) != bool(jt[2]) or bool(py[3]) != bool(jt[3])):
        parity_fail.append((h, py, jt))
check("JIT vs Python hand_value parity x50 random",
      not parity_fail,
      f"diverged on: {parity_fail[:3]}")


# ==========================================================================
# 5. JIT parity for compare
# ==========================================================================
section("JIT parity: compare")

# 25 - JIT compare on the no-bust both-bust case
def jit_compare(p, d, pay=1.0):
    pt, ps, pb, pn = jit_hv(p)
    dt, ds, db, dn = jit_hv(d)
    return sim.compare_jit(pt, pb, pn, dt, db, dn, pay)


cases = [
    ([9, 10], [9, 7], 1.0, 1.0, "20 vs 17"),
    ([9, 10], [11, 12], 1.0, 0.0, "20 vs 20"),
    # hv([9,10,1])=22, hv([9,10,3])=24 -> player closer -> push (0.0)
    ([9, 10, 1], [9, 10, 3], 1.0, 0.0, "P22 vs D24 both bust -> push"),
    # hv([9,10,3])=24, hv([9,10,4])=25 -> player closer (24<25) -> push (0.0)
    ([9, 10, 3], [9, 10, 4], 1.0, 0.0, "P24 vs D25 both bust -> push"),
    # hv([9,10,4])=25, hv([9,10,3])=24 -> dealer closer -> dealer wins (-1.0)
    ([9, 10, 4], [9, 10, 3], 1.0, -1.0, "P25 vs D24 both bust -> lose"),
    # tied bust 24=24 -> dealer wins
    ([9, 10, 3], [9, 10, 3], 1.0, -1.0, "P24 vs D24 tied bust -> lose"),
    ([0, 9], [9, 7], 1.5, 1.5, "natural pay 1.5"),
    ([0, 9], [0, 10], 1.0, 0.0, "nat vs nat push"),
    ([9, 10, 1], [9, 10], 1.0, -1.0, "player bust dealer 20"),
]
fail = []
for p, d, pay, want, label in cases:
    pyv = sim.compare(p, d, pay)
    jv = jit_compare(p, d, pay)
    if abs(pyv - jv) > 1e-9 or abs(pyv - want) > 1e-9:
        fail.append((label, pyv, jv, want))
check(f"JIT vs Python compare parity ({len(cases)} cases)",
      not fail, f"diverged: {fail}")


# ==========================================================================
# 6. dealer_play: H17 behavior
# ==========================================================================
section("dealer_play (H17)")

def play_dealer(start_hand, forced_draws):
    """Play dealer with a controlled draw queue (instead of random shoe)."""
    hand = list(start_hand)
    queue = list(forced_draws)
    while True:
        t, soft, bust, _ = hv(hand)
        if bust:
            return hand
        if t > 17 or (t == 17 and not soft):
            return hand
        if not queue:
            return hand
        hand.append(queue.pop(0))


# 26 - dealer stands on hard 17
h = play_dealer([9, 6], [0])  # 10+7, doesn't matter what's queued
check("dealer stands hard 17", hv(h)[0] == 17)
# 27 - dealer HITS soft 17 (A+6)
h = play_dealer([0, 5], [4])  # +5 -> A+6+5 = 12 hard? hv: 1+6+5=12, +10=22 bust so total=12 hard
# After +5, hand=[A,6,5]: hv = 1+6+5=12 + 10 too big -> 12 hard. dealer hits again on 12.
# To test the soft-17-hit decision specifically, force a stand-worthy draw:
h = play_dealer([0, 5], [9])  # +10 -> A+6+T = 1+6+10=17, with ace +10 too big -> hard 17
check("dealer hits soft 17 then stands hard 17",
      len(h) == 3 and hv(h)[0] == 17 and not hv(h)[1])
# 28 - dealer stands soft 18
h = play_dealer([0, 6], [9])  # would be A+7+T = 1+7+10=18 -> hard 18 but never drawn since stands soft 18
check("dealer stands soft 18", len(h) == 2 and hv(h)[0] == 18 and hv(h)[1])
# 29 - dealer plays until bust on small cards
h = play_dealer([9, 1], [1, 1, 8])  # 10+2 = 12, +2=14, +2=16, +9 = 25 bust
check("dealer hits to 25 bust", hv(h)[2] and hv(h)[0] == 25)
# 30 - JIT dealer parity
def jit_dealer_play(start_hand, shoe):
    arr = np.zeros(12, dtype=np.int8)
    arr[0] = start_hand[0]; arr[1] = start_hand[1]
    counts = np.array(shoe, dtype=np.int16)
    n = sim.dealer_play_jit(arr, 2, counts)
    return [int(x) for x in arr[:n]]


# Use a deterministic shoe + seed and compare
random.seed(7); np.random.seed(7)
shoe = fresh_shoe(8)
counts_py = list(shoe)
counts_jit = np.array(shoe, dtype=np.int16)
# Pre-seed both RNGs with same state for fair comparison... too brittle.
# Instead: enumerate dealer distributions for [9,5] (10+6 = 16) and assert
# probabilities of bust are close. Bust prob from up=10 hole=6 vs full shoe ~~ 56%.
trials = 20000
bust_py = 0
for _ in range(trials):
    cnt = list(fresh_shoe(8))
    cnt[9] -= 1; cnt[5] -= 1
    h = [9, 5]
    sim.dealer_play(h, cnt)
    if hv(h)[2]: bust_py += 1
bust_jit = 0
for _ in range(trials):
    cnt = np.array(fresh_shoe(8), dtype=np.int16)
    cnt[9] -= 1; cnt[5] -= 1
    arr = np.zeros(12, dtype=np.int8); arr[0]=9; arr[1]=5
    n = sim.dealer_play_jit(arr, 2, cnt)
    pt, _, pb, _ = sim.hand_value_jit(arr, n)
    if pb: bust_jit += 1
rate_py = bust_py / trials; rate_jit = bust_jit / trials
check(f"dealer bust@16 Py vs JIT close ({rate_py:.3f} vs {rate_jit:.3f})",
      abs(rate_py - rate_jit) < 0.03)


# ==========================================================================
# 7. get_valid_actions
# ==========================================================================
section("get_valid_actions")

# 31 - natural: only stand
acts = sim.get_valid_actions([0, 9], DEFAULT_OPTS)
check("valid actions on natural = [stand]", acts == ['stand'])
# 32 - hard 12 vs default opts: stand,hit,double,surrender
acts = set(sim.get_valid_actions([9, 1], DEFAULT_OPTS))
check("valid hard 12: stand+hit+double+surrender",
      acts == {'stand', 'hit', 'double', 'surrender'})
# 33 - pair 8s: stand,hit,double,split,surrender
acts = set(sim.get_valid_actions([7, 7], DEFAULT_OPTS))
check("valid 88: includes split", 'split' in acts and 'surrender' in acts)
# 34 - busted hand: no actions
acts = sim.get_valid_actions([9, 10, 1], DEFAULT_OPTS)
check("valid actions when bust = []", acts == [])
# 35 - surrender disabled in opts
opts = dict(DEFAULT_OPTS, allow_surrender=False)
acts = sim.get_valid_actions([9, 6], opts)
check("surrender absent when disabled", 'surrender' not in acts)


# ==========================================================================
# 8. buster_payout chart
# ==========================================================================
section("buster_payout")

# 36 - payouts by hand size
expected = {3: 2.0, 4: 2.0, 5: 4.0, 6: 16.0, 7: 50.0, 8: 200.0, 9: 200.0}
busted = []
# Construct busted dealer hand of size n
def busted_hand(n):
    # All 2s won't bust until 11 cards. Use a mix that busts cheaply.
    # 8 + 8 = 16, +7 = 23. Three cards bust. For longer, use 2s after.
    if n == 3:
        return [7, 7, 6]   # 8+8+7=23
    if n == 4:
        return [1, 1, 7, 7]  # 2+2+8+8=20, not bust
    # Build: start at 2 cards that won't bust, then a final bust card.
    base = [1] * (n - 1)  # all 2s: total = 2(n-1)
    # need final card so total > 21. value at end = card_val
    # For n=4: base sum 2*3=6, need card > 15... impossible in one card. So:
    # Use this trick: many small cards then a 10 at the end.
    if n == 4:
        return [1, 1, 7, 7]  # 2+2+8+8=20 not bust, bad
    return None


# Direct test of buster_payout_jit:
fail = []
for n, want in [(3, 2.0), (4, 2.0), (5, 4.0), (6, 16.0), (7, 50.0), (8, 200.0), (12, 200.0)]:
    got = sim.buster_payout_jit(n, True)
    if abs(got - want) > 1e-9:
        fail.append((n, got, want))
check("buster_payout_jit busted brackets", not fail, str(fail))
# 37 - non-bust returns -1.0
check_close("buster_payout_jit non-bust = -1", sim.buster_payout_jit(2, False), -1.0)
# 38 - Python _buster_payout on busted 3-card hand
check_close("buster _buster_payout 3-card bust", sim._buster_payout([7, 7, 6]), 2.0)
# 39 - Python _buster_payout on non-bust 3-card hand
check_close("buster _buster_payout 3-card 20", sim._buster_payout([9, 5, 4]), -1.0)


# ==========================================================================
# 9. simulate_from_state: surrender / stand / double behavior
# ==========================================================================
section("simulate_from_state outcomes")

# 40 - surrender always returns -0.5 (no peek hit needed)
random.seed(1)
shoe = fresh_shoe(8)
shoe[9] -= 1  # player has a 10 + Ace
shoe[0] -= 1
s = 0.0
trials = 1000
for _ in range(trials):
    s += sim.simulate_from_state('surrender', [0, 9], 1, shoe, DEFAULT_OPTS)
# When player has A+T, that's a natural -- the simulate function still respects 'surrender'
# but actually: if dealer reveals natural-vs-natural it's push. Otherwise -0.5.
# So surrender from a natural state is weird. Use non-natural hand instead.
shoe = fresh_shoe(8); shoe[8] -= 2  # player 9+9 = 18
s = 0.0
for _ in range(trials):
    s += sim.simulate_from_state('surrender', [8, 8], 5, shoe, DEFAULT_OPTS)
ev = s / trials
check_close(f"surrender EV from 9+9 vs 6 ~= -0.5 (got {ev:.4f})", ev, -0.5, tol=0.001)

# 41 - hard 20 stand vs dealer 6 should be strongly positive (~+0.7)
shoe = fresh_shoe(8); shoe[9] -= 1; shoe[10] -= 1; shoe[5] -= 1
s = 0.0
trials = 8000
for _ in range(trials):
    s += sim.simulate_from_state('stand', [9, 10], 5, shoe, DEFAULT_OPTS)
ev_20v6 = s / trials
check(f"stand hard20 vs 6 ev positive ~+0.7 (got {ev_20v6:.3f})",
      0.55 < ev_20v6 < 0.85)

# 42 - hard 16 stand vs dealer 10 should be strongly negative
shoe = fresh_shoe(8); shoe[5] -= 1; shoe[9] -= 2
s = 0.0
for _ in range(trials):
    s += sim.simulate_from_state('stand', [5, 9], 9, shoe, DEFAULT_OPTS)
ev_16v10 = s / trials
# Standard BJ: -0.54. With no-bust rule, player loss is slightly mitigated when both bust.
check(f"stand hard16 vs T ev negative (got {ev_16v10:.3f})",
      -0.65 < ev_16v10 < -0.40)

# 43 - hard 11 double vs dealer 6 should be quite positive
shoe = fresh_shoe(8); shoe[3] -= 1; shoe[5] -= 1; shoe[5] -= 1
# player hand = [4,6] = 5+7? oops. rank 3 = '4' value 4. rank 5 = '6' value 6. So 4+6=10. Want 11.
shoe = fresh_shoe(8); shoe[2] -= 1; shoe[7] -= 1; shoe[5] -= 1
# rank 2=val 3, rank 7=val 8. 3+8=11. Use [2,7] as player.
s = 0.0
for _ in range(trials):
    s += sim.simulate_from_state('double', [2, 7], 5, shoe, DEFAULT_OPTS)
ev_dbl11v6 = s / trials
check(f"double 11 vs 6 ev positive (got {ev_dbl11v6:.3f})",
      0.4 < ev_dbl11v6 < 1.0)

# 44 - JIT version of stand-20-vs-6 returns same EV (within MC noise)
shoe = fresh_shoe(8); shoe[9] -= 1; shoe[10] -= 1; shoe[5] -= 1
sa = np.array(shoe, dtype=np.int16)
ph = np.zeros(12, dtype=np.int8); ph[0]=9; ph[1]=10
np.random.seed(123)
s = 0.0
trials_jit = 20000
for _ in range(trials_jit):
    s += sim.simulate_from_state_jit(0, ph, 2, 5, sa, True, 1.0, 0, True, True, True)
ev_jit = s / trials_jit
check(f"JIT stand20v6 vs Python ({ev_jit:.3f} vs {ev_20v6:.3f})",
      abs(ev_jit - ev_20v6) < 0.03)


# ==========================================================================
# 10. End-to-end EV: simple fixed strategies
# ==========================================================================
section("end-to-end EV sanity")

# 45 - "always stand" strategy EV should be quite negative (Vegas number is ~-15%)
# We compute by running play_full_hand with a player strategy that always stands.
# play_full_hand doesn't take a strategy arg; instead we go through simulate_from_state('stand')
# averaged over uniform up-card distribution from the shoe.
def ev_always_stand(decks=8, trials=20000, peek=True, npay=1.0):
    opts = dict(DEFAULT_OPTS, peek=peek, natural_pay=npay)
    s = 0.0; valid = 0
    for _ in range(trials):
        shoe = fresh_shoe(decks)
        # draw player 2 cards + dealer up
        ph = []
        for _ in range(2):
            c = sim.draw_card(shoe); ph.append(c)
        d_up = sim.draw_card(shoe)
        r = sim.simulate_from_state('stand', ph, d_up, shoe, opts)
        s += r; valid += 1
    return s / valid


always_stand_ev = ev_always_stand(trials=30000)
# Standard blackjack always-stand is ~-15% (dealer bust ~28% only; player loses other 72%).
# With the no-bust rule this engine is roughly the same since player never busts when standing.
check(f"always-stand EV negative (~ -0.15, got {always_stand_ev:.3f})",
      -0.25 < always_stand_ev < -0.05)

# 46 - "always hit until 17, mimic dealer" strategy EV.
# Per literature this is roughly -5.7% in standard blackjack. With no-bust rule
# the player's busts are sometimes pushes -> EV should be HIGHER than -5.7%
# (less negative).
def ev_mimic(decks=8, trials=20000):
    """Both player and dealer use H17 mimic strategy. Player never doubles/splits/surrenders."""
    opts = dict(DEFAULT_OPTS, strategy='mimic',
                allow_double=False, allow_split=False, allow_surrender=False)
    s = 0.0; valid = 0
    for _ in range(trials):
        shoe = fresh_shoe(decks)
        ph = []
        for _ in range(2):
            c = sim.draw_card(shoe); ph.append(c)
        d_up = sim.draw_card(shoe)
        hole = sim.draw_card(shoe)
        dealer = [d_up, hole]
        # Naturals
        _, _, _, pn = hv(ph)
        _, _, _, dn = hv(dealer)
        if pn and dn:
            valid += 1; continue
        if pn:
            s += 1.0; valid += 1; continue
        if dn:
            s -= 1.0; valid += 1; continue
        # Player plays mimic (stand on hard 17+, hit soft 17)
        sim.player_play(ph, shoe, 'mimic')
        # Dealer plays out
        sim.dealer_play(dealer, shoe)
        s += sim.compare(ph, dealer, 1.0)
        valid += 1
    return s / valid


mimic_ev = ev_mimic(trials=30000)
# With no-bust rule we expect mimic EV better than -5.7%, but still negative.
# Sanity bound: should be roughly in (-0.08, 0.01) i.e. negative or near-zero.
check(f"mimic EV plausible (got {mimic_ev:.3f}, expect ~[-0.08, 0])",
      -0.10 < mimic_ev < 0.02)
# But MOST IMPORTANTLY: it should NOT be POSITIVE meaningfully.
check(f"mimic EV is NOT positive (got {mimic_ev:.4f})",
      mimic_ev < 0.005)

# 47 - "stand-on-19+" only strategy on hard hands. Hits all under-19 to 19 or bust.
# Should still be a losing strategy in this game.
def ev_h19():
    opts = dict(DEFAULT_OPTS,
                allow_double=False, allow_split=False, allow_surrender=False)
    s = 0.0; valid = 0; trials = 30000
    for _ in range(trials):
        shoe = fresh_shoe(8)
        ph = [sim.draw_card(shoe) for _ in range(2)]
        d_up = sim.draw_card(shoe)
        hole = sim.draw_card(shoe)
        dealer = [d_up, hole]
        _, _, _, pn = hv(ph); _, _, _, dn = hv(dealer)
        if pn and dn: valid += 1; continue
        if pn: s += 1.0; valid += 1; continue
        if dn: s -= 1.0; valid += 1; continue
        # player hits until total >=19
        while True:
            t, soft, b, _ = hv(ph)
            if b or t >= 19: break
            c = sim.draw_card(shoe)
            if c < 0: break
            ph.append(c)
        sim.dealer_play(dealer, shoe)
        s += sim.compare(ph, dealer, 1.0)
        valid += 1
    return s / valid


h19_ev = ev_h19()
check(f"stand-on-19 EV not positive (got {h19_ev:.4f})",
      h19_ev < 0.02)


# ==========================================================================
# 11. Chart play end-to-end EV (the user-facing simulation path)
# ==========================================================================
section("chart-based JIT play EV")

# Build the strategy chart for a fresh 8-deck shoe.
# Then run play_hand_chart_jit lots of times and confirm EV is negative.
print("  (building 8-deck chart, may take a moment)...")
import multiprocessing as mp


def build_and_test_chart_ev(decks=8, n_hands=200_000):
    shoe = fresh_shoe(decks)
    opts = dict(DEFAULT_OPTS)
    # Use the lighter solve_strategy_full which doesn't need a pool
    # solve_strategy_full uses solve_strategy_cell internally via MC.
    init_chart, cont_table = sim.solve_strategy_full(shoe, opts, pool=None, n_workers=1)
    shoe_arr = np.array(shoe, dtype=np.int16)
    s = 0.0; valid = 0; bs = 0.0
    np.random.seed(2024)
    for _ in range(n_hands):
        m, b = sim.play_hand_chart_jit(
            shoe_arr, init_chart, cont_table,
            True, 1.0, True, True, True, 3)
        if m == -99.0: continue
        s += m; bs += b; valid += 1
    return s / valid, bs / valid, valid


try:
    chart_ev, bust_ev, vd = build_and_test_chart_ev(n_hands=100_000)
    # SE for 100k hands: std ~~ 1.2 -> SE ~~ 0.004. Six-sigma bound ~ 0.024.
    # If the chart-driven EV is meaningfully POSITIVE that's the bug.
    print(f"  chart EV over {vd} hands: {chart_ev:.4f}, buster EV: {bust_ev:.4f}")
    # 48
    check(f"chart EV is negative-or-near-zero (got {chart_ev:.4f})",
          chart_ev < 0.02,
          "Chart-driven player EV is positive! Game is beatable by the engine's own chart")
    # 49 - buster bet EV should be negative (it's a side bet that always loses long-run).
    # Expected ~ -0.07 to -0.10 in a fresh 8-deck shoe.
    check(f"buster EV negative (got {bust_ev:.4f})",
          bust_ev < 0.0,
          "Buster side bet has positive EV -- payouts likely wrong")
except Exception as e:
    _bad("chart EV build/run", repr(e))


# ==========================================================================
# 12. Cross-check: exact stand_ev vs MC stand_ev
# ==========================================================================
section("exact EV vs MC EV")

# 50 - exact stand on hard 20 vs dealer 6 with fresh shoe should match MC stand_ev
shoe = fresh_shoe(8); shoe[9] -= 1; shoe[10] -= 1; shoe[5] -= 1
exact = sim.stand_ev_exact(20, False, False, 5, tuple(shoe), DEFAULT_OPTS)
print(f"  exact stand20v6 = {exact:.4f}, MC = {ev_20v6:.4f}")
check(f"exact vs MC stand20v6 (d={abs(exact-ev_20v6):.4f})",
      abs(exact - ev_20v6) < 0.02,
      "Exact and MC paths disagree on stand-20-vs-6 EV")

# 51 - exact stand on 16 vs 10
shoe = fresh_shoe(8); shoe[5] -= 1; shoe[9] -= 2
exact_16v10 = sim.stand_ev_exact(16, False, False, 9, tuple(shoe), DEFAULT_OPTS)
print(f"  exact stand16v10 = {exact_16v10:.4f}, MC = {ev_16v10:.4f}")
check(f"exact vs MC stand16v10 (d={abs(exact_16v10-ev_16v10):.4f})",
      abs(exact_16v10 - ev_16v10) < 0.02)

# 52 - exact natural EV: player has natural vs unknown dealer up; with shoe consistent
shoe = fresh_shoe(8); shoe[0] -= 1; shoe[9] -= 1  # player took A and a 10
# EV of natural with peek=True, npay=1.0:
# - If dealer up is A: P(dealer also nat) = remaining T/J/Q/K / remaining shoe
# - If dealer up is T: P(dealer also nat) = remaining A / remaining shoe
# - Else: dealer can't have nat
# Player keeps natural pay (1.0) unless dealer also has natural (push).
# Average dealer-up dist and average outcome:
def exact_natural_ev():
    sh = list(fresh_shoe(8)); sh[0] -= 1; sh[9] -= 1
    total = sum(sh)
    ev = 0.0
    for up in range(13):
        if sh[up] == 0: continue
        p_up = sh[up] / total
        sh2 = list(sh); sh2[up] -= 1
        total2 = sum(sh2)
        # P(dealer natural | up)
        if up == 0:
            p_dn = sum(sh2[i] for i in (9,10,11,12)) / total2
        elif up >= 9:
            p_dn = sh2[0] / total2
        else:
            p_dn = 0.0
        # outcome: dn=push (0), no dn=win pay
        ev += p_up * ((1.0 - p_dn) * 1.0 + p_dn * 0.0)
    return ev


nat_ev = exact_natural_ev()
print(f"  natural EV expected ~ {nat_ev:.4f}")
check("natural EV (1:1 pay) is < 1.0 due to push risk", 0.93 < nat_ev < 0.99)


# ==========================================================================
# 13. Surrender consistency
# ==========================================================================
section("surrender consistency")

# 53 - simulate_from_state('surrender') = -0.5 except when player has natural+dealer natural (=0)
# Check that with peek=True and dealer NOT having natural, surrender returns -0.5.
shoe = fresh_shoe(8); shoe[5] -= 2  # player 6+6 = 12
trials = 5000
s = 0.0
for _ in range(trials):
    s += sim.simulate_from_state('surrender', [5, 5], 5, shoe, DEFAULT_OPTS)
# dealer up is 6: cannot have natural. So all outcomes = -0.5.
ev_sur = s / trials
check_close(f"surrender vs non-A/T up = -0.5 exact (got {ev_sur})", ev_sur, -0.5, tol=1e-9)

# 54 - surrender vs dealer Ace: with peek, some hands lose -1 (dealer turns nat), rest -0.5
shoe = fresh_shoe(8); shoe[0] -= 1; shoe[5] -= 2
trials = 30000
s = 0.0
for _ in range(trials):
    s += sim.simulate_from_state('surrender', [5, 5], 0, shoe, DEFAULT_OPTS)
ev_sur_a = s / trials
# Probability dealer has natural given up=A: 16*8/(? cards). Roughly 16*8 / (416 - 3) = 128/413 ~ 0.310
# EV: 0.69 * -0.5 + 0.31 * -1 = -0.655
p_dn = 16 * 8 / (8 * 52 - 3)  # = 128/413 = 0.3099...
expected = (1 - p_dn) * (-0.5) + p_dn * (-1.0)
check(f"surrender vs A peek (got {ev_sur_a:.4f}, exp {expected:.4f})",
      abs(ev_sur_a - expected) < 0.02)

# 55 - When surrender NOT allowed by opts, get_valid_actions excludes it
opts = dict(DEFAULT_OPTS, allow_surrender=False)
check("get_valid_actions respects allow_surrender=False",
      'surrender' not in sim.get_valid_actions([5, 5], opts))


# ==========================================================================
# 14. Edge: dealer plays out even on player surrender (buster bet integrity)
# ==========================================================================
section("dealer plays out for buster bet")

# 56 - play_full_hand: when player surrenders, dealer still plays so buster pays
# Set up a state with a clear surrender (e.g., 16v10), peek=False, player non-natural
# and ensure b != -99.
shoe = fresh_shoe(8)
opts = dict(DEFAULT_OPTS)
found_surr = False
random.seed(0)
for _ in range(2000):
    sh = list(shoe)
    r = sim.play_full_hand(sh, opts, inner_sims=20, mutate=False)
    if r is None: continue
    m, b = r
    if abs(m - (-0.5)) < 1e-6 and b != -99.0:
        found_surr = True
        break
check("play_full_hand: buster still resolves on surrender", found_surr,
      "Could not find a surrender outcome with valid buster -- might not be running")


# ==========================================================================
# 15. The no-bust rule's actual EV impact
# ==========================================================================
section("no-bust rule impact on dealer bust outcomes")

# 57 - Construct a forced both-bust scenario via MC and verify push fraction matches theory
# When player AND dealer both bust, results should be a mix of -1 and 0, never +1.
# Run "player hits to bust" + "dealer hits to bust" trials.
def both_bust_test():
    trials = 5000
    push_count = 0
    win_count = 0
    loss_count = 0
    valid = 0
    for _ in range(trials):
        shoe = fresh_shoe(8)
        # Force player to bust: keep hitting from 10+10=20? no, can't bust 20 with one card if soft.
        # Build hand from scratch: hit until bust.
        ph = [sim.draw_card(shoe), sim.draw_card(shoe)]
        while True:
            t, _, b, _ = hv(ph)
            if b: break
            if t >= 21: break
            c = sim.draw_card(shoe)
            if c < 0: break
            ph.append(c)
        if not hv(ph)[2]: continue
        d_up = sim.draw_card(shoe)
        hole = sim.draw_card(shoe)
        dh = [d_up, hole]
        # Force dealer to play until bust or stand naturally (H17)
        sim.dealer_play(dh, shoe)
        if not hv(dh)[2]: continue
        # Both busted
        r = sim.compare(ph, dh, 1.0)
        valid += 1
        if r == 0.0: push_count += 1
        elif r > 0: win_count += 1
        else: loss_count += 1
    return push_count, win_count, loss_count, valid


pc, wc, lc, vd = both_bust_test()
print(f"  both-bust outcomes: {pc} push, {wc} win, {lc} loss out of {vd}")
check("both-bust: no wins (rule forbids it)", wc == 0,
      f"Found {wc} wins when both busted, rule says push or loss only")
check("both-bust: push count is positive", pc > 0,
      "No-bust rule should give some pushes when both bust")

# 58 - No-bust rule must FAVOR player vs vanilla blackjack
# (vanilla: player bust always loses; no-bust: sometimes pushes)
# Standard blackjack always-stand EV is ~ -0.15. With no-bust + 1:1 natural,
# always-stand EV should be slightly less negative (player doesn't bust when standing,
# so the rule effect is zero on always-stand). Let's instead test mimic.
# Vanilla mimic ~ -0.057. With no-bust + 1:1 natural, mimic is roughly:
#  mimic_vanilla - (loss_from_3:2_natural) + (gain_from_no_bust)
# 1:1 vs 3:2 costs about 2.3% (P(nat) ~= 4.7%, loss diff = 0.5).
# No-bust gain ~ a few percent.
print(f"  reminder: mimic EV here = {mimic_ev:.4f}, vanilla mimic ~ -0.057")

# ==========================================================================
# 16. EV-estimator linearity (bankroll sim foundation)
# ==========================================================================
section("EV estimator linearity")

# 59 - With baseline_shoe == current_shoe, _estimate_ev_from_shoe should equal base_ev
base_ev_dummy = -0.012
baseline = fresh_shoe(8)
current = list(baseline)
eors = [0.001] * 13
est = sim._estimate_ev_from_shoe(current, baseline, base_ev_dummy, eors)
check_close("EV estimator: identity when no cards dealt", est, base_ev_dummy, tol=1e-12)

# 60 - Removing N cards adjusts by N * eor
current = list(baseline); current[0] -= 5  # 5 aces dealt
est = sim._estimate_ev_from_shoe(current, baseline, 0.0, [0.01] + [0.0]*12)
check_close("EV estimator: linear EOR scaling", est, 5 * 0.01, tol=1e-12)


# ==========================================================================
# Summary
# ==========================================================================
print(f"\n{'='*60}")
print(f"PASSED: {len(_PASS)}    FAILED: {len(_FAIL)}")
print(f"{'='*60}")
if _FAIL:
    print("\nFailures:")
    for name, msg in _FAIL:
        print(f"  - {name}: {msg}")
    sys.exit(1)
else:
    print("All checks passed.")
    sys.exit(0)
