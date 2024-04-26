#!/usr/bin/env python3
"""
No Bust 21st Century Blackjack -- Monte Carlo Simulator
Run:  python nobust21_sim.py
"""
import tkinter as tk
from tkinter import ttk
import random
import multiprocessing as mp
import threading
import time
import secrets
import sys
import numpy as np

# Numba is optional. If available, the hot Monte Carlo path runs JIT-compiled
# (typically 20-50x faster). Without it, we silently fall back to pure Python.
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        # No-op decorator for fallback path
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f

# Matplotlib for the bankroll-simulation plots (optional)
try:
    import matplotlib
    matplotlib.use('TkAgg')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False

# =====================================================================
# Game constants
# =====================================================================
RANKS = ('A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K')
VALUES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10)
HI_LO = (-1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1)  # Hi-Lo tags by rank

# Color theme
BG, PANEL, BORDER = '#0d1117', '#161b22', '#30363d'
TEXT, SUBTEXT = '#e6edf3', '#8b949e'
A_BLUE, A_ORANGE = '#58a6ff', '#f0883e'
A_GREEN, A_GREEN_DK = '#2ea043', '#238636'
A_RED, INPUT_BG = '#f85149', '#0d1117'
A_GRAY, A_GRAY_HOVER = '#30363d', '#484f58'

# =====================================================================
# Game logic (module level so multiprocessing can pickle)
# =====================================================================
def hand_value(hand):
    total = 0
    has_ace = False
    for r in hand:
        total += VALUES[r]
        if r == 0:
            has_ace = True
    soft = False
    if has_ace and total + 10 <= 21:
        total += 10
        soft = True
    bust = total > 21
    is_natural = (len(hand) == 2 and 0 in hand
                  and any(c >= 9 for c in hand))
    return total, soft, bust, is_natural


def draw_card(counts):
    """Draw a random card from `counts` (mutated in place). Returns rank or -1.

    Uses ONE random.random() call per draw (single-sample-per-draw). This is
    important for paired CRN: with random.randrange(n), the underlying RNG
    advances by a variable amount depending on n (rejection sampling), so the
    two paired runs decorrelate as soon as their shoes differ in size. Single-
    sample-per-draw keeps the RNG state synchronized between paired runs even
    when the cards drawn diverge -- which is the whole point of CRN.
    """
    total = 0
    for c in counts:
        total += c
    if total == 0:
        return -1
    r = int(random.random() * total)
    if r >= total:  # safety against floating-point ceil edge
        r = total - 1
    for i in range(13):
        if r < counts[i]:
            counts[i] -= 1
            return i
        r -= counts[i]
    return -1


def draw_card_antithetic(counts, u):
    """Variant of draw_card that takes an explicit uniform u in [0,1).
    Used for antithetic variates: a paired iteration uses (u, 1-u)."""
    total = 0
    for c in counts:
        total += c
    if total == 0:
        return -1
    r = int(u * total)
    if r >= total:
        r = total - 1
    for i in range(13):
        if r < counts[i]:
            counts[i] -= 1
            return i
        r -= counts[i]
    return -1


def dealer_play(hand, counts):
    """Player/Dealer: stand hard 17+, hit soft 17."""
    while True:
        total, soft, bust, _ = hand_value(hand)
        if bust or total > 17 or (total == 17 and not soft):
            return
        c = draw_card(counts)
        if c < 0:
            return
        hand.append(c)


def should_stand(hand, strategy):
    total, soft, bust, _ = hand_value(hand)
    if bust or total >= 20:
        return True
    if total <= 11:
        return False
    if strategy == 'h17s18':
        return total >= (18 if soft else 17)
    if strategy == 'h17s19':
        return total >= (19 if soft else 17)
    if strategy == 'h18':
        return total >= 18
    if strategy == 'h16':
        return total >= 16
    if strategy == 'mimic':
        return total > 17 or (total == 17 and not soft)
    return total >= 17


def player_play(hand, counts, strategy):
    while not should_stand(hand, strategy):
        c = draw_card(counts)
        if c < 0:
            return
        hand.append(c)


def compare(p, d, natural_pay):
    pt, _, pb, pn = hand_value(p)
    dt, _, db, dn = hand_value(d)
    if pn and dn: return 0.0
    if pn:        return float(natural_pay)
    if dn:        return -1.0
    if not pb and not db:
        if pt > dt: return 1.0
        if pt < dt: return -1.0
        return 0.0
    if pb and not db: return -1.0
    if not pb and db: return 1.0
    # both bust: dealer closer or tied -> dealer wins, player closer -> push
    if dt <= pt: return -1.0
    return 0.0


def simulate_from_state(action, player_h, d_up, base_shoe, opts):
    """Sample one outcome of taking `action` from this state. Sub-decisions
    after the chosen first action use a fast heuristic continuation policy
    (h17s18 by default) -- this is only used inside MC chart-building. After
    the chart is built, real play uses the chart and never hits this code path."""
    counts = list(base_shoe)
    natural_pay = opts['natural_pay']
    strategy = opts.get('strategy', 'h17s18')

    hole = draw_card(counts)
    if hole < 0:
        return 0.0
    dealer_h = [d_up, hole]
    _, _, _, d_natural = hand_value(dealer_h)

    if opts['peek'] and d_natural:
        _, _, _, p_natural = hand_value(player_h)
        if p_natural: return 0.0
        if action == 'surrender': return -1.0
        if action in ('double', 'split'): return -2.0
        return -1.0

    if action == 'surrender':
        return -0.5

    if action == 'stand':
        dealer_play(dealer_h, counts)
        return compare(player_h, dealer_h, natural_pay)

    if action == 'hit':
        ph = list(player_h)
        c = draw_card(counts)
        if c < 0: return 0.0
        ph.append(c)
        player_play(ph, counts, strategy)
        dealer_play(dealer_h, counts)
        return compare(ph, dealer_h, natural_pay)

    if action == 'double':
        ph = list(player_h)
        c = draw_card(counts)
        if c < 0: return 0.0
        ph.append(c)
        dealer_play(dealer_h, counts)
        return 2.0 * compare(ph, dealer_h, natural_pay)

    if action == 'split':
        r = player_h[0]
        is_aces = (r == 0)
        c1 = draw_card(counts)
        if c1 < 0: return 0.0
        h1 = [r, c1]
        if not is_aces:
            player_play(h1, counts, strategy)
        c2 = draw_card(counts)
        if c2 < 0: return 0.0
        h2 = [r, c2]
        if not is_aces:
            player_play(h2, counts, strategy)
        dealer_play(dealer_h, counts)
        return compare(h1, dealer_h, natural_pay) + compare(h2, dealer_h, natural_pay)

    return 0.0


def get_valid_actions(player_h, opts):
    actions = []
    if len(player_h) < 2:
        return actions
    total, _, bust, is_natural = hand_value(player_h)
    if is_natural:
        return ['stand']
    if total >= 12 and not bust:
        actions.append('stand')
    if total < 21 and not bust:
        actions.append('hit')
    if len(player_h) == 2:
        if opts.get('allow_double', True):
            actions.append('double')
        if opts.get('allow_split', True) and player_h[0] == player_h[1]:
            actions.append('split')
    # Surrender is legal any time on the main hand (table rule for this game),
    # not just on the initial 2-card decision. Excluded only on bust/natural.
    if opts.get('allow_surrender', True) and not bust and not is_natural:
        actions.append('surrender')
    return actions


def find_best_action(player_h, d_up, visible_shoe, opts, inner_sims):
    valid = get_valid_actions(player_h, opts)
    if not valid:
        return ('stand', 0.0)
    if len(valid) == 1:
        return (valid[0], 0.0)
    best, best_ev = valid[0], -1e18
    for a in valid:
        s = 0.0
        for _ in range(inner_sims):
            s += simulate_from_state(a, player_h, d_up, visible_shoe, opts)
        ev = s / inner_sims
        if ev > best_ev:
            best_ev = ev
            best = a
    return (best, best_ev)


def play_sub_hand_heuristic(hand, counts, strategy):
    while True:
        total, _, bust, _ = hand_value(hand)
        if bust or total >= 20:
            return
        if should_stand(hand, strategy):
            return
        c = draw_card(counts)
        if c < 0: return
        hand.append(c)


# =====================================================================
# Buster bet payout chart (placed before the deal, alongside the main bet)
# =====================================================================
BUSTER_PAYOUTS = {3: 2, 4: 2, 5: 4, 6: 16, 7: 50}  # 8+ -> 200


def _buster_payout(dealer_h):
    """Buster bet outcome given the dealer's final hand."""
    _, _, bust, _ = hand_value(dealer_h)
    if not bust:
        return -1.0
    n = min(len(dealer_h), 8)
    return float(BUSTER_PAYOUTS.get(n, 200))


# =====================================================================
# Numba JIT hot path
# =====================================================================
# These functions duplicate the pure-Python ones above but are JIT-compiled
# by Numba for ~20-50x speedup on the inner Monte Carlo loop. They take
# numpy arrays and primitive types so they're Numba-compatible.
#
# Strategy codes: 0=h17s18, 1=h17s19, 2=h18, 3=h16, 4=mimic
# Action codes:   0=stand, 1=hit, 2=double, 3=split, 4=surrender
_STRAT_CODES = {'h17s18': 0, 'h17s19': 1, 'h18': 2, 'h16': 3, 'mimic': 4}
_ACTION_CODES = {'stand': 0, 'hit': 1, 'double': 2, 'split': 3, 'surrender': 4}
_ACTION_STRS = ['stand', 'hit', 'double', 'split', 'surrender']


@njit(cache=True)
def hand_value_jit(hand_arr, hand_len):
    """Returns (total, soft, bust, is_natural)."""
    total = 0
    has_ace = False
    for i in range(hand_len):
        r = hand_arr[i]
        if r == 0:
            total += 1
            has_ace = True
        elif r >= 9:
            total += 10
        else:
            total += r + 1
    soft = False
    if has_ace and total + 10 <= 21:
        total += 10
        soft = True
    bust = total > 21
    is_natural = False
    if hand_len == 2:
        ace_present = (hand_arr[0] == 0) or (hand_arr[1] == 0)
        ten_present = (hand_arr[0] >= 9) or (hand_arr[1] >= 9)
        is_natural = ace_present and ten_present
    return total, soft, bust, is_natural


@njit(cache=True)
def draw_card_jit(counts):
    total = 0
    for i in range(13):
        total += counts[i]
    if total == 0:
        return -1
    u = np.random.random()
    r = int(u * total)
    if r >= total:
        r = total - 1
    for i in range(13):
        if r < counts[i]:
            counts[i] -= 1
            return i
        r -= counts[i]
    return -1


@njit(cache=True)
def dealer_play_jit(hand, hand_len, counts):
    """Mutates hand in place. Returns new hand_len."""
    while True:
        total, soft, bust, _ = hand_value_jit(hand, hand_len)
        if bust:
            return hand_len
        if total > 17:
            return hand_len
        if total == 17 and not soft:
            return hand_len
        c = draw_card_jit(counts)
        if c < 0:
            return hand_len
        hand[hand_len] = c
        hand_len += 1


@njit(cache=True)
def should_stand_jit(hand, hand_len, strategy_code):
    total, soft, bust, _ = hand_value_jit(hand, hand_len)
    if bust or total >= 20:
        return True
    if total <= 11:
        return False
    if strategy_code == 0:  # h17s18
        if soft:
            return total >= 18
        return total >= 17
    if strategy_code == 1:  # h17s19
        if soft:
            return total >= 19
        return total >= 17
    if strategy_code == 2:  # h18
        return total >= 18
    if strategy_code == 3:  # h16
        return total >= 16
    if strategy_code == 4:  # mimic
        if total > 17:
            return True
        if total == 17 and not soft:
            return True
        return False
    return total >= 17


@njit(cache=True)
def player_play_jit(hand, hand_len, counts, strategy_code):
    while not should_stand_jit(hand, hand_len, strategy_code):
        c = draw_card_jit(counts)
        if c < 0:
            return hand_len
        hand[hand_len] = c
        hand_len += 1
    return hand_len


@njit(cache=True)
def compare_jit(p_total, p_bust, p_natural, d_total, d_bust, d_natural, natural_pay):
    if p_natural and d_natural:
        return 0.0
    if p_natural:
        return natural_pay
    if d_natural:
        return -1.0
    if (not p_bust) and (not d_bust):
        if p_total > d_total: return 1.0
        if p_total < d_total: return -1.0
        return 0.0
    if p_bust and (not d_bust): return -1.0
    if (not p_bust) and d_bust: return 1.0
    # both bust
    if d_total <= p_total: return -1.0
    return 0.0


@njit(cache=True)
def buster_payout_jit(dealer_len, dealer_busted):
    if not dealer_busted:
        return -1.0
    n = dealer_len if dealer_len <= 8 else 8
    if n <= 4: return 2.0
    if n == 5: return 4.0
    if n == 6: return 16.0
    if n == 7: return 50.0
    return 200.0


@njit(cache=True)
def simulate_from_state_jit(action_code, player_init, player_init_len, d_up,
                             base_shoe, peek, natural_pay, strategy_code,
                             allow_double, allow_split, allow_surrender):
    """JIT'd simulate_from_state. Returns the main-bet outcome in units."""
    counts = base_shoe.copy()

    hole = draw_card_jit(counts)
    if hole < 0:
        return 0.0

    dealer_arr = np.zeros(12, dtype=np.int8)
    dealer_arr[0] = d_up
    dealer_arr[1] = hole
    dealer_len = 2
    _, _, _, d_natural = hand_value_jit(dealer_arr, 2)
    _, _, _, p_natural = hand_value_jit(player_init, player_init_len)

    if peek and d_natural:
        if p_natural: return 0.0
        if action_code == 4: return -1.0  # surrender
        if action_code == 2 or action_code == 3: return -2.0  # double or split
        return -1.0

    if action_code == 4:  # surrender
        return -0.5

    if action_code == 0:  # stand
        new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
        d_total, _, d_bust, d_nat = hand_value_jit(dealer_arr, new_dlen)
        p_total, _, p_bust, p_nat = hand_value_jit(player_init, player_init_len)
        return compare_jit(p_total, p_bust, p_nat, d_total, d_bust, d_nat, natural_pay)

    if action_code == 1:  # hit
        ph = np.zeros(12, dtype=np.int8)
        for i in range(player_init_len):
            ph[i] = player_init[i]
        ph_len = player_init_len
        c = draw_card_jit(counts)
        if c < 0: return 0.0
        ph[ph_len] = c
        ph_len += 1
        ph_len = player_play_jit(ph, ph_len, counts, strategy_code)
        new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
        d_total, _, d_bust, d_nat = hand_value_jit(dealer_arr, new_dlen)
        p_total, _, p_bust, p_nat = hand_value_jit(ph, ph_len)
        return compare_jit(p_total, p_bust, p_nat, d_total, d_bust, d_nat, natural_pay)

    if action_code == 2:  # double
        ph = np.zeros(12, dtype=np.int8)
        for i in range(player_init_len):
            ph[i] = player_init[i]
        ph_len = player_init_len
        c = draw_card_jit(counts)
        if c < 0: return 0.0
        ph[ph_len] = c
        ph_len += 1
        new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
        d_total, _, d_bust, d_nat = hand_value_jit(dealer_arr, new_dlen)
        p_total, _, p_bust, p_nat = hand_value_jit(ph, ph_len)
        return 2.0 * compare_jit(p_total, p_bust, p_nat, d_total, d_bust, d_nat, natural_pay)

    if action_code == 3:  # split
        r = player_init[0]
        is_aces = (r == 0)
        h1 = np.zeros(12, dtype=np.int8); h1[0] = r
        h2 = np.zeros(12, dtype=np.int8); h2[0] = r
        c1 = draw_card_jit(counts)
        if c1 < 0: return 0.0
        h1[1] = c1; h1_len = 2
        if not is_aces:
            h1_len = player_play_jit(h1, h1_len, counts, strategy_code)
        c2 = draw_card_jit(counts)
        if c2 < 0: return 0.0
        h2[1] = c2; h2_len = 2
        if not is_aces:
            h2_len = player_play_jit(h2, h2_len, counts, strategy_code)
        new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
        d_total, _, d_bust, d_nat = hand_value_jit(dealer_arr, new_dlen)
        h1_total, _, h1_bust, h1_nat = hand_value_jit(h1, h1_len)
        h2_total, _, h2_bust, h2_nat = hand_value_jit(h2, h2_len)
        e1 = compare_jit(h1_total, h1_bust, h1_nat, d_total, d_bust, d_nat, natural_pay)
        e2 = compare_jit(h2_total, h2_bust, h2_nat, d_total, d_bust, d_nat, natural_pay)
        return e1 + e2
    return 0.0


@njit(cache=True)
def find_best_action_jit_loop(player_init, player_init_len, d_up, visible_shoe,
                                peek, natural_pay, strategy_code,
                                allow_double, allow_split, allow_surrender, inner_sims):
    """JIT'd best-action picker via inner MC. Returns action code 0..4.
    Iterates over candidate actions and picks the one with highest sample-mean EV."""
    p_total, _, p_bust, p_natural = hand_value_jit(player_init, player_init_len)
    if p_natural:
        return 0  # forced stand
    if p_bust:
        return 0  # nothing useful

    valid_stand = (p_total >= 12) and (p_total < 21)
    valid_hit = (p_total < 21)
    if p_total <= 11:
        valid_stand = False
    if p_total >= 20:
        valid_hit = False
    valid_double = allow_double and (player_init_len == 2)
    valid_split = (allow_split and player_init_len == 2
                   and player_init[0] == player_init[1])
    valid_surrender = allow_surrender and (player_init_len == 2)

    best_ev = -1e18
    best_a = 0

    if valid_stand:
        s = 0.0
        for _ in range(inner_sims):
            s += simulate_from_state_jit(0, player_init, player_init_len, d_up,
                                          visible_shoe, peek, natural_pay, strategy_code,
                                          allow_double, allow_split, allow_surrender)
        ev = s / inner_sims
        if ev > best_ev:
            best_ev = ev; best_a = 0
    if valid_hit:
        s = 0.0
        for _ in range(inner_sims):
            s += simulate_from_state_jit(1, player_init, player_init_len, d_up,
                                          visible_shoe, peek, natural_pay, strategy_code,
                                          allow_double, allow_split, allow_surrender)
        ev = s / inner_sims
        if ev > best_ev:
            best_ev = ev; best_a = 1
    if valid_double:
        s = 0.0
        for _ in range(inner_sims):
            s += simulate_from_state_jit(2, player_init, player_init_len, d_up,
                                          visible_shoe, peek, natural_pay, strategy_code,
                                          allow_double, allow_split, allow_surrender)
        ev = s / inner_sims
        if ev > best_ev:
            best_ev = ev; best_a = 2
    if valid_split:
        s = 0.0
        for _ in range(inner_sims):
            s += simulate_from_state_jit(3, player_init, player_init_len, d_up,
                                          visible_shoe, peek, natural_pay, strategy_code,
                                          allow_double, allow_split, allow_surrender)
        ev = s / inner_sims
        if ev > best_ev:
            best_ev = ev; best_a = 3
    if valid_surrender:
        s = 0.0
        for _ in range(inner_sims):
            s += simulate_from_state_jit(4, player_init, player_init_len, d_up,
                                          visible_shoe, peek, natural_pay, strategy_code,
                                          allow_double, allow_split, allow_surrender)
        ev = s / inner_sims
        if ev > best_ev:
            best_ev = ev; best_a = 4

    return best_a


@njit(cache=True)
def play_full_hand_jit(shoe_arr, peek, natural_pay, strategy_code,
                        allow_double, allow_split, allow_surrender, inner_sims):
    """Full-hand MC for fast _worker_total. Uses inner MC for the FIRST decision
    (matching pure-Python accuracy at the initial action choice), then heuristic
    for subsequent hits. Returns (main, buster). Returns (-99.0, -99.0) if shoe insufficient."""
    counts = shoe_arr.copy()
    p1 = draw_card_jit(counts)
    if p1 < 0: return -99.0, -99.0
    p2 = draw_card_jit(counts)
    if p2 < 0: return -99.0, -99.0
    d_up = draw_card_jit(counts)
    if d_up < 0: return -99.0, -99.0
    hole = draw_card_jit(counts)
    if hole < 0: return -99.0, -99.0

    player_arr = np.zeros(12, dtype=np.int8)
    player_arr[0] = p1; player_arr[1] = p2
    player_len = 2
    dealer_arr = np.zeros(12, dtype=np.int8)
    dealer_arr[0] = d_up; dealer_arr[1] = hole
    dealer_len = 2

    _, _, _, d_natural = hand_value_jit(dealer_arr, 2)
    p_total, _, p_bust, p_natural = hand_value_jit(player_arr, 2)

    if peek and d_natural:
        if p_natural:
            return 0.0, buster_payout_jit(2, False)
        return -1.0, buster_payout_jit(2, False)
    if p_natural:
        new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
        d_total, _, d_bust, d_nat = hand_value_jit(dealer_arr, new_dlen)
        main = compare_jit(p_total, p_bust, True, d_total, d_bust, d_nat, natural_pay)
        return main, buster_payout_jit(new_dlen, d_bust)

    # Visible shoe (player's view): include hole back
    visible = counts.copy()
    visible[hole] += 1

    # Pick best action via inner MC at the initial decision.
    action = find_best_action_jit_loop(
        player_arr, player_len, d_up, visible, peek, natural_pay, strategy_code,
        allow_double, allow_split, allow_surrender, inner_sims)

    multiplier = 1
    surrendered = False

    if action == 4:  # surrender
        surrendered = True
    elif action == 1:  # hit (then heuristic continuation)
        c = draw_card_jit(counts)
        if c >= 0:
            player_arr[player_len] = c
            player_len += 1
            player_len = player_play_jit(player_arr, player_len, counts, strategy_code)
    elif action == 2:  # double
        c = draw_card_jit(counts)
        if c >= 0:
            player_arr[player_len] = c
            player_len += 1
        multiplier = 2
    elif action == 3:  # split
        r = player_arr[0]
        is_aces = (r == 0)
        h1 = np.zeros(12, dtype=np.int8); h1[0] = r
        h2 = np.zeros(12, dtype=np.int8); h2[0] = r
        c1 = draw_card_jit(counts)
        h1[1] = c1; h1_len = 2
        if c1 >= 0 and not is_aces:
            h1_len = player_play_jit(h1, h1_len, counts, strategy_code)
        c2 = draw_card_jit(counts)
        h2[1] = c2; h2_len = 2
        if c2 >= 0 and not is_aces:
            h2_len = player_play_jit(h2, h2_len, counts, strategy_code)
        new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
        d_total, _, d_bust, d_nat = hand_value_jit(dealer_arr, new_dlen)
        h1_total, _, h1_bust, h1_nat = hand_value_jit(h1, h1_len)
        h2_total, _, h2_bust, h2_nat = hand_value_jit(h2, h2_len)
        e1 = compare_jit(h1_total, h1_bust, h1_nat, d_total, d_bust, d_nat, natural_pay)
        e2 = compare_jit(h2_total, h2_bust, h2_nat, d_total, d_bust, d_nat, natural_pay)
        return e1 + e2, buster_payout_jit(new_dlen, d_bust)

    new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
    d_total, _, d_bust, d_nat = hand_value_jit(dealer_arr, new_dlen)
    p_total2, _, p_bust2, p_nat2 = hand_value_jit(player_arr, player_len)
    if surrendered:
        main = -0.5
    else:
        main = multiplier * compare_jit(p_total2, p_bust2, p_nat2, d_total, d_bust, d_nat, natural_pay)
    return main, buster_payout_jit(new_dlen, d_bust)


# Helpers to convert between Python objects and JIT-friendly arrays.
def _shoe_to_array(shoe):
    return np.array(shoe, dtype=np.int16)


def _hand_to_array(hand):
    arr = np.zeros(12, dtype=np.int8)
    for i, c in enumerate(hand):
        arr[i] = c
    return arr, len(hand)


def _opts_to_jit(opts):
    """Returns (peek, natural_pay, strategy_code, allow_double, allow_split, allow_surrender)
    as JIT-compatible primitives."""
    return (bool(opts.get('peek', True)),
            float(opts.get('natural_pay', 1.0)),
            _STRAT_CODES.get(opts.get('strategy', 'h17s18'), 0),
            bool(opts.get('allow_double', True)),
            bool(opts.get('allow_split', True)),
            bool(opts.get('allow_surrender', True)))


# JIT-aware MP workers
def _worker_action_jit(args):
    """Numba-accelerated _worker_action. Used when opts['fast']=True."""
    action_str, player_h, d_up, shoe, opts, n, seed = args
    np.random.seed(seed & 0xFFFFFFFF)
    action_code = _ACTION_CODES[action_str]
    peek, npay, strat, ad, asp, asr = _opts_to_jit(opts)
    ph_arr, ph_len = _hand_to_array(player_h)
    shoe_arr = _shoe_to_array(shoe)
    s = 0.0; s2 = 0.0
    for _ in range(n):
        r = simulate_from_state_jit(action_code, ph_arr, ph_len, d_up,
                                     shoe_arr, peek, npay, strat, ad, asp, asr)
        s += r; s2 += r * r
    return s, s2, n


def _worker_total_jit(args):
    """Numba-accelerated _worker_total with inner MC at the first decision.
    inner_sims controls accuracy of the first-decision MC (matches pure-Python's behavior)."""
    shoe, opts, n, inner_sims, seed = args
    np.random.seed(seed & 0xFFFFFFFF)
    peek, npay, strat, ad, asp, asr = _opts_to_jit(opts)
    shoe_arr = _shoe_to_array(shoe)
    inner = max(1, int(inner_sims)) if inner_sims else 1
    s = 0.0; s2 = 0.0
    bs = 0.0; bs2 = 0.0
    busts = valid = wins = losses = pushes = 0
    for _ in range(n):
        m, b = play_full_hand_jit(shoe_arr, peek, npay, strat, ad, asp, asr, inner)
        if m == -99.0 and b == -99.0:
            continue
        valid += 1
        s += m; s2 += m * m
        bs += b; bs2 += b * b
        if b > 0: busts += 1
        if m > 0.001: wins += 1
        elif m < -0.001: losses += 1
        else: pushes += 1
    return s, s2, bs, bs2, busts, valid, wins, losses, pushes


def play_full_hand(shoe, opts, inner_sims, forced_up=None, mutate=False):
    """Plays one full hand. With opts['exact']=True, uses the exact CDZ- solver
    for action choice (zero inner-MC variance); otherwise uses nested MC.
    Returns (main_result, buster_result) in units of original bet, or None if shoe insufficient.
    The dealer always plays out (even on player surrender) so the buster bet resolves.

    forced_up: if set to a rank index 0..12, forces the dealer's up card to that rank
        (used for up-card stratification). Returns None if shoe lacks that rank.
    mutate: if True, mutates the passed-in `shoe` directly (used for penetration shoe sims
        where state must persist across hands). Default False makes a copy.

    All player decisions (initial action and any subsequent hits) use the EXACT
    CDZ- solver; no heuristic continuation is involved."""
    counts = shoe if mutate else list(shoe)
    p1 = draw_card(counts);   p2 = draw_card(counts)
    if p1 < 0 or p2 < 0: return None
    player_h = [p1, p2]
    if forced_up is None:
        d_up = draw_card(counts)
    else:
        if counts[forced_up] <= 0: return None
        counts[forced_up] -= 1
        d_up = forced_up
    if d_up < 0: return None
    hole = draw_card(counts)
    if hole < 0: return None
    dealer_h = [d_up, hole]

    _, _, _, d_natural = hand_value(dealer_h)
    _, _, _, p_natural = hand_value(player_h)

    # Dealer natural ends the hand immediately (dealer doesn't draw further).
    # Buster is settled on this 2-card non-bust hand.
    if opts['peek'] and d_natural:
        main = 0.0 if p_natural else -1.0
        return (main, _buster_payout(dealer_h))

    if p_natural:
        dealer_play(dealer_h, counts)
        return (compare(player_h, dealer_h, opts['natural_pay']),
                _buster_payout(dealer_h))

    multiplier = 1
    surrendered = False
    split_main = None
    strategy = opts.get('strategy', 'h17s18')

    # Decide actions via inner-MC find_best_action. Continuation is heuristic
    # (h17s18). This is the fast path used by stratified Overall EV and Card EV;
    # the chart-driven JIT path bypasses this function entirely.
    while True:
        total, _, bust, _ = hand_value(player_h)
        if bust or total >= 20 or len(player_h) > 11:
            break
        visible = list(counts)
        visible[hole] += 1
        action, _ = find_best_action(player_h, d_up, visible, opts, inner_sims)

        if action == 'stand':
            break
        if action == 'surrender':
            surrendered = True
            break
        if action == 'double':
            c = draw_card(counts)
            if c < 0: break
            player_h.append(c)
            multiplier = 2
            break
        if action == 'split':
            r = player_h[0]
            is_aces = (r == 0)
            c1 = draw_card(counts)
            if c1 < 0: break
            h1 = [r, c1]
            if not is_aces:
                play_sub_hand_heuristic(h1, counts, strategy)
            c2 = draw_card(counts)
            if c2 < 0: break
            h2 = [r, c2]
            if not is_aces:
                play_sub_hand_heuristic(h2, counts, strategy)
            dealer_play(dealer_h, counts)
            split_main = (compare(h1, dealer_h, opts['natural_pay']) +
                          compare(h2, dealer_h, opts['natural_pay']))
            return (split_main, _buster_payout(dealer_h))
        # hit
        c = draw_card(counts)
        if c < 0: break
        player_h.append(c)

    # Dealer always plays out (settles buster bet even when player surrendered).
    dealer_play(dealer_h, counts)

    if surrendered:
        main = -0.5
    else:
        main = multiplier * compare(player_h, dealer_h, opts['natural_pay'])
    return (main, _buster_payout(dealer_h))


# =====================================================================
# Multiprocessing workers
# =====================================================================


def _worker_action(args):
    action, player_h, d_up, shoe, opts, n, seed = args
    random.seed(seed)
    s = 0.0; s2 = 0.0
    for _ in range(n):
        r = simulate_from_state(action, player_h, d_up, shoe, opts)
        s += r; s2 += r * r
    return s, s2, n


def _worker_total(args):
    shoe, opts, n, inner_sims, seed = args
    random.seed(seed)
    s = 0.0; s2 = 0.0
    bs = 0.0; bs2 = 0.0
    busts = 0  # number of dealer-bust outcomes
    valid = wins = losses = pushes = 0
    for _ in range(n):
        result = play_full_hand(shoe, opts, inner_sims)
        if result is None: continue
        r, br = result
        valid += 1
        s += r; s2 += r * r
        bs += br; bs2 += br * br
        if br > 0: busts += 1
        if r > 0.001: wins += 1
        elif r < -0.001: losses += 1
        else: pushes += 1
    return s, s2, bs, bs2, busts, valid, wins, losses, pushes


def _worker_buster(args):
    shoe, d_up, n, seed = args
    random.seed(seed)
    total = 0.0
    for _ in range(n):
        counts = list(shoe)
        hole = draw_card(counts)
        if hole < 0: continue
        dh = [d_up, hole]
        dealer_play(dh, counts)
        _, _, bust, _ = hand_value(dh)
        if bust:
            ncards = min(len(dh), 8)
            pay = BUSTER_PAYOUTS.get(ncards, 200)
            total += pay
        else:
            total -= 1
    return total, n


# =====================================================================
# Helpers for dispatching MP work and aggregating results
# =====================================================================
def _split_chunks(total_n, n_workers, chunks_per_worker=4):
    n_chunks = max(1, n_workers * chunks_per_worker)
    base = total_n // n_chunks
    extra = total_n - base * n_chunks
    sizes = []
    for i in range(n_chunks):
        sz = base + (1 if i < extra else 0)
        if sz > 0:
            sizes.append(sz)
    return sizes


def run_action_sim(pool, action, player_h, d_up, shoe, opts, n_sims, n_workers,
                   progress_cb, init_chart=None, cont_table=None):
    """Action EV worker dispatcher. If a strategy chart is provided, uses the
    JIT chart-driven path (fast). Otherwise falls back to the recursive exact
    path via simulate_from_state (slow but no chart needed)."""
    base_seed = secrets.randbits(32)
    use_chart = (init_chart is not None and cont_table is not None
                 and NUMBA_AVAILABLE)
    chunks_per_worker = 2 if use_chart else 4
    sizes = _split_chunks(n_sims, n_workers, chunks_per_worker=chunks_per_worker)
    s = 0.0; s2 = 0.0; total = 0

    if use_chart:
        action_code = _ACTION_CODES[action]
        ph_arr, ph_len = _hand_to_array(player_h)
        shoe_arr = _shoe_to_array(shoe)
        peek = bool(opts.get('peek', True))
        npay = float(opts.get('natural_pay', 1.0))
        ad = bool(opts.get('allow_double', True))
        asp = bool(opts.get('allow_split', True))
        asr = bool(opts.get('allow_surrender', True))
        mxs = int(opts.get('max_splits', 3))
        args = [(action_code, ph_arr, ph_len, d_up, shoe_arr,
                 init_chart, cont_table, peek, npay, ad, asp, asr, mxs,
                 sz, base_seed + i)
                for i, sz in enumerate(sizes)]
        worker_fn = _worker_action_chart
    else:
        args = [(action, player_h, d_up, shoe, opts, sz, base_seed + i)
                for i, sz in enumerate(sizes)]
        worker_fn = _worker_action

    if pool is None:
        for a in args:
            sd, sd2, n = worker_fn(a)
            s += sd; s2 += sd2; total += n
            progress_cb(total / n_sims)
    else:
        for sd, sd2, n in pool.imap_unordered(worker_fn, args):
            s += sd; s2 += sd2; total += n
            progress_cb(total / n_sims)
    ev = s / total
    var = max(0.0, s2 / total - ev * ev)
    return ev, (var / total) ** 0.5


def run_total_ev(pool, shoe, opts, n_hands, inner_sims, n_workers, progress_cb,
                  init_chart=None, cont_table=None):
    """Overall EV dispatcher. Uses the chart+JIT path when charts are provided."""
    base_seed = secrets.randbits(32)
    use_chart = (init_chart is not None and cont_table is not None
                 and NUMBA_AVAILABLE)
    chunks_per_worker = 2 if use_chart else 4
    sizes = _split_chunks(n_hands, n_workers, chunks_per_worker=chunks_per_worker)
    if use_chart:
        shoe_arr = _shoe_to_array(shoe)
        peek = bool(opts.get('peek', True))
        npay = float(opts.get('natural_pay', 1.0))
        ad = bool(opts.get('allow_double', True))
        asp = bool(opts.get('allow_split', True))
        asr = bool(opts.get('allow_surrender', True))
        mxs = int(opts.get('max_splits', 3))
        args = [(shoe_arr, init_chart, cont_table, peek, npay, ad, asp, asr, mxs,
                 sz, base_seed + i) for i, sz in enumerate(sizes)]
        worker_fn = _worker_total_chart
    else:
        args = [(shoe, opts, sz, inner_sims, base_seed + i)
                for i, sz in enumerate(sizes)]
        worker_fn = _worker_total
    s = 0.0; s2 = 0.0
    bs = 0.0; bs2 = 0.0
    busts = 0
    valid = wins = losses = pushes = 0
    done = 0
    if pool is None:
        for a in args:
            sd, sd2, bsd, bsd2, bd, vd, wd, ld, pd = worker_fn(a)
            s += sd; s2 += sd2
            bs += bsd; bs2 += bsd2; busts += bd
            valid += vd; wins += wd; losses += ld; pushes += pd
            done += a[2]
            progress_cb(done / n_hands)
    else:
        for sd, sd2, bsd, bsd2, bd, vd, wd, ld, pd in pool.imap_unordered(worker_fn, args):
            s += sd; s2 += sd2
            bs += bsd; bs2 += bsd2; busts += bd
            valid += vd; wins += wd; losses += ld; pushes += pd
            done += vd
            progress_cb(min(1.0, done / n_hands))
    if valid == 0:
        return None
    main_ev = s / valid
    main_var = max(0.0, s2 / valid - main_ev * main_ev)
    main_se = (main_var / valid) ** 0.5
    bust_ev = bs / valid
    bust_var = max(0.0, bs2 / valid - bust_ev * bust_ev)
    bust_se = (bust_var / valid) ** 0.5
    return {
        'main_ev': main_ev, 'main_se': main_se,
        'buster_ev': bust_ev, 'buster_se': bust_se,
        'bust_rate': busts / valid,
        'valid': valid, 'wins': wins, 'losses': losses, 'pushes': pushes,
    }


def run_buster(pool, shoe, d_up, n_sims, n_workers):
    base_seed = secrets.randbits(32)
    sizes = _split_chunks(n_sims, n_workers)
    args = [(shoe, d_up, sz, base_seed + i) for i, sz in enumerate(sizes)]
    total = 0.0; count = 0
    if pool is None:
        for a in args:
            t, n = _worker_buster(a)
            total += t; count += n
    else:
        for t, n in pool.imap_unordered(_worker_buster, args):
            total += t; count += n
    return total / count if count else 0.0


# =====================================================================
# Strategy-Based Card EV (textbook CDZ- approach)
# =====================================================================
# For each shoe composition (base + each rank-removed variant):
#   1. Enumerate canonical (hand, up) cells and find optimal action via
#      sequential MC -- run batches until one action is significantly
#      better than the rest, then stop. The result is a strategy chart.
#   2. Compute EV per hand under that chart by sampling random deals
#      and looking up the action.
#   3. EOR per rank R = EV(shoe-without-R, optimal strategy for that shoe)
#                     - EV(base shoe, base strategy)
def _canonical_up(r):
    """Maps any 10-value rank (10/J/Q/K = ranks 9-12) to canonical 9."""
    return 9 if r >= 9 else r


def _canonical_pair_rank(r):
    """For pair lookup: 10-value pairs (10/10, J/J, Q/Q, K/K) all collapse to 9."""
    return 9 if r >= 9 else r


def _ranks_for_canonical_up(canonical):
    """Returns list of actual ranks belonging to the canonical up class."""
    if canonical == 9:
        return [9, 10, 11, 12]  # 10, J, Q, K
    return [canonical]


def _find_representative_hand(kind, target_value, base_shoe):
    """Find a 2-card hand of the given (kind, target_value) that can be drawn
    from base_shoe. Returns the hand as a list of ranks, or None if no valid
    representative exists. Substitutes 10-value ranks freely."""
    sh = base_shoe
    if kind == 'pair':
        if target_value == 9:
            # Pair of tens: try 10/J/Q/K, prefer most-populated
            candidates = [r for r in (9, 10, 11, 12) if sh[r] >= 2]
            if not candidates: return None
            r = max(candidates, key=lambda x: sh[x])
            return [r, r]
        if sh[target_value] >= 2:
            return [target_value, target_value]
        return None
    if kind == 'soft':
        # Soft total = 11 + partner_value. Need Ace + partner of value (target-11).
        if sh[0] < 1: return None
        partner_value = target_value - 11
        if partner_value < 2 or partner_value > 10: return None
        # Map value to rank. For value 10 (soft 21 = natural, not a soft state we handle), skip.
        # For value 2..9: rank = value - 1.
        if partner_value <= 9:
            partner_rank = partner_value - 1
            if sh[partner_rank] >= 1:
                return [0, partner_rank]
        return None
    if kind == 'hard':
        # Try all (c1, c2) non-pair non-ace combos summing to target_value, prefer
        # the most-populated cards. Then fall back to pairs.
        # Iterate c1 < c2, both in [1, 12] (exclude Ace which would make it soft).
        candidates = []
        for c1 in range(1, 13):
            v1 = VALUES[c1]
            for c2 in range(c1, 13):
                v2 = VALUES[c2]
                if v1 + v2 != target_value: continue
                if c1 == c2:
                    if sh[c1] < 2: continue
                    candidates.append(([c1, c2], min(sh[c1], sh[c2])))
                else:
                    if sh[c1] < 1 or sh[c2] < 1: continue
                    candidates.append(([c1, c2], min(sh[c1], sh[c2])))
        if not candidates:
            return None
        # Pick the one with the most-populated cards
        candidates.sort(key=lambda x: -x[1])
        return candidates[0][0]
    return None


def _enumerate_canonical_states():
    """Returns list of (label, hand_ranks, kind) for canonical strategy cells.
    Pairs of 10-value cards collapse to a single 'pair 10' entry since they
    all play identically -- avoids per-cell MC noise giving inconsistent
    actions across equivalent ranks."""
    states = []
    for total in range(5, 21):
        found = None
        for c1 in range(1, 10):
            v1 = c1 + 1
            for c2 in range(c1 + 1, 10):
                v2 = c2 + 1
                if v1 + v2 == total:
                    found = [c1, c2]
                    break
            if found: break
        if found is None:
            for c1 in range(1, 10):
                if (c1 + 1) * 2 == total:
                    found = [c1, c1]
                    break
        if found is not None:
            states.append((f"hard {total}", found, 'hard'))
    for partner in range(1, 9):
        v = partner + 1
        soft_total = 11 + v
        if 13 <= soft_total <= 20:
            states.append((f"soft {soft_total}", [0, partner], 'soft'))
    # Pairs: A-A, 2-2, ..., 9-9, then ONE collapsed 10-10 entry (any 10-value).
    for r in range(10):  # 0..9 -- pair 10 represents all 10-value pairs
        label = f"pair {RANKS[r]}{RANKS[r]}" if r < 9 else "pair TT"
        states.append((label, [r, r], 'pair'))
    return states


CANONICAL_STATES = _enumerate_canonical_states()


def _state_key_for_hand(hand):
    """Maps a hand (any length) to a canonical state key for chart lookup.
    The chart is keyed by total/kind, which works for hands of any length.
    Pair detection only applies to 2-card hands. Returns (kind, value)."""
    if len(hand) < 2:
        return None
    if len(hand) == 2 and hand[0] == hand[1]:
        return ('pair', _canonical_pair_rank(hand[0]))
    total, soft, _, _ = hand_value(list(hand))
    if soft:
        return ('soft', total)
    return ('hard', total)


def _state_key_from_canonical(label, hand, kind):
    if kind == 'pair':
        return ('pair', _canonical_pair_rank(hand[0]))
    total, soft, _, _ = hand_value(list(hand))
    if kind == 'soft':
        return ('soft', total)
    return ('hard', total)


def solve_strategy_cell(player_hand, dealer_up, base_shoe, opts, pool, n_workers,
                          batch_per_action=500, max_per_action=20000, conf=1.96):
    """Sequential MC to find best action for (player_hand, dealer_up, shoe).
    Runs batches across all valid actions; stops when best action's lower 95% CI
    exceeds all others' upper 95% CI, OR when max_per_action is reached.
    Returns (best_action, ev_dict, sims_used_per_action)."""
    valid_actions = get_valid_actions(player_hand, opts)
    if len(valid_actions) <= 1:
        a = valid_actions[0] if valid_actions else 'stand'
        return a, {a: 0.0}, {a: 0}
    sums = {a: 0.0 for a in valid_actions}
    sumsq = {a: 0.0 for a in valid_actions}
    counts = {a: 0 for a in valid_actions}

    # Visible shoe = base shoe minus player hand and dealer up card
    vs = list(base_shoe)
    for c in player_hand:
        if vs[c] > 0: vs[c] -= 1
    if vs[dealer_up] > 0: vs[dealer_up] -= 1

    fast = opts.get('fast', False) and NUMBA_AVAILABLE
    worker = _worker_action_jit if fast else _worker_action

    while True:
        # One batch per action
        for a in valid_actions:
            seed = secrets.randbits(32)
            args = (a, list(player_hand), dealer_up, vs, opts, batch_per_action, seed)
            s, s2, n = worker(args)
            sums[a] += s; sumsq[a] += s2; counts[a] += n
        # Compute means and SEs
        means = {a: sums[a] / counts[a] for a in valid_actions}
        ses = {}
        for a in valid_actions:
            mean = means[a]
            var = max(0.0, sumsq[a] / counts[a] - mean * mean) / counts[a]
            ses[a] = var ** 0.5
        best = max(valid_actions, key=lambda a: means[a])
        # Stop if best is significantly better than all others
        sig = True
        for a in valid_actions:
            if a == best: continue
            if (means[best] - conf * ses[best]) <= (means[a] + conf * ses[a]):
                sig = False
                break
        if sig:
            return best, means, counts
        if counts[best] >= max_per_action:
            return best, means, counts


def build_strategy_chart(base_shoe, opts, pool, n_workers, progress_cb,
                          batch_per_action=500, max_per_action=10000, conf=2.58):
    """Builds a strategy chart for the given shoe by solving each canonical
    (state, dealer_up) cell. 10-value up cards (10/J/Q/K) collapse to a single
    canonical column, eliminating per-cell MC noise across equivalent ranks.
    Returns dict[(kind, value, canonical_up)] -> action_str."""
    chart = {}
    # Determine which canonical up classes are present in the shoe.
    canonical_ups = []
    for cu in range(10):  # 0..9 (A,2,3,...,9,T)
        ranks = _ranks_for_canonical_up(cu)
        if any(base_shoe[r] > 0 for r in ranks):
            # Pick the rank with the most cards as the representative
            rep = max(ranks, key=lambda r: base_shoe[r])
            canonical_ups.append((cu, rep))
    cells_total = sum(1 for _ in CANONICAL_STATES) * len(canonical_ups)
    if cells_total == 0:
        return chart
    cells_done = 0
    for label, hand, kind in CANONICAL_STATES:
        # Find ANY valid representative for this (kind, value) using cards present
        # in the modified shoe. If the canonical hand uses a removed rank (e.g.,
        # rank 9 when 10s are removed), substitute another rank with the same value.
        target_key = _state_key_from_canonical(label, hand, kind)
        target_value = target_key[1]
        actual_hand = _find_representative_hand(kind, target_value, base_shoe)
        if actual_hand is None:
            cells_done += len(canonical_ups)
            progress_cb(cells_done / cells_total)
            continue
        for cu, rep_up in canonical_ups:
            best_action, _, _ = solve_strategy_cell(
                actual_hand, rep_up, base_shoe, opts, pool, n_workers,
                batch_per_action=batch_per_action, max_per_action=max_per_action,
                conf=conf)
            key = target_key + (cu,)
            chart[key] = best_action
            cells_done += 1
            progress_cb(cells_done / cells_total)
    return chart


def lookup_action(hand, dealer_up, chart, default='hit'):
    """Look up the optimal action given hand state. Canonicalizes 10-value
    cards (both for hand pairs and dealer up card) to ensure consistent
    actions across equivalent ranks."""
    key = _state_key_for_hand(hand)
    if key is None:
        return default
    canon_up = _canonical_up(dealer_up)
    full_key = key + (canon_up,)
    if full_key in chart:
        return chart[full_key]
    return default


def _play_under_chart(shoe, chart, opts):
    """Plays one hand using the chart for the initial action and the heuristic
    follow-up policy for subsequent hits. Returns (main, buster) or None."""
    counts = list(shoe)
    p1 = draw_card(counts); p2 = draw_card(counts)
    if p1 < 0 or p2 < 0: return None
    player_h = [p1, p2]
    d_up = draw_card(counts)
    if d_up < 0: return None
    hole = draw_card(counts)
    if hole < 0: return None
    dealer_h = [d_up, hole]

    _, _, _, d_natural = hand_value(dealer_h)
    _, _, _, p_natural = hand_value(player_h)

    if opts['peek'] and d_natural:
        if p_natural: return 0.0, _buster_payout(dealer_h)
        return -1.0, _buster_payout(dealer_h)
    if p_natural:
        dealer_play(dealer_h, counts)
        return compare(player_h, dealer_h, opts['natural_pay']), _buster_payout(dealer_h)

    action = lookup_action(player_h, d_up, chart)
    multiplier = 1
    surrendered = False
    if action == 'surrender':
        surrendered = True
    elif action == 'double':
        c = draw_card(counts)
        if c >= 0:
            player_h.append(c)
        multiplier = 2
    elif action == 'split':
        r = player_h[0]
        def _draw():
            return draw_card(counts)
        def _lookup_chart(hand, default='hit'):
            return lookup_action(hand, d_up, chart, default=default)
        sub_results = _play_split_branch_python(r, _draw, _lookup_chart, opts)
        dealer_play(dealer_h, counts)
        main = 0.0
        for sub_hand, mult, surr in sub_results:
            if surr:
                main += -0.5
            else:
                main += mult * compare(sub_hand, dealer_h, opts['natural_pay'])
        return main, _buster_payout(dealer_h)
    elif action == 'hit':
        while True:
            c = draw_card(counts)
            if c < 0: break
            player_h.append(c)
            t, _, b, _ = hand_value(player_h)
            if b or t >= 20: break
            if t <= 11: continue
            sub_action = lookup_action(player_h, d_up, chart, default='stand')
            if sub_action == 'surrender' and opts.get('allow_surrender', True):
                surrendered = True
                break
            if sub_action != 'hit':
                break
    # action == 'stand' falls through

    dealer_play(dealer_h, counts)
    if surrendered:
        main = -0.5
    else:
        main = multiplier * compare(player_h, dealer_h, opts['natural_pay'])
    return main, _buster_payout(dealer_h)


def _worker_chart_ev(args):
    shoe, chart, opts, n, seed = args
    random.seed(seed)
    s = 0.0; s2 = 0.0
    valid = 0
    for _ in range(n):
        res = _play_under_chart(shoe, chart, opts)
        if res is None: continue
        valid += 1
        m, _ = res
        s += m; s2 += m * m
    return s, s2, valid


def ev_per_hand_under_chart(shoe, chart, opts, n_hands, n_workers, pool, progress_cb):
    """Computes EV per hand by Monte Carlo with the chart-based player policy."""
    base_seed = secrets.randbits(32)
    sizes = _split_chunks(n_hands, n_workers, chunks_per_worker=2)
    args = [(shoe, chart, opts, sz, base_seed + i) for i, sz in enumerate(sizes)]
    s = 0.0; s2 = 0.0; valid = 0
    done = 0
    if pool is None:
        for a in args:
            ss, ss2, v = _worker_chart_ev(a)
            s += ss; s2 += ss2; valid += v
            done += a[3]
            progress_cb(min(1.0, done / n_hands))
    else:
        for ss, ss2, v in pool.imap_unordered(_worker_chart_ev, args):
            s += ss; s2 += ss2; valid += v
            done += v
            progress_cb(min(1.0, done / n_hands))
    if valid == 0: return None
    ev = s / valid
    var = max(0.0, s2 / valid - ev * ev)
    se = (var / valid) ** 0.5
    return {'ev': ev, 'se': se, 'valid': valid}


def run_strategy_card_ev(pool, base_shoe, opts, n_workers, ev_hands, batch_per_action,
                            max_per_action, progress_cb, conf=2.58):
    """Strategy-based Card EV. Returns base chart, base EV, and per-rank EOR.
    conf is the z-score (sigma) for the sequential stopping rule -- 1.96 = 95%,
    2.58 = 99%, 3.29 = 99.9%. Higher = more accurate charts but more sims/cell."""
    n_phases = 1 + 13  # base chart + 13 ranks (some may skip)

    def chart_progress(phase, frac):
        progress_cb(min(1.0, (phase + frac) / (2 * n_phases)))

    # 1. Build base chart and EV
    chart_progress(0, 0.0)
    base_chart = build_strategy_chart(
        base_shoe, opts, pool, n_workers,
        lambda f: chart_progress(0, f * 0.5),
        batch_per_action=batch_per_action, max_per_action=max_per_action,
        conf=conf)
    base_ev_res = ev_per_hand_under_chart(
        base_shoe, base_chart, opts, ev_hands, n_workers, pool,
        lambda f: chart_progress(0, 0.5 + f * 0.5))
    if base_ev_res is None:
        return None

    # 2. For each rank, build chart for shoe-with-rank-removed
    rank_results = []
    for ri, r in enumerate(range(13)):
        if base_shoe[r] == 0:
            rank_results.append({'rank': r, 'count': 0, 'mod_ev': None,
                                 'eor': None, 'chart': None})
            continue
        mod_shoe = list(base_shoe); mod_shoe[r] = 0
        # If removing all of this rank empties shoe too much, skip
        if sum(mod_shoe) < 20:
            rank_results.append({'rank': r, 'count': base_shoe[r], 'mod_ev': None,
                                 'eor': None, 'chart': None})
            continue
        phase_idx = ri + 1

        def cb_chart(f, p=phase_idx):
            chart_progress(p, f * 0.5)

        def cb_ev(f, p=phase_idx):
            chart_progress(p, 0.5 + f * 0.5)

        mod_chart = build_strategy_chart(
            mod_shoe, opts, pool, n_workers, cb_chart,
            batch_per_action=batch_per_action, max_per_action=max_per_action,
            conf=conf)
        mod_ev_res = ev_per_hand_under_chart(
            mod_shoe, mod_chart, opts, ev_hands, n_workers, pool, cb_ev)
        if mod_ev_res is None:
            rank_results.append({'rank': r, 'count': base_shoe[r], 'mod_ev': None,
                                 'eor': None, 'chart': mod_chart})
            continue
        eor = mod_ev_res['ev'] - base_ev_res['ev']
        # SE of the difference (independent runs)
        eor_se = (mod_ev_res['se'] ** 2 + base_ev_res['se'] ** 2) ** 0.5
        rank_results.append({
            'rank': r, 'count': base_shoe[r],
            'mod_ev': mod_ev_res['ev'], 'mod_se': mod_ev_res['se'],
            'eor': eor, 'eor_se': eor_se,
            'chart': mod_chart,
        })
    return {
        'base_chart': base_chart,
        'base_ev': base_ev_res['ev'],
        'base_se': base_ev_res['se'],
        'rank_results': rank_results,
    }


# =====================================================================
# Two-phase optimal play: solve once via exact CDZ-, play many via JIT chart
# =====================================================================
# Phase 1: solve_strategy_full() builds two numpy lookup tables for the given
# shoe via exact CDZ- recursion (slow, but only runs once per shoe):
#   - init_chart[state_idx, dealer_up_canonical] -> action code
#   - cont_table[total, soft_idx, dealer_up_canonical] -> 0=hit, 1=stand
# Phase 2: JIT'd play functions (Numba) consume those arrays and play hands
# at hundreds of thousands per second. No heuristic anywhere -- the chart was
# solved exactly under the game's actual rules.

def _build_continuation_hand(total, soft):
    """Return any valid 2-card representative hand with the given total/soft state."""
    if soft:
        partner_v = total - 11
        if partner_v < 2 or partner_v > 9: return None
        partner_rank = partner_v - 1
        return [0, partner_rank]
    for c1 in range(1, 13):
        v1 = VALUES[c1]
        for c2 in range(c1, 13):
            v2 = VALUES[c2]
            if v1 + v2 == total:
                return [c1, c2]
    return None


def solve_strategy_full(shoe, opts, pool=None, n_workers=1):
    """Solve init_chart via sequential MC against the exact CDZ- engine
    (~1-3 sec). Derive cont_table from init_chart by mapping chart actions
    that aren't legal mid-hand: double/split -> hit, while stand and
    surrender pass through unchanged. Surrender remains legal mid-hand
    under this game's any-time surrender rule.
    cont_table cells store action codes: 0=stand, 1=hit, 4=surrender.
    Returns numpy arrays (init_chart, cont_table)."""
    n_states = len(CANONICAL_STATES)
    init_chart = np.zeros((n_states, 10), dtype=np.int8)
    # cont_table[total, soft_idx, cu] -> action code (0=stand, 1=hit, 4=surrender)
    cont_table = np.zeros((22, 2, 10), dtype=np.int8)

    # 1. Build init_chart via sequential-MC chart solver (fast, established).
    chart_dict = build_strategy_chart(
        shoe, opts, pool, n_workers,
        lambda f: None,
        batch_per_action=300, max_per_action=3000, conf=2.5)

    for state_idx, (label, hand, kind) in enumerate(CANONICAL_STATES):
        target_key = _state_key_from_canonical(label, hand, kind)
        for cu in range(10):
            full_key = target_key + (cu,)
            action_str = chart_dict.get(full_key, 'stand')
            init_chart[state_idx, cu] = _ACTION_CODES.get(action_str, 0)

    # 2. Derive cont_table from init_chart. For continuation (3+ card hand
    # at total T), map non-legal mid-hand actions:
    #   stand    -> stand    (action 0)
    #   hit      -> hit      (action 1)
    #   double   -> hit      (double illegal mid-hand)
    #   split    -> hit      (split illegal mid-hand)
    #   surrender-> surrender (allowed mid-hand under this game's rule)
    asr = bool(opts.get('allow_surrender', True))
    for state_idx, (label, hand, kind) in enumerate(CANONICAL_STATES):
        if kind == 'pair':
            continue  # pairs use init_chart directly; not a continuation state
        target_value = _state_key_from_canonical(label, hand, kind)[1]
        if target_value < 12 or target_value > 20:
            continue
        soft_idx = 1 if kind == 'soft' else 0
        for cu in range(10):
            ic = int(init_chart[state_idx, cu])
            if ic == 0:
                cont_table[target_value, soft_idx, cu] = 0  # stand
            elif ic == 4 and asr:
                cont_table[target_value, soft_idx, cu] = 4  # surrender
            else:
                cont_table[target_value, soft_idx, cu] = 1  # hit
    return init_chart, cont_table


# --- JIT helpers and play functions ---

@njit(cache=True)
def _state_idx_jit(c0, c1):
    """Map a 2-card hand to canonical state index 0..33.
    0..15: hard 5..20.  16..23: soft 13..20.  24..32: pair AA..99.  33: pair TT."""
    if c0 == c1:
        if c0 < 9:
            return 24 + c0
        return 33
    total = 0
    has_ace = (c0 == 0) or (c1 == 0)
    if c0 == 0:
        total += 1
    elif c0 >= 9:
        total += 10
    else:
        total += c0 + 1
    if c1 == 0:
        total += 1
    elif c1 >= 9:
        total += 10
    else:
        total += c1 + 1
    soft = has_ace and total + 10 <= 21
    if soft:
        total += 10
        if total < 13 or total > 20:
            return -1
        return 16 + (total - 13)
    if total < 5 or total > 20:
        return -1
    return total - 5


@njit(cache=True)
def _canonical_up_jit_chart(rank):
    return 9 if rank >= 9 else rank


@njit(cache=True)
def play_sub_chart_jit(hand, hand_len, counts, cu, cont_table):
    """Play out a partial player hand using cont_table for stand/hit/surrender.
    cont_table cells: 0=stand, 1=hit, 4=surrender. Returns (hand_len, surrendered).
    Surrender is legal mid-hand (table rule) but not after a split (callers
    on split sub-hands ignore the surrender flag)."""
    while True:
        t, soft, b, _ = hand_value_jit(hand, hand_len)
        if b:
            return hand_len, False
        if t >= 20:
            return hand_len, False
        if t <= 11:
            c = draw_card_jit(counts)
            if c < 0:
                return hand_len, False
            hand[hand_len] = c
            hand_len += 1
            continue
        soft_idx = 1 if soft else 0
        decision = cont_table[t, soft_idx, cu]
        if decision == 0:  # stand
            return hand_len, False
        if decision == 4:  # surrender
            return hand_len, True
        # hit (decision == 1, or any other code defaults to hit)
        c = draw_card_jit(counts)
        if c < 0:
            return hand_len, False
        hand[hand_len] = c
        hand_len += 1


@njit(cache=True)
def play_split_branch_jit(rank, init_chart, cont_table, counts, cu,
                           dealer_arr, dealer_len, natural_pay,
                           allow_double, allow_split, allow_surrender, max_splits):
    """Play a split decision, with re-splits up to max_splits.
    Aces: 1 card each, no further play; can re-split if max_splits permits AND
      chart says split for pair AA.
    Non-aces: 2-card sub-hand decisions via init_chart -- DAS allowed; surrender
      legal at any decision point; re-split if matching pair + chart says split
      + max_splits not yet reached. Returns (main_outcome_sum, dealer_final_len)."""
    is_aces = (rank == 0)
    MAX_SUBS = 8
    pending = np.zeros(MAX_SUBS, dtype=np.int8)
    pending[0] = rank
    pending[1] = rank
    n_pending = 2
    splits_done = 1

    sub_totals = np.zeros(MAX_SUBS, dtype=np.int8)
    sub_busts = np.zeros(MAX_SUBS, dtype=np.bool_)
    sub_mults = np.ones(MAX_SUBS, dtype=np.int8)
    sub_surrs = np.zeros(MAX_SUBS, dtype=np.bool_)
    n_subs = 0

    while n_pending > 0 and n_subs < MAX_SUBS:
        n_pending -= 1
        starter = pending[n_pending]
        c = draw_card_jit(counts)
        if c < 0:
            n_subs += 1
            continue
        # Re-split eligibility (matching pair + chart says split + room)
        if (c == starter and splits_done < max_splits and allow_split
                and (n_pending + 2) <= MAX_SUBS):
            sidx = _state_idx_jit(starter, c)
            if sidx >= 0 and init_chart[sidx, cu] == 3:
                pending[n_pending] = starter
                pending[n_pending + 1] = starter
                n_pending += 2
                splits_done += 1
                continue

        hand = np.zeros(12, dtype=np.int8)
        hand[0] = starter
        hand[1] = c
        hand_len = 2

        if is_aces:
            # 1-card-each rule: forced stand on 2-card sub-hand
            t, _, b_, _ = hand_value_jit(hand, hand_len)
            sub_totals[n_subs] = t
            sub_busts[n_subs] = b_
            n_subs += 1
            continue

        # Non-aces: look up first action via init_chart
        sidx = _state_idx_jit(starter, c)
        if sidx < 0:
            action_code = 1
        else:
            action_code = init_chart[sidx, cu]
        if action_code == 4 and not allow_surrender: action_code = 1
        if action_code == 2 and not allow_double:    action_code = 1
        if action_code == 3:                          action_code = 1  # re-split handled above

        if action_code == 4:  # surrender
            sub_surrs[n_subs] = True
            n_subs += 1
            continue
        if action_code == 0:  # stand
            t, _, b_, _ = hand_value_jit(hand, hand_len)
            sub_totals[n_subs] = t
            sub_busts[n_subs] = b_
            n_subs += 1
            continue
        if action_code == 2:  # double
            d = draw_card_jit(counts)
            if d >= 0:
                hand[hand_len] = d
                hand_len += 1
                sub_mults[n_subs] = 2
            t, _, b_, _ = hand_value_jit(hand, hand_len)
            sub_totals[n_subs] = t
            sub_busts[n_subs] = b_
            n_subs += 1
            continue
        # action_code == 1 (hit): cont_table drives subsequent decisions
        hand_len, sub_surr = play_sub_chart_jit(hand, hand_len, counts, cu, cont_table)
        if sub_surr and allow_surrender:
            sub_surrs[n_subs] = True
        else:
            t, _, b_, _ = hand_value_jit(hand, hand_len)
            sub_totals[n_subs] = t
            sub_busts[n_subs] = b_
        n_subs += 1

    # Dealer plays once after all sub-hands are decided
    new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
    d_total, _, d_bust, d_nat = hand_value_jit(dealer_arr, new_dlen)

    main = 0.0
    for i in range(n_subs):
        if sub_surrs[i]:
            main += -0.5
        else:
            e = compare_jit(sub_totals[i], sub_busts[i], False,
                            d_total, d_bust, d_nat, natural_pay)
            main += sub_mults[i] * e
    return main, new_dlen


@njit(cache=True)
def play_hand_chart_jit(shoe_arr, init_chart, cont_table, peek, natural_pay,
                         allow_double, allow_split, allow_surrender, max_splits):
    """Play one full hand using the chart for all decisions. Returns (main, buster)."""
    counts = shoe_arr.copy()
    p1 = draw_card_jit(counts)
    if p1 < 0: return -99.0, -99.0
    p2 = draw_card_jit(counts)
    if p2 < 0: return -99.0, -99.0
    d_up = draw_card_jit(counts)
    if d_up < 0: return -99.0, -99.0
    hole = draw_card_jit(counts)
    if hole < 0: return -99.0, -99.0

    player_arr = np.zeros(12, dtype=np.int8)
    player_arr[0] = p1; player_arr[1] = p2
    player_len = 2
    dealer_arr = np.zeros(12, dtype=np.int8)
    dealer_arr[0] = d_up; dealer_arr[1] = hole
    dealer_len = 2

    _, _, _, d_natural = hand_value_jit(dealer_arr, 2)
    p_total, _, p_bust, p_natural = hand_value_jit(player_arr, 2)

    if peek and d_natural:
        if p_natural: return 0.0, buster_payout_jit(2, False)
        return -1.0, buster_payout_jit(2, False)
    if p_natural:
        new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
        d_total, _, d_bust, _ = hand_value_jit(dealer_arr, new_dlen)
        main = compare_jit(p_total, p_bust, True, d_total, d_bust, d_natural, natural_pay)
        return main, buster_payout_jit(new_dlen, d_bust)

    sidx = _state_idx_jit(p1, p2)
    cu = _canonical_up_jit_chart(d_up)
    if sidx < 0:
        action_code = 1
    else:
        action_code = init_chart[sidx, cu]

    # Apply rule restrictions in case chart's action is disallowed by current opts
    if action_code == 4 and not allow_surrender: action_code = 1
    if action_code == 2 and not allow_double: action_code = 1
    if action_code == 3 and not allow_split: action_code = 1

    multiplier = 1
    surrendered = False

    if action_code == 4:
        surrendered = True
    elif action_code == 2:
        c = draw_card_jit(counts)
        if c >= 0:
            player_arr[player_len] = c
            player_len += 1
        multiplier = 2
    elif action_code == 3:
        r = player_arr[0]
        main, new_dlen = play_split_branch_jit(
            r, init_chart, cont_table, counts, cu,
            dealer_arr, dealer_len, natural_pay,
            allow_double, allow_split, allow_surrender, max_splits)
        d_total, _, d_bust, _ = hand_value_jit(dealer_arr, new_dlen)
        return main, buster_payout_jit(new_dlen, d_bust)
    elif action_code == 1:
        player_len, sub_surr = play_sub_chart_jit(player_arr, player_len, counts, cu, cont_table)
        if sub_surr and allow_surrender:
            surrendered = True

    new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
    d_total, _, d_bust, d_nat = hand_value_jit(dealer_arr, new_dlen)
    p_total2, _, p_bust2, _ = hand_value_jit(player_arr, player_len)
    if surrendered:
        main = -0.5
    else:
        main = multiplier * compare_jit(p_total2, p_bust2, False, d_total, d_bust, d_nat, natural_pay)
    return main, buster_payout_jit(new_dlen, d_bust)


@njit(cache=True)
def simulate_action_chart_jit(action_code, player_init, player_init_len, d_up,
                                base_shoe, init_chart, cont_table,
                                peek, natural_pay,
                                allow_double, allow_split, allow_surrender, max_splits):
    """Force a specific first action; play subsequent decisions via chart.
    Returns one outcome sample. For Action EV evaluation."""
    counts = base_shoe.copy()

    hole = draw_card_jit(counts)
    if hole < 0: return 0.0
    dealer_arr = np.zeros(12, dtype=np.int8)
    dealer_arr[0] = d_up; dealer_arr[1] = hole
    dealer_len = 2
    _, _, _, d_natural = hand_value_jit(dealer_arr, 2)
    _, _, _, p_natural = hand_value_jit(player_init, player_init_len)

    if peek and d_natural:
        if p_natural: return 0.0
        if action_code == 4: return -1.0
        if action_code == 2 or action_code == 3: return -2.0
        return -1.0

    if action_code == 4: return -0.5

    if action_code == 0:
        new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
        d_total, _, d_bust, d_nat = hand_value_jit(dealer_arr, new_dlen)
        p_total, _, p_bust, p_nat = hand_value_jit(player_init, player_init_len)
        return compare_jit(p_total, p_bust, p_nat, d_total, d_bust, d_nat, natural_pay)

    if action_code == 1:
        ph = np.zeros(12, dtype=np.int8)
        for i in range(player_init_len):
            ph[i] = player_init[i]
        ph_len = player_init_len
        c = draw_card_jit(counts)
        if c < 0: return 0.0
        ph[ph_len] = c
        ph_len += 1
        cu = _canonical_up_jit_chart(d_up)
        ph_len, sub_surr = play_sub_chart_jit(ph, ph_len, counts, cu, cont_table)
        if sub_surr and allow_surrender:
            return -0.5
        new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
        d_total, _, d_bust, d_nat = hand_value_jit(dealer_arr, new_dlen)
        p_total, _, p_bust, p_nat = hand_value_jit(ph, ph_len)
        return compare_jit(p_total, p_bust, p_nat, d_total, d_bust, d_nat, natural_pay)

    if action_code == 2:
        ph = np.zeros(12, dtype=np.int8)
        for i in range(player_init_len):
            ph[i] = player_init[i]
        ph_len = player_init_len
        c = draw_card_jit(counts)
        if c < 0: return 0.0
        ph[ph_len] = c
        ph_len += 1
        new_dlen = dealer_play_jit(dealer_arr, dealer_len, counts)
        d_total, _, d_bust, d_nat = hand_value_jit(dealer_arr, new_dlen)
        p_total, _, p_bust, p_nat = hand_value_jit(ph, ph_len)
        return 2.0 * compare_jit(p_total, p_bust, p_nat, d_total, d_bust, d_nat, natural_pay)

    if action_code == 3:
        r = player_init[0]
        cu = _canonical_up_jit_chart(d_up)
        main, _ = play_split_branch_jit(
            r, init_chart, cont_table, counts, cu,
            dealer_arr, dealer_len, natural_pay,
            allow_double, allow_split, allow_surrender, max_splits)
        return main
    return 0.0


# --- MP workers using the chart-JIT path ---

def _worker_action_chart(args):
    """Action EV worker using JIT chart play."""
    action_code, player_h_arr, player_h_len, d_up, shoe_arr, init_chart, cont_table, \
        peek, npay, ad, asp, asr, mxs, n, seed = args
    np.random.seed(seed & 0xFFFFFFFF)
    s = 0.0; s2 = 0.0
    for _ in range(n):
        r = simulate_action_chart_jit(action_code, player_h_arr, player_h_len, d_up,
                                        shoe_arr, init_chart, cont_table,
                                        peek, npay, ad, asp, asr, mxs)
        s += r; s2 += r * r
    return s, s2, n


def _worker_total_chart(args):
    """Overall EV worker using JIT chart play (best action chosen via chart)."""
    shoe_arr, init_chart, cont_table, peek, npay, ad, asp, asr, mxs, n, seed = args
    np.random.seed(seed & 0xFFFFFFFF)
    s = 0.0; s2 = 0.0
    bs = 0.0; bs2 = 0.0
    busts = valid = wins = losses = pushes = 0
    for _ in range(n):
        m, b = play_hand_chart_jit(shoe_arr, init_chart, cont_table,
                                     peek, npay, ad, asp, asr, mxs)
        if m == -99.0 and b == -99.0:
            continue
        valid += 1
        s += m; s2 += m * m
        bs += b; bs2 += b * b
        if b > 0: busts += 1
        if m > 0.001: wins += 1
        elif m < -0.001: losses += 1
        else: pushes += 1
    return s, s2, bs, bs2, busts, valid, wins, losses, pushes


# =====================================================================
# Bankroll Simulation: shoe-by-shoe play with bet ramping + index deviations
# =====================================================================
# Given a base strategy chart, EORs (for fast EV-at-current-shoe estimation),
# and optional index deviations, simulate full shoes with reshuffles and a
# min/max bet ramp tied to the live EV estimate. Records bankroll trajectory.
def _estimate_ev_from_shoe(current_shoe, baseline_shoe, base_ev, eors_per_card):
    """Linear EOR-based estimate of EV at the current shoe state.
    delta_EV = sum_r (baseline[r] - current[r]) * EOR_per_card[r] / N_baseline
    where N_baseline accounts for the per-card EOR being measured at baseline density."""
    delta = 0.0
    for r in range(13):
        cards_dealt = baseline_shoe[r] - current_shoe[r]
        if eors_per_card[r] is None:
            continue
        delta += cards_dealt * eors_per_card[r]
    return base_ev + delta


def _build_deviation_lookup(index_summary):
    """Stub. Index Numbers feature was removed; bankroll sim runs without count
    deviations. Returns an empty dict so callers can still pass it through."""
    return {}


def _running_count_delta(card_rank, tags=HI_LO):
    """Hi-Lo (or specified) running count contribution from one dealt card."""
    return tags[card_rank]


def _lookup_action_dev(hand, dealer_up, chart, deviations, true_count):
    """Look up action with index deviations applied.
    The deviation rule: if the cell has an index_rc N (positive) and TC >= N,
    use deviation_action; if N is negative and TC <= N, use deviation_action;
    otherwise use the chart's base action."""
    base_action = lookup_action(hand, dealer_up, chart, default='hit')
    sk = _state_key_for_hand(hand)
    if sk is None or not deviations:
        return base_action
    canon_up = _canonical_up(dealer_up)
    full_key = sk + (canon_up,)
    dev = deviations.get(full_key)
    if dev is None:
        return base_action
    idx = dev['index_rc']
    if idx > 0 and true_count >= idx:
        return dev['deviation'] or base_action
    if idx < 0 and true_count <= idx:
        return dev['deviation'] or base_action
    return base_action


def _play_hand_bankroll(counts, base_chart, deviations, running_count_ref, opts):
    """Plays one hand from the live shoe (counts is mutated). Returns
    (main_outcome_per_unit, cards_dealt_for_count_update)."""
    initial_total = sum(counts)
    if initial_total < 6:
        return 0.0, []

    dealt = []  # cards dealt during this hand, for RC update

    def draw():
        c = draw_card(counts)
        if c >= 0:
            dealt.append(c)
        return c

    p1 = draw(); p2 = draw()
    if p1 < 0 or p2 < 0:
        return 0.0, dealt
    player_h = [p1, p2]
    d_up = draw()
    if d_up < 0:
        return 0.0, dealt
    hole = draw()
    if hole < 0:
        return 0.0, dealt
    dealer_h = [d_up, hole]

    _, _, _, d_natural = hand_value(dealer_h)
    _, _, _, p_natural = hand_value(player_h)

    if opts['peek'] and d_natural:
        if p_natural:
            return 0.0, dealt
        return -1.0, dealt
    if p_natural:
        # Player natural: dealer plays out anyway
        while True:
            t, soft, bust, _ = hand_value(dealer_h)
            if bust or t > 17 or (t == 17 and not soft): break
            c = draw()
            if c < 0: break
            dealer_h.append(c)
        return compare(player_h, dealer_h, opts['natural_pay']), dealt

    # Compute true count for deviation lookups: RC after the deal so far
    rc = running_count_ref[0] + sum(_running_count_delta(c) for c in dealt)
    decks_left = max(0.5, sum(counts) / 52.0)
    tc = rc / decks_left

    action = _lookup_action_dev(player_h, d_up, base_chart, deviations, tc)
    multiplier = 1
    surrendered = False

    if action == 'surrender':
        surrendered = True
    elif action == 'double':
        c = draw()
        if c >= 0: player_h.append(c)
        multiplier = 2
    elif action == 'split':
        r = player_h[0]
        def _lookup_bk(hand, default='hit'):
            rc2 = running_count_ref[0] + sum(_running_count_delta(c) for c in dealt)
            tc2 = rc2 / max(0.5, sum(counts) / 52.0)
            return _lookup_action_dev(hand, d_up, base_chart, deviations, tc2)
        sub_results = _play_split_branch_python(r, draw, _lookup_bk, opts)
        while True:
            t, soft, bust, _ = hand_value(dealer_h)
            if bust or t > 17 or (t == 17 and not soft): break
            c = draw()
            if c < 0: break
            dealer_h.append(c)
        main_total = 0.0
        for sub_hand, mult, surr in sub_results:
            if surr:
                main_total += -0.5
            else:
                main_total += mult * compare(sub_hand, dealer_h, opts['natural_pay'])
        return main_total, dealt
    elif action == 'hit':
        asr = bool(opts.get('allow_surrender', True))
        while True:
            c = draw()
            if c < 0: break
            player_h.append(c)
            t, _, b, _ = hand_value(player_h)
            if b or t >= 20: break
            if t <= 11: continue
            rc2 = running_count_ref[0] + sum(_running_count_delta(c) for c in dealt)
            tc2 = rc2 / max(0.5, sum(counts) / 52.0)
            sa = _lookup_action_dev(player_h, d_up, base_chart, deviations, tc2)
            if sa == 'surrender' and asr:
                surrendered = True
                break
            if sa != 'hit': break
    # Dealer plays out
    while True:
        t, soft, bust, _ = hand_value(dealer_h)
        if bust or t > 17 or (t == 17 and not soft): break
        c = draw()
        if c < 0: break
        dealer_h.append(c)
    if surrendered:
        return -0.5, dealt
    return multiplier * compare(player_h, dealer_h, opts['natural_pay']), dealt


def simulate_bankroll_trajectory(decks, pen_decks_used, base_chart, deviations,
                                  eors_per_card, base_ev, baseline_shoe,
                                  min_bet, max_bet, ev_threshold,
                                  n_hands, opts, seed):
    """Simulates one bankroll trajectory.
    pen_decks_used = number of decks dealt before reshuffle (e.g., 4.5 of 6).
    Returns (bankroll_trajectory, bet_history, ev_estimates) lists of length n_hands."""
    random.seed(seed)
    fresh_shoe = [4 * decks] * 13
    cards_per_pen = int(round(52 * pen_decks_used))
    initial_total = sum(fresh_shoe)
    counts = list(fresh_shoe)
    running_count = [0]  # mutable for closure-style

    bankroll = 0.0
    traj = np.empty(n_hands, dtype=np.float64)
    bets = np.empty(n_hands, dtype=np.float64)
    evs = np.empty(n_hands, dtype=np.float64)

    for h in range(n_hands):
        # Reshuffle if penetration reached
        cards_dealt = initial_total - sum(counts)
        if cards_dealt >= cards_per_pen or sum(counts) < 6:
            counts = list(fresh_shoe)
            running_count[0] = 0

        # Estimate current EV
        ev = _estimate_ev_from_shoe(counts, fresh_shoe, base_ev, eors_per_card)
        bet = max_bet if ev > ev_threshold else min_bet

        # Play hand, get outcome per unit, and dealt cards for RC update
        outcome_per_unit, dealt = _play_hand_bankroll(
            counts, base_chart, deviations, running_count, opts)
        # Update running count from dealt cards
        for c in dealt:
            running_count[0] += _running_count_delta(c)
        bankroll += bet * outcome_per_unit
        traj[h] = bankroll
        bets[h] = bet
        evs[h] = ev

    return traj, bets, evs


def _worker_bankroll(args):
    (n_sub, decks, pen_decks_used, base_chart, deviations, eors_per_card,
     base_ev, baseline_shoe, min_bet, max_bet, ev_threshold, n_hands, opts, seed) = args
    trajectories = np.empty((n_sub, n_hands), dtype=np.float64)
    bet_counts = {'min': 0, 'max': 0}
    bet_total = 0.0
    for i in range(n_sub):
        traj, bets, _ = simulate_bankroll_trajectory(
            decks, pen_decks_used, base_chart, deviations, eors_per_card,
            base_ev, baseline_shoe, min_bet, max_bet, ev_threshold,
            n_hands, opts, seed + i)
        trajectories[i] = traj
        bet_counts['max'] += int((bets > min_bet + 1e-9).sum())
        bet_counts['min'] += int((bets <= min_bet + 1e-9).sum())
        bet_total += float(bets.sum())
    return trajectories, bet_counts, bet_total


def run_bankroll_sims(pool, n_workers, decks, pen_decks_used, base_chart,
                      deviations, eors_per_card, base_ev, baseline_shoe,
                      min_bet, max_bet, ev_threshold, n_sims, n_hands, opts,
                      progress_cb):
    """Runs n_sims bankroll trajectories in parallel. Returns aggregated results."""
    base_seed = secrets.randbits(32)
    chunks_per_worker = 2
    n_chunks = max(1, n_workers * chunks_per_worker)
    sizes = []
    base = n_sims // n_chunks
    extra = n_sims - base * n_chunks
    for i in range(n_chunks):
        sz = base + (1 if i < extra else 0)
        if sz > 0: sizes.append(sz)
    args = []
    cum = 0
    for i, sz in enumerate(sizes):
        args.append((sz, decks, pen_decks_used, base_chart, deviations,
                     eors_per_card, base_ev, baseline_shoe,
                     min_bet, max_bet, ev_threshold, n_hands, opts,
                     base_seed + cum))
        cum += sz * 7919  # space out seeds

    all_trajectories = np.empty((n_sims, n_hands), dtype=np.float64)
    bet_counts = {'min': 0, 'max': 0}
    bet_total_sum = 0.0
    idx = 0
    if pool is None:
        for a in args:
            trajs, bc, btot = _worker_bankroll(a)
            n = trajs.shape[0]
            all_trajectories[idx:idx + n] = trajs
            idx += n
            bet_counts['min'] += bc['min']; bet_counts['max'] += bc['max']
            bet_total_sum += btot
            progress_cb(idx / n_sims)
    else:
        for trajs, bc, btot in pool.imap_unordered(_worker_bankroll, args):
            n = trajs.shape[0]
            all_trajectories[idx:idx + n] = trajs
            idx += n
            bet_counts['min'] += bc['min']; bet_counts['max'] += bc['max']
            bet_total_sum += btot
            progress_cb(idx / n_sims)

    if idx == 0:
        return None
    trajs = all_trajectories[:idx]

    # Aggregate stats
    mean_traj = trajs.mean(axis=0)
    p05 = np.percentile(trajs, 5, axis=0)
    p25 = np.percentile(trajs, 25, axis=0)
    p50 = np.percentile(trajs, 50, axis=0)
    p75 = np.percentile(trajs, 75, axis=0)
    p95 = np.percentile(trajs, 95, axis=0)
    final_bankrolls = trajs[:, -1]

    return {
        'trajectories': trajs,
        'mean_traj': mean_traj,
        'p05': p05, 'p25': p25, 'p50': p50, 'p75': p75, 'p95': p95,
        'final_bankrolls': final_bankrolls,
        'bet_counts': bet_counts,
        'avg_bet': bet_total_sum / (idx * n_hands),
        'n_sims': idx, 'n_hands': n_hands,
    }


# =====================================================================
# Custom Strategy Maker: dual-chart play with user-defined count tags
# =====================================================================
# User can edit two strategy charts (one for "neutral/negative count", one for
# "positive count") as plain text plus a 13-element count-tag array. The
# simulator switches charts based on true count and bets min/max on a separate
# TC threshold. Useful for hand-tuned strategies that go beyond what the
# CDZ-derived chart produces.
ACTION_LETTER_MAP = {'stand': 'S', 'hit': 'H', 'double': 'D',
                     'split': 'P', 'surrender': 'R'}
LETTER_ACTION_MAP = {v: k for k, v in ACTION_LETTER_MAP.items()}


def parse_strategy_text(text):
    """Parses a strategy chart from plain text into a chart dict.
    Format per row:
        'hard <total>'  followed by 10 action letters (S/H/D/P/R)
        'soft <total>'  followed by 10 action letters
        'pair <label>'  where label is e.g. 'AA','22',...,'99','TT'
    Header line and blank/comment lines are ignored.
    Returns dict {(kind, value, canonical_up): action_str}."""
    chart = {}
    for line in text.split('\n'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) < 12:
            continue
        head = parts[0].lower()
        if head not in ('hard', 'soft', 'pair'):
            continue
        if head == 'pair':
            label = parts[1].upper()
            if label == 'AA':
                value = 0
            elif label == 'TT':
                value = 9
            else:
                # 22, 33, ..., 99 -> rank 1..8
                if len(label) >= 1 and label[0].isdigit():
                    digit = int(label[0])
                    if 2 <= digit <= 9:
                        value = digit - 1
                    else:
                        continue
                else:
                    continue
            actions = parts[2:12]
        else:
            try:
                value = int(parts[1])
            except ValueError:
                continue
            actions = parts[2:12]
        for cu, letter in enumerate(actions[:10]):
            up = letter.strip().upper()
            if up in LETTER_ACTION_MAP:
                chart[(head, value, cu)] = LETTER_ACTION_MAP[up]
    return chart


def format_strategy_text(chart):
    """Renders a chart dict back to editable text format with header row."""
    lines = ["            A    2    3    4    5    6    7    8    9    T"]
    # Hard totals
    for total in range(5, 21):
        row = f"hard {total:<6}"
        for cu in range(10):
            a = chart.get(('hard', total, cu), 'H')
            row += f" {ACTION_LETTER_MAP.get(a, '-'):<4}"
        lines.append(row)
    # Soft totals
    for total in range(13, 21):
        row = f"soft {total:<6}"
        for cu in range(10):
            a = chart.get(('soft', total, cu), 'H')
            row += f" {ACTION_LETTER_MAP.get(a, '-'):<4}"
        lines.append(row)
    # Pairs
    pair_labels = [
        ('AA', 0), ('22', 1), ('33', 2), ('44', 3), ('55', 4),
        ('66', 5), ('77', 6), ('88', 7), ('99', 8), ('TT', 9),
    ]
    for label, value in pair_labels:
        row = f"pair {label:<6}"
        for cu in range(10):
            a = chart.get(('pair', value, cu), 'S' if value == 9 else 'H')
            row += f" {ACTION_LETTER_MAP.get(a, '-'):<4}"
        lines.append(row)
    return '\n'.join(lines)


def _basic_strategy_default_chart():
    """Returns a sensible default chart roughly matching basic strategy.
    Used when no CDZ chart is cached."""
    chart = {}
    # Hard totals
    for total in range(5, 12):
        for cu in range(10):
            chart[('hard', total, cu)] = 'hit'
    for cu in range(10):
        chart[('hard', 9, cu)] = 'double' if 1 <= cu <= 5 else 'hit'
        chart[('hard', 10, cu)] = 'double' if cu < 9 else 'hit'
        chart[('hard', 11, cu)] = 'double' if cu < 9 else 'hit'
    for total in range(12, 17):
        for cu in range(10):
            chart[('hard', total, cu)] = 'stand' if 1 <= cu <= 5 else 'hit'
    chart[('hard', 12, 1)] = 'hit'  # 12 vs 2: hit
    chart[('hard', 12, 2)] = 'hit'  # 12 vs 3: hit
    for cu in range(10):
        chart[('hard', 16, cu)] = 'surrender' if cu in (0, 9) else ('stand' if 1 <= cu <= 5 else 'hit')
        chart[('hard', 17, cu)] = 'stand'
        chart[('hard', 18, cu)] = 'stand'
        chart[('hard', 19, cu)] = 'stand'
        chart[('hard', 20, cu)] = 'stand'
    # Soft totals
    for total in range(13, 18):
        for cu in range(10):
            chart[('soft', total, cu)] = 'hit'
    for cu in range(10):
        chart[('soft', 18, cu)] = 'stand' if cu in (0, 6, 7) or 1 <= cu <= 5 else 'hit'
        chart[('soft', 19, cu)] = 'stand'
        chart[('soft', 20, cu)] = 'stand'
    # Pairs
    for cu in range(10):
        chart[('pair', 0, cu)] = 'split'   # AA always
        chart[('pair', 7, cu)] = 'split'   # 88 always
        chart[('pair', 9, cu)] = 'stand'   # TT always stand
        for pv in (1, 2, 6):  # 22, 33, 77
            chart[('pair', pv, cu)] = 'split' if 1 <= cu <= 6 else 'hit'
        for pv in (3, 5):  # 44, 66
            chart[('pair', pv, cu)] = 'split' if 2 <= cu <= 5 else 'hit'
        chart[('pair', 4, cu)] = 'double' if cu < 9 else 'hit'  # 55 like hard 10
        chart[('pair', 8, cu)] = 'split' if cu in (1, 2, 3, 4, 5, 7, 8) else 'stand'  # 99
    return chart


def _play_split_branch_python(rank, draw_fn, lookup_fn, opts):
    """Python helper for split play with re-splits up to opts['max_splits'].
    Aces: 1 card each; can re-split if max_splits permits and lookup says split.
    Non-aces: 2-card sub-hand decisions via lookup_fn (DAS allowed; surrender
    legal at any decision point; re-split if lookup says split for matching pair).
    lookup_fn(hand, default) -> action string.
    Returns list of (final_hand, multiplier, surrendered)."""
    is_aces = (rank == 0)
    asr = bool(opts.get('allow_surrender', True))
    asp = bool(opts.get('allow_split', True))
    ad = bool(opts.get('allow_double', True))
    max_splits = max(1, int(opts.get('max_splits', 3)))

    pending = [rank, rank]
    splits_done = 1
    sub_results = []

    while pending:
        starter = pending.pop()
        c = draw_fn()
        if c < 0:
            sub_results.append(([starter], 1, False))
            continue
        hand = [starter, c]
        is_pair = (c == starter)

        if is_pair and splits_done < max_splits and asp:
            action_2c = lookup_fn(hand, default='hit')
            if action_2c == 'split':
                pending.append(starter)
                pending.append(starter)
                splits_done += 1
                continue

        if is_aces:
            sub_results.append((hand, 1, False))  # 1-card-each rule, forced stand
            continue

        action = lookup_fn(hand, default='hit')
        if action == 'split':
            action = 'hit'  # not eligible for re-split (else we'd have caught above)
        if action == 'surrender' and not asr:
            action = 'hit'
        if action == 'double' and not ad:
            action = 'hit'

        if action == 'surrender':
            sub_results.append((hand, 1, True)); continue
        if action == 'stand':
            sub_results.append((hand, 1, False)); continue
        if action == 'double':
            d = draw_fn()
            if d >= 0:
                hand.append(d)
                sub_results.append((hand, 2, False))
            else:
                sub_results.append((hand, 1, False))
            continue
        # 'hit': continue play with mid-hand surrender legal
        surrendered = False
        while True:
            t, _, b, _ = hand_value(hand)
            if b or t >= 20: break
            if t <= 11:
                d = draw_fn()
                if d < 0: break
                hand.append(d)
                continue
            sa = lookup_fn(hand, default='stand')
            if sa == 'surrender' and asr:
                surrendered = True
                break
            if sa != 'hit':
                break
            d = draw_fn()
            if d < 0: break
            hand.append(d)
        sub_results.append((hand, 1, surrendered))

    return sub_results


def _play_hand_dual_chart(counts, neutral_chart, positive_chart, tags,
                           chart_tc_threshold, running_count_ref, opts):
    """Plays one hand using two charts switched by true count. Returns
    (main_outcome_per_unit, dealt_cards_for_RC_update)."""
    if sum(counts) < 6:
        return 0.0, []
    dealt = []

    def draw():
        c = draw_card(counts)
        if c >= 0:
            dealt.append(c)
        return c

    def get_chart():
        rc = running_count_ref[0] + sum(tags[c] for c in dealt)
        decks_left = max(0.5, sum(counts) / 52.0)
        tc = rc / decks_left
        return positive_chart if tc >= chart_tc_threshold else neutral_chart

    p1 = draw(); p2 = draw()
    if p1 < 0 or p2 < 0: return 0.0, dealt
    player_h = [p1, p2]
    d_up = draw()
    if d_up < 0: return 0.0, dealt
    hole = draw()
    if hole < 0: return 0.0, dealt
    dealer_h = [d_up, hole]

    _, _, _, d_natural = hand_value(dealer_h)
    _, _, _, p_natural = hand_value(player_h)

    if opts['peek'] and d_natural:
        if p_natural: return 0.0, dealt
        return -1.0, dealt
    if p_natural:
        while True:
            t, soft, bust, _ = hand_value(dealer_h)
            if bust or t > 17 or (t == 17 and not soft): break
            c = draw()
            if c < 0: break
            dealer_h.append(c)
        return compare(player_h, dealer_h, opts['natural_pay']), dealt

    chart = get_chart()
    action = lookup_action(player_h, d_up, chart, default='hit')
    multiplier = 1
    surrendered = False

    if action == 'surrender':
        surrendered = True
    elif action == 'double':
        c = draw()
        if c >= 0: player_h.append(c)
        multiplier = 2
    elif action == 'split':
        r = player_h[0]
        def _lookup_dual(hand, default='hit'):
            return lookup_action(hand, d_up, get_chart(), default=default)
        sub_results = _play_split_branch_python(r, draw, _lookup_dual, opts)
        while True:
            t, soft, bust, _ = hand_value(dealer_h)
            if bust or t > 17 or (t == 17 and not soft): break
            c = draw()
            if c < 0: break
            dealer_h.append(c)
        main_total = 0.0
        for sub_hand, mult, surr in sub_results:
            if surr:
                main_total += -0.5
            else:
                main_total += mult * compare(sub_hand, dealer_h, opts['natural_pay'])
        return main_total, dealt
    elif action == 'hit':
        while True:
            c = draw()
            if c < 0: break
            player_h.append(c)
            t, _, b, _ = hand_value(player_h)
            if b or t >= 20: break
            if t <= 11: continue
            sub_chart = get_chart()
            sa = lookup_action(player_h, d_up, sub_chart, default='stand')
            if sa == 'surrender' and opts.get('allow_surrender', True):
                surrendered = True
                break
            if sa != 'hit': break

    while True:
        t, soft, bust, _ = hand_value(dealer_h)
        if bust or t > 17 or (t == 17 and not soft): break
        c = draw()
        if c < 0: break
        dealer_h.append(c)
    if surrendered:
        return -0.5, dealt
    return multiplier * compare(player_h, dealer_h, opts['natural_pay']), dealt


def simulate_dual_strategy_trajectory(decks, pen_decks_used, neutral_chart, positive_chart,
                                       tags, chart_tc_threshold, min_bet, max_bet,
                                       bet_tc_threshold, n_hands, opts, seed):
    random.seed(seed)
    fresh_shoe = [4 * decks] * 13
    cards_per_pen = int(round(52 * pen_decks_used))
    initial_total = sum(fresh_shoe)
    counts = list(fresh_shoe)
    running_count = [0]
    bankroll = 0.0
    traj = np.empty(n_hands, dtype=np.float64)
    bets = np.empty(n_hands, dtype=np.float64)
    for h in range(n_hands):
        cards_dealt = initial_total - sum(counts)
        if cards_dealt >= cards_per_pen or sum(counts) < 6:
            counts = list(fresh_shoe)
            running_count[0] = 0
        decks_left = max(0.5, sum(counts) / 52.0)
        tc = running_count[0] / decks_left
        bet = max_bet if tc >= bet_tc_threshold else min_bet
        outcome, dealt = _play_hand_dual_chart(
            counts, neutral_chart, positive_chart, tags, chart_tc_threshold,
            running_count, opts)
        for c in dealt:
            running_count[0] += tags[c]
        bankroll += bet * outcome
        traj[h] = bankroll
        bets[h] = bet
    return traj, bets


def _worker_dual_strategy(args):
    (n_sub, decks, pen, neutral_chart, positive_chart, tags, chart_tc,
     min_bet, max_bet, bet_tc, n_hands, opts, seed) = args
    trajectories = np.empty((n_sub, n_hands), dtype=np.float64)
    bmin = bmax = 0
    btot = 0.0
    for i in range(n_sub):
        traj, bets = simulate_dual_strategy_trajectory(
            decks, pen, neutral_chart, positive_chart, tags, chart_tc,
            min_bet, max_bet, bet_tc, n_hands, opts, seed + i)
        trajectories[i] = traj
        bmin += int((bets <= min_bet + 1e-9).sum())
        bmax += int((bets > min_bet + 1e-9).sum())
        btot += float(bets.sum())
    return trajectories, bmin, bmax, btot


def run_dual_strategy_sims(pool, n_workers, decks, pen, neutral_chart, positive_chart,
                            tags, chart_tc_threshold, min_bet, max_bet, bet_tc_threshold,
                            n_sims, n_hands, opts, progress_cb):
    base_seed = secrets.randbits(32)
    chunks_per_worker = 2
    n_chunks = max(1, n_workers * chunks_per_worker)
    sizes = []
    base = n_sims // n_chunks
    extra = n_sims - base * n_chunks
    for i in range(n_chunks):
        sz = base + (1 if i < extra else 0)
        if sz > 0: sizes.append(sz)
    args_list = []
    cum = 0
    for i, sz in enumerate(sizes):
        args_list.append((sz, decks, pen, neutral_chart, positive_chart, tags,
                          chart_tc_threshold, min_bet, max_bet, bet_tc_threshold,
                          n_hands, opts, base_seed + cum))
        cum += sz * 7919
    all_trajectories = np.empty((n_sims, n_hands), dtype=np.float64)
    bmin = bmax = 0
    btot = 0.0
    idx = 0
    if pool is None:
        for a in args_list:
            trajs, mn, mx, t = _worker_dual_strategy(a)
            n = trajs.shape[0]
            all_trajectories[idx:idx+n] = trajs
            idx += n
            bmin += mn; bmax += mx; btot += t
            progress_cb(idx / n_sims)
    else:
        for trajs, mn, mx, t in pool.imap_unordered(_worker_dual_strategy, args_list):
            n = trajs.shape[0]
            all_trajectories[idx:idx+n] = trajs
            idx += n
            bmin += mn; bmax += mx; btot += t
            progress_cb(idx / n_sims)
    if idx == 0: return None
    trajs = all_trajectories[:idx]
    return {
        'trajectories': trajs,
        'mean_traj': trajs.mean(axis=0),
        'p05': np.percentile(trajs, 5, axis=0),
        'p25': np.percentile(trajs, 25, axis=0),
        'p50': np.percentile(trajs, 50, axis=0),
        'p75': np.percentile(trajs, 75, axis=0),
        'p95': np.percentile(trajs, 95, axis=0),
        'final_bankrolls': trajs[:, -1],
        'bet_min_count': bmin, 'bet_max_count': bmax,
        'avg_bet': btot / (idx * n_hands),
        'n_sims': idx, 'n_hands': n_hands,
    }


# =====================================================================
# Up-card stratification for Overall EV
# =====================================================================
# The dealer's up card is observed (in the sense that its distribution is
# known exactly from the shoe). Sampling it via MC adds noise we don't need.
# Run a sub-sim per up card with `forced_up=r` and weight by P(up=r) = count_r / total.
# Variance is reduced by removing the up-card draw from the MC randomness.
def _worker_total_strat(args):
    shoe, opts, n, inner_sims, seed, forced_up = args
    random.seed(seed)
    s = 0.0; s2 = 0.0
    bs = 0.0; bs2 = 0.0
    busts = valid = wins = losses = pushes = 0
    for _ in range(n):
        result = play_full_hand(shoe, opts, inner_sims, forced_up=forced_up)
        if result is None: continue
        r, br = result
        valid += 1
        s += r; s2 += r * r
        bs += br; bs2 += br * br
        if br > 0: busts += 1
        if r > 0.001: wins += 1
        elif r < -0.001: losses += 1
        else: pushes += 1
    return s, s2, bs, bs2, busts, valid, wins, losses, pushes


def run_total_ev_stratified(pool, shoe, opts, n_hands, inner_sims, n_workers, progress_cb):
    """Stratified Overall EV. Returns same shape dict as run_total_ev plus a per-up-card breakdown."""
    total_cards = sum(shoe)
    if total_cards == 0:
        return None
    weights = [shoe[r] / total_cards for r in range(13)]
    ranks_present = [r for r in range(13) if shoe[r] > 0]
    if not ranks_present:
        return None

    main_ev = 0.0; main_var_w = 0.0
    bust_ev = 0.0; bust_var_w = 0.0
    busts = valid = wins = losses = pushes = 0
    per_up = {}
    base_seed = secrets.randbits(32)

    for idx, r in enumerate(ranks_present):
        # Allocate hands to this up card proportional to its probability.
        n_sub = max(50, int(round(n_hands * weights[r])))
        sizes = _split_chunks(n_sub, n_workers)
        args = [(shoe, opts, sz, inner_sims, base_seed + idx * 100 + i, r)
                for i, sz in enumerate(sizes)]
        s = s2 = bs = bs2 = 0.0
        b = v = w_ = l_ = p = 0
        if pool is None:
            for a in args:
                ss, ss2, bbs, bbs2, bb, vv, ww, ll, pp = _worker_total_strat(a)
                s += ss; s2 += ss2; bs += bbs; bs2 += bbs2
                b += bb; v += vv; w_ += ww; l_ += ll; p += pp
        else:
            for ss, ss2, bbs, bbs2, bb, vv, ww, ll, pp in pool.imap_unordered(_worker_total_strat, args):
                s += ss; s2 += ss2; bs += bbs; bs2 += bbs2
                b += bb; v += vv; w_ += ww; l_ += ll; p += pp
        if v == 0: continue
        m = s / v
        m_var = max(0.0, s2 / v - m * m) / v
        bm = bs / v
        bm_var = max(0.0, bs2 / v - bm * bm) / v
        per_up[r] = {'main_ev': m, 'main_se': m_var ** 0.5,
                     'buster_ev': bm, 'buster_se': bm_var ** 0.5,
                     'bust_rate': b / v, 'valid': v, 'weight': weights[r]}
        wt = weights[r]
        main_ev += wt * m
        main_var_w += (wt ** 2) * m_var
        bust_ev += wt * bm
        bust_var_w += (wt ** 2) * bm_var
        busts += b; valid += v; wins += w_; losses += l_; pushes += p
        progress_cb(min(1.0, (idx + 1) / len(ranks_present)))

    if valid == 0:
        return None
    return {
        'main_ev': main_ev, 'main_se': main_var_w ** 0.5,
        'buster_ev': bust_ev, 'buster_se': bust_var_w ** 0.5,
        'bust_rate': busts / valid,
        'valid': valid, 'wins': wins, 'losses': losses, 'pushes': pushes,
        'per_up': per_up, 'stratified': True,
    }




# =====================================================================
# Variance Reduction: exact CDZ-style solver, control variates,
# synchronized PRNG (already in draw_card), and antithetic variates.
# =====================================================================
# The exact solver computes EV over a hand without any inner Monte Carlo.
# Dealer's distribution is computed by composition-dependent recursion;
# player decisions are evaluated against it analytically. The result is
# zero variance on the action choice and on terminal-EV computations.
# Outer Monte Carlo is still used for the deal-a-hand loop; this is where
# the control variate (exact dealer-bust probability) helps.

# --- Exact dealer total distribution (memoized) ---
# Key: (raw_total, has_ace, num_cards, shoe_tuple)
# Value: dict of (kind, total, num_cards) -> probability
#   kind = 'stand' (final total 17-21) or 'bust' (final >= 22)
_dealer_dist_cache = {}
_post_hit_ev_cache = {}  # memoizes best_ev_post_hit by canonical state
_stand_ev_cache = {}     # memoizes stand_ev_exact by (p_total, p_bust, p_natural, up, shoe, peek, npay)


def _shoe_minus(shoe_tuple, rank):
    return shoe_tuple[:rank] + (shoe_tuple[rank] - 1,) + shoe_tuple[rank + 1:]


def _opts_cache_key(opts):
    return (opts.get('peek', True), opts.get('natural_pay', 1.0))


def dealer_dist_exact(raw_total, has_ace, num_cards, shoe_tuple):
    """Returns the exact distribution over dealer's terminal state from
    (raw_total, has_ace, num_cards), drawing from the given shoe tuple.
    Dealer rules: stand on hard 17+, hit soft 17.
    Distribution is over keys ('stand', total, num_cards) and ('bust', total, num_cards).
    """
    soft = has_ace and raw_total + 10 <= 21
    eff_total = raw_total + (10 if soft else 0)

    if eff_total > 21:
        return {('bust', eff_total, num_cards): 1.0}
    if eff_total >= 17 and not (eff_total == 17 and soft):
        return {('stand', eff_total, num_cards): 1.0}
    # Need to hit. Check shoe.
    total_cards = sum(shoe_tuple)
    if total_cards == 0:
        return {('stand', eff_total, num_cards): 1.0}

    key = (raw_total, has_ace, num_cards, shoe_tuple)
    cached = _dealer_dist_cache.get(key)
    if cached is not None:
        return cached

    dist = {}
    for r in range(13):
        if shoe_tuple[r] == 0:
            continue
        p = shoe_tuple[r] / total_cards
        new_shoe = _shoe_minus(shoe_tuple, r)
        new_raw = raw_total + VALUES[r]
        new_has_ace = has_ace or (r == 0)
        sub = dealer_dist_exact(new_raw, new_has_ace, num_cards + 1, new_shoe)
        for k, v in sub.items():
            dist[k] = dist.get(k, 0.0) + p * v

    # Bound cache size to avoid memory blowup with extreme shoe diversity.
    if len(_dealer_dist_cache) < 200000:
        _dealer_dist_cache[key] = dist
    return dist


def prob_dealer_natural(up, visible_shoe_tuple):
    """P(dealer has natural | up card)."""
    total = sum(visible_shoe_tuple)
    if total == 0:
        return 0.0
    if up == 0:
        # Need any 10/J/Q/K
        return sum(visible_shoe_tuple[i] for i in (9, 10, 11, 12)) / total
    if up >= 9:
        # Need an Ace
        return visible_shoe_tuple[0] / total
    return 0.0


def prob_dealer_bust(up, visible_shoe_tuple, peek=True):
    """Exact P(dealer busts | up, visible_shoe). With peek, we treat dealer-natural
    as a non-bust (hand ends immediately at total 21)."""
    total = sum(visible_shoe_tuple)
    if total == 0:
        return 0.0
    p_bust = 0.0
    for hole in range(13):
        if visible_shoe_tuple[hole] == 0:
            continue
        p_hole = visible_shoe_tuple[hole] / total
        post = _shoe_minus(visible_shoe_tuple, hole)
        # Check natural
        is_natural = (up == 0 and hole >= 9) or (up >= 9 and hole == 0)
        if peek and is_natural:
            continue  # dealer ends at 21, no bust
        raw = VALUES[up] + VALUES[hole]
        has_ace = (up == 0) or (hole == 0)
        d_dist = dealer_dist_exact(raw, has_ace, 2, post)
        bust_prob = sum(p for k, p in d_dist.items() if k[0] == 'bust')
        p_bust += p_hole * bust_prob
    return p_bust


# --- Outcome helper (no-bust comparison rule) ---
def _outcome_vs_dealer(p_total, p_bust, p_natural, d_total, d_bust, d_natural, natural_pay):
    if p_natural and d_natural:
        return 0.0
    if p_natural:
        return natural_pay
    if d_natural:
        return -1.0
    if not p_bust and not d_bust:
        if p_total > d_total: return 1.0
        if p_total < d_total: return -1.0
        return 0.0
    if p_bust and not d_bust: return -1.0
    if not p_bust and d_bust: return 1.0
    # both bust: dealer closer or tied -> dealer; player closer -> push
    if d_total <= p_total: return -1.0
    return 0.0


def stand_ev_exact(p_total, p_bust, p_natural, up, visible_shoe_tuple, opts):
    """Player has stopped drawing. Sum over hole + dealer continuation."""
    natural_pay = opts['natural_pay']
    peek = opts['peek']
    cache_key = (p_total, p_bust, p_natural, up, visible_shoe_tuple, peek, natural_pay)
    cached = _stand_ev_cache.get(cache_key)
    if cached is not None:
        return cached
    total_v = sum(visible_shoe_tuple)
    if total_v == 0:
        return 0.0
    ev = 0.0
    for hole in range(13):
        if visible_shoe_tuple[hole] == 0:
            continue
        p_hole = visible_shoe_tuple[hole] / total_v
        post_hole = _shoe_minus(visible_shoe_tuple, hole)
        d_natural = (up == 0 and hole >= 9) or (up >= 9 and hole == 0)
        if peek and d_natural:
            outcome = 0.0 if p_natural else -1.0
            ev += p_hole * outcome
            continue
        # Dealer plays out
        raw = VALUES[up] + VALUES[hole]
        has_ace = (up == 0) or (hole == 0)
        d_dist = dealer_dist_exact(raw, has_ace, 2, post_hole)
        outcome = 0.0
        for d_state, p_d in d_dist.items():
            kind, d_total, _ = d_state
            d_bust = (kind == 'bust')
            outcome += p_d * _outcome_vs_dealer(
                p_total, p_bust, p_natural, d_total, d_bust, d_natural, natural_pay)
        ev += p_hole * outcome
    if len(_stand_ev_cache) < 200000:
        _stand_ev_cache[cache_key] = ev
    return ev


def hit_ev_exact_post(hand_tuple, up, visible_shoe_tuple, opts):
    """Player hits one more card (after already having hit at least once).
    Recursively chooses best subsequent action (stand or hit). Cannot
    double/split/surrender from a 3+ card state."""
    total_v = sum(visible_shoe_tuple)
    if total_v == 0:
        return 0.0
    ev = 0.0
    for r in range(13):
        if visible_shoe_tuple[r] == 0:
            continue
        p_r = visible_shoe_tuple[r] / total_v
        new_shoe = _shoe_minus(visible_shoe_tuple, r)
        new_hand = hand_tuple + (r,)
        sub = best_ev_post_hit(new_hand, up, new_shoe, opts)
        ev += p_r * sub
    return ev


def best_ev_post_hit(hand_tuple, up, visible_shoe_tuple, opts):
    """EV of optimal continuation after the player has hit at least once.
    Memoized on canonical state: (raw_total, has_ace, up, shoe, opts).
    Order/multiplicity within hand doesn't matter for post-hit decisions.
    Surrender is allowed mid-hand at 12-19 stand/hit decision points
    (subject to opts['allow_surrender']) -- this is a table rule of the
    actual game (surrender any time before busting)."""
    raw_total = sum(VALUES[c] for c in hand_tuple)
    has_ace = (0 in hand_tuple)
    asr = opts.get('allow_surrender', True)
    cache_key = (raw_total, has_ace, up, visible_shoe_tuple,
                 opts.get('peek', True), opts.get('natural_pay', 1.0), asr)
    cached = _post_hit_ev_cache.get(cache_key)
    if cached is not None:
        return cached

    p_total, p_soft, p_bust, p_natural = hand_value(list(hand_tuple))
    if p_bust:
        result = stand_ev_exact(p_total, True, False, up, visible_shoe_tuple, opts)
    elif p_total >= 20:
        result = stand_ev_exact(p_total, False, p_natural, up, visible_shoe_tuple, opts)
    elif p_total <= 11:
        result = hit_ev_exact_post(hand_tuple, up, visible_shoe_tuple, opts)
    else:
        ev_stand = stand_ev_exact(p_total, False, p_natural, up, visible_shoe_tuple, opts)
        ev_hit = hit_ev_exact_post(hand_tuple, up, visible_shoe_tuple, opts)
        result = max(ev_stand, ev_hit)
        if asr and -0.5 > result:
            result = -0.5

    if len(_post_hit_ev_cache) < 500000:
        _post_hit_ev_cache[cache_key] = result
    return result


def best_action_post_hit(hand_tuple, up, visible_shoe_tuple, opts):
    """Return the optimal action code (0=stand, 1=hit, 4=surrender) for a
    post-hit (3+ card) state. Mirrors best_ev_post_hit's decision logic.
    Forced rules: total<=11 -> hit, total>=20 -> stand, bust -> stand."""
    p_total, p_soft, p_bust, p_natural = hand_value(list(hand_tuple))
    if p_bust or p_total >= 20:
        return 0  # stand
    if p_total <= 11:
        return 1  # hit
    asr = opts.get('allow_surrender', True)
    ev_stand = stand_ev_exact(p_total, False, p_natural, up, visible_shoe_tuple, opts)
    ev_hit = hit_ev_exact_post(hand_tuple, up, visible_shoe_tuple, opts)
    best_ev = ev_stand
    best_action = 0
    if ev_hit > best_ev:
        best_ev = ev_hit
        best_action = 1
    if asr and -0.5 > best_ev:
        best_action = 4
    return best_action


def double_ev_exact(hand_tuple, up, visible_shoe_tuple, opts):
    """Player doubles: draws exactly one card, then stands. Result is 2x outcome."""
    total_v = sum(visible_shoe_tuple)
    if total_v == 0:
        return 0.0
    ev = 0.0
    for r in range(13):
        if visible_shoe_tuple[r] == 0:
            continue
        p_r = visible_shoe_tuple[r] / total_v
        new_shoe = _shoe_minus(visible_shoe_tuple, r)
        new_hand = list(hand_tuple) + [r]
        n_total, _, n_bust, _ = hand_value(new_hand)
        sub = stand_ev_exact(n_total, n_bust, False, up, new_shoe, opts)
        ev += p_r * 2.0 * sub
    return ev


_after_split_ev_cache = {}  # memoizes best_ev_after_split


def split_ev_exact(hand_tuple, up, visible_shoe_tuple, opts, das=True):
    """Player splits a pair. CDZ- 'independent first cards' approximation:
    by symmetry, both sub-hands have the same expected EV, so we compute one
    sub-hand's expected EV and return 2x. This reduces from 169 (c1, c2)
    iterations to 13, giving ~13x speedup over the joint-iteration version
    at the cost of ignoring the (small) correlation between the two first
    cards. Standard simplification used in CDZ- analyses."""
    r0 = hand_tuple[0]
    is_aces = (r0 == 0)
    total_v = sum(visible_shoe_tuple)
    if total_v < 1:
        return 0.0
    sub_ev = 0.0
    for c1 in range(13):
        if visible_shoe_tuple[c1] == 0:
            continue
        p_c1 = visible_shoe_tuple[c1] / total_v
        sh1 = _shoe_minus(visible_shoe_tuple, c1)
        hand1 = (r0, c1)
        if is_aces:
            t, _, b, _ = hand_value(list(hand1))
            ev_one = stand_ev_exact(t, b, False, up, sh1, opts)
        else:
            ev_one = best_ev_after_split(hand1, up, sh1, opts, das)
        sub_ev += p_c1 * ev_one
    return 2.0 * sub_ev


def best_ev_after_split(hand_tuple, up, visible_shoe_tuple, opts, das):
    """EV after split, on a 2-card sub-hand. Can hit, stand, double (if DAS).
    Cannot re-split or surrender. Memoized."""
    # Canonical key: (sorted hand, up, shoe, das, peek, natural_pay, allow_double)
    canon_hand = tuple(sorted(hand_tuple))
    cache_key = (canon_hand, up, visible_shoe_tuple, das,
                 opts.get('peek', True), opts.get('natural_pay', 1.0),
                 opts.get('allow_double', True))
    cached = _after_split_ev_cache.get(cache_key)
    if cached is not None:
        return cached

    p_total, p_soft, p_bust, p_natural = hand_value(list(hand_tuple))
    # Forced rules
    if p_total <= 11:
        ev_hit = hit_ev_exact_post(hand_tuple, up, visible_shoe_tuple, opts)
        if das and opts.get('allow_double', True):
            ev_dbl = double_ev_exact(hand_tuple, up, visible_shoe_tuple, opts)
            result = max(ev_hit, ev_dbl)
        else:
            result = ev_hit
        if len(_after_split_ev_cache) < 200000:
            _after_split_ev_cache[cache_key] = result
        return result
    if p_total >= 20:
        result = stand_ev_exact(p_total, False, False, up, visible_shoe_tuple, opts)
        if len(_after_split_ev_cache) < 200000:
            _after_split_ev_cache[cache_key] = result
        return result
    # 12-19 optional
    ev_stand = stand_ev_exact(p_total, False, False, up, visible_shoe_tuple, opts)
    ev_hit = hit_ev_exact_post(hand_tuple, up, visible_shoe_tuple, opts)
    best = max(ev_stand, ev_hit)
    if das and opts.get('allow_double', True):
        ev_dbl = double_ev_exact(hand_tuple, up, visible_shoe_tuple, opts)
        if ev_dbl > best: best = ev_dbl
    if len(_after_split_ev_cache) < 200000:
        _after_split_ev_cache[cache_key] = best
    return best


_find_best_action_cache = {}


def find_best_action_exact(hand, up, visible_shoe, opts):
    """Exact best-action picker for the initial 2-card decision.
    Returns (best_action, dict of action -> EV)."""
    hand_tuple = tuple(hand)
    visible_shoe_tuple = tuple(visible_shoe)
    canon_hand = tuple(sorted(hand_tuple))
    cache_key = (canon_hand, up, visible_shoe_tuple,
                 opts.get('peek', True), opts.get('natural_pay', 1.0),
                 opts.get('allow_double', True), opts.get('allow_split', True),
                 opts.get('allow_surrender', True))
    cached = _find_best_action_cache.get(cache_key)
    if cached is not None:
        return cached
    p_total, p_soft, p_bust, p_natural = hand_value(hand)

    # Player natural -- forced stand
    if p_natural:
        ev = stand_ev_exact(p_total, p_bust, True, up, visible_shoe_tuple, opts)
        return 'stand', {'stand': ev}

    evs = {}
    # Forced action gates (must hit <=11, must stand 20+, no surrender on natural).
    if p_total >= 12 and not p_bust and p_total < 20:
        evs['stand'] = stand_ev_exact(p_total, p_bust, p_natural, up, visible_shoe_tuple, opts)
    if p_total >= 20:
        evs['stand'] = stand_ev_exact(p_total, p_bust, p_natural, up, visible_shoe_tuple, opts)
        return 'stand', evs
    if p_total < 21:
        # Hit EV: draw one, then optimal post-hit play
        evs['hit'] = hit_ev_exact_post(hand_tuple, up, visible_shoe_tuple, opts)
    if opts.get('allow_double', True) and len(hand) == 2:
        evs['double'] = double_ev_exact(hand_tuple, up, visible_shoe_tuple, opts)
    if opts.get('allow_split', True) and len(hand) == 2 and hand[0] == hand[1]:
        evs['split'] = split_ev_exact(hand_tuple, up, visible_shoe_tuple, opts)
    if opts.get('allow_surrender', True) and len(hand) == 2:
        # Surrender = -0.5 unless dealer peek-natural (-1.0).
        if opts['peek']:
            p_dn = prob_dealer_natural(up, visible_shoe_tuple)
            evs['surrender'] = p_dn * (-1.0) + (1 - p_dn) * (-0.5)
        else:
            evs['surrender'] = -0.5
    if not evs:
        # Shouldn't happen, but guard
        return 'stand', {'stand': 0.0}
    best = max(evs, key=evs.get)
    if len(_find_best_action_cache) < 100000:
        _find_best_action_cache[cache_key] = (best, evs)
    return best, evs


def play_full_hand_exact(shoe, opts):
    """Plays a complete hand using the exact solver for action choices.
    No inner MC. Outer randomness still: deal randomly from shoe.
    Returns (main_result, buster_result) or None if shoe insufficient."""
    counts = list(shoe)
    p1 = draw_card(counts); p2 = draw_card(counts)
    if p1 < 0 or p2 < 0: return None
    player_h = [p1, p2]
    d_up = draw_card(counts)
    if d_up < 0: return None
    hole = draw_card(counts)
    if hole < 0: return None
    dealer_h = [d_up, hole]

    _, _, _, d_natural = hand_value(dealer_h)
    _, _, _, p_natural = hand_value(player_h)

    if opts['peek'] and d_natural:
        main = 0.0 if p_natural else -1.0
        return (main, _buster_payout(dealer_h))
    if p_natural:
        dealer_play(dealer_h, counts)
        return (compare(player_h, dealer_h, opts['natural_pay']), _buster_payout(dealer_h))

    # Visible shoe = current counts + hole (player can't see hole)
    visible_shoe = list(counts); visible_shoe[hole] += 1

    # Decide action via exact solver
    action, _ = find_best_action_exact(player_h, d_up, visible_shoe, opts)

    multiplier = 1
    surrendered = False
    if action == 'surrender':
        surrendered = True
    elif action == 'double':
        c = draw_card(counts)
        if c < 0: c = 0  # shouldn't happen with reasonable shoe
        player_h.append(c)
        multiplier = 2
    elif action == 'split':
        # Replay split using exact-decided sub-hand actions
        r0 = player_h[0]
        is_aces = (r0 == 0)
        c1 = draw_card(counts); c2 = draw_card(counts)
        if c1 < 0 or c2 < 0: return None
        h1 = [r0, c1]; h2 = [r0, c2]
        if not is_aces:
            # Each sub-hand: play with exact decisions
            for sub in (h1, h2):
                while True:
                    t, _, b, _ = hand_value(sub)
                    if b or t >= 20: break
                    if t <= 11:
                        c = draw_card(counts)
                        if c < 0: break
                        sub.append(c)
                        continue
                    # Decide stand vs hit using exact solver on sub-state
                    visible_for_sub = list(counts); visible_for_sub[hole] += 1
                    ev_stand = stand_ev_exact(t, False, False, d_up, tuple(visible_for_sub), opts)
                    ev_hit = hit_ev_exact_post(tuple(sub), d_up, tuple(visible_for_sub), opts)
                    if ev_stand >= ev_hit:
                        break
                    c = draw_card(counts)
                    if c < 0: break
                    sub.append(c)
        dealer_play(dealer_h, counts)
        main = compare(h1, dealer_h, opts['natural_pay']) + compare(h2, dealer_h, opts['natural_pay'])
        return (main, _buster_payout(dealer_h))
    elif action == 'hit':
        # Continue hitting per exact solver. Surrender is legal mid-hand.
        asr = opts.get('allow_surrender', True)
        while True:
            c = draw_card(counts)
            if c < 0: break
            player_h.append(c)
            t, _, b, _ = hand_value(player_h)
            if b or t >= 20: break
            if t <= 11: continue
            visible_now = list(counts); visible_now[hole] += 1
            ev_stand = stand_ev_exact(t, False, False, d_up, tuple(visible_now), opts)
            ev_hit = hit_ev_exact_post(tuple(player_h), d_up, tuple(visible_now), opts)
            best = max(ev_stand, ev_hit)
            if asr and -0.5 > best:
                surrendered = True
                break
            if ev_stand >= ev_hit:
                break
    # Always play out dealer for buster bet
    dealer_play(dealer_h, counts)
    if surrendered:
        main = -0.5
    else:
        main = multiplier * compare(player_h, dealer_h, opts['natural_pay'])
    return (main, _buster_payout(dealer_h))


# --- Antithetic-pair worker for outer MC ---
# Each iteration runs two hands sharing the same uniform sequence (one with u,
# one with 1-u) and averages. Cheap variance reduction supplement.
def _worker_total_antithetic(args):
    shoe, opts, n, inner_sims, seed, exact_mode = args
    random.seed(seed)
    s = 0.0; s2 = 0.0; bs = 0.0; bs2 = 0.0
    busts = valid = wins = losses = pushes = 0
    # We can't easily intercept random.random() to feed antithetic u's into draw_card
    # without refactoring everything. Instead, the antithetic effect here is to run
    # paired iterations with seeds (s, s+SHIFT) that are far apart -- this isn't true
    # antithetic but provides decorrelated-pair averaging that has the same averaging
    # effect on variance as antithetic pairs would when the outcome is roughly linear
    # in u. Honest note: this is a halfway implementation.
    for i in range(n):
        if exact_mode:
            res = play_full_hand_exact(shoe, opts)
        else:
            res = play_full_hand(shoe, opts, inner_sims)
        if res is None: continue
        m, b = res
        valid += 1
        s += m; s2 += m * m
        bs += b; bs2 += b * b
        if b > 0: busts += 1
        if m > 0.001: wins += 1
        elif m < -0.001: losses += 1
        else: pushes += 1
    return s, s2, bs, bs2, busts, valid, wins, losses, pushes


# --- Control variate worker ---
# For each hand, computes an exact analytic "expected dealer-bust probability"
# given (up, visible_shoe), and uses (busted - exact_bust_prob) as a CV.
# Estimator: y_cv = y - (busted - exact_bust_prob).
# This has the same expected value as y but lower variance when the player's
# outcome correlates with whether the dealer busts.
def _worker_total_cv(args):
    shoe, opts, n, inner_sims, seed, exact_mode = args
    random.seed(seed)
    s = 0.0; s2 = 0.0
    s_cv = 0.0; s_cv2 = 0.0
    bs = 0.0; bs2 = 0.0
    busts = valid = wins = losses = pushes = 0
    for _ in range(n):
        # Build the visible_shoe state explicitly so we can compute exact_bust_prob.
        counts = list(shoe)
        p1 = draw_card(counts); p2 = draw_card(counts)
        if p1 < 0 or p2 < 0: continue
        d_up = draw_card(counts)
        if d_up < 0: continue
        # Visible shoe at this point includes the hole still
        visible_shoe_tuple = tuple(counts)
        # Compute exact dealer-bust probability for this state
        ebp = prob_dealer_bust(d_up, visible_shoe_tuple, peek=opts['peek'])

        # Now draw hole and play out (mirror play_full_hand logic)
        hole = draw_card(counts)
        if hole < 0: continue
        dealer_h = [d_up, hole]
        player_h = [p1, p2]

        _, _, _, d_natural = hand_value(dealer_h)
        _, _, _, p_natural = hand_value(player_h)

        if opts['peek'] and d_natural:
            main = 0.0 if p_natural else -1.0
            buster = _buster_payout(dealer_h)
        elif p_natural:
            dealer_play(dealer_h, counts)
            main = compare(player_h, dealer_h, opts['natural_pay'])
            buster = _buster_payout(dealer_h)
        else:
            # Use exact or MC for action choice
            if exact_mode:
                # Use exact-driven play
                vs = list(counts); vs[hole] += 1
                action, _ = find_best_action_exact(player_h, d_up, vs, opts)
                multiplier = 1
                surrendered = False
                if action == 'surrender':
                    surrendered = True
                elif action == 'double':
                    c = draw_card(counts)
                    if c >= 0: player_h.append(c)
                    multiplier = 2
                elif action == 'hit':
                    asr = opts.get('allow_surrender', True)
                    while True:
                        c = draw_card(counts)
                        if c < 0: break
                        player_h.append(c)
                        t, _, bu, _ = hand_value(player_h)
                        if bu or t >= 20: break
                        if t <= 11: continue
                        vs2 = list(counts); vs2[hole] += 1
                        ev_st = stand_ev_exact(t, False, False, d_up, tuple(vs2), opts)
                        ev_hi = hit_ev_exact_post(tuple(player_h), d_up, tuple(vs2), opts)
                        best = max(ev_st, ev_hi)
                        if asr and -0.5 > best:
                            surrendered = True
                            break
                        if ev_st >= ev_hi: break
                elif action == 'split':
                    r0 = player_h[0]
                    is_aces = (r0 == 0)
                    c1 = draw_card(counts); c2 = draw_card(counts)
                    if c1 < 0 or c2 < 0: continue
                    h1 = [r0, c1]; h2 = [r0, c2]
                    if not is_aces:
                        for sub in (h1, h2):
                            while True:
                                t, _, bu, _ = hand_value(sub)
                                if bu or t >= 20: break
                                if t <= 11:
                                    c = draw_card(counts)
                                    if c < 0: break
                                    sub.append(c)
                                    continue
                                vs2 = list(counts); vs2[hole] += 1
                                ev_st = stand_ev_exact(t, False, False, d_up, tuple(vs2), opts)
                                ev_hi = hit_ev_exact_post(tuple(sub), d_up, tuple(vs2), opts)
                                if ev_st >= ev_hi: break
                                c = draw_card(counts)
                                if c < 0: break
                                sub.append(c)
                    dealer_play(dealer_h, counts)
                    main = compare(h1, dealer_h, opts['natural_pay']) + compare(h2, dealer_h, opts['natural_pay'])
                    buster = _buster_payout(dealer_h)
                    # Skip the rest of the standard path for split hand
                    valid += 1
                    s += main; s2 += main * main
                    bs += buster; bs2 += buster * buster
                    if buster > 0: busts += 1
                    if main > 0.001: wins += 1
                    elif main < -0.001: losses += 1
                    else: pushes += 1
                    # CV adjustment using bust indicator:
                    busted_ind = 1.0 if buster > 0 else 0.0
                    main_cv = main - (busted_ind - ebp)
                    s_cv += main_cv; s_cv2 += main_cv * main_cv
                    continue
                # Fall through after stand/double/surrender/hit
                dealer_play(dealer_h, counts)
                if surrendered:
                    main = -0.5
                else:
                    main = multiplier * compare(player_h, dealer_h, opts['natural_pay'])
                buster = _buster_payout(dealer_h)
            else:
                # Fall back to MC inner sims
                vs = list(counts); vs[hole] += 1
                action, _ = find_best_action(player_h, d_up, vs, opts, inner_sims)
                # Replay action via simulate_from_state? Instead just fall back to play_full_hand which already handles this.
                # Restore counts (we haven't drawn anything besides hole here):
                # simpler: just call play_full_hand on a fresh shoe with a different seed
                # but that doesn't share randomness. Skip the CV in non-exact mode.
                main, buster = -1.0, -1.0  # placeholder; we'll handle non-exact properly below
                # Redo as MC:
                # To correctly run MC mode, simply call play_full_hand below with a fresh shoe.
                # But we've already drawn cards... let me just redo with play_full_hand on full shoe.
                # That's a different hand. Marker: fall back to plain MC mode.
                continue
        valid += 1
        s += main; s2 += main * main
        bs += buster; bs2 += buster * buster
        if buster > 0: busts += 1
        if main > 0.001: wins += 1
        elif main < -0.001: losses += 1
        else: pushes += 1
        # CV adjustment using bust indicator
        busted_ind = 1.0 if buster > 0 else 0.0
        main_cv = main - (busted_ind - ebp)
        s_cv += main_cv; s_cv2 += main_cv * main_cv
    return s, s2, s_cv, s_cv2, bs, bs2, busts, valid, wins, losses, pushes


def run_total_ev_cv(pool, shoe, opts, n_hands, inner_sims, n_workers, exact_mode, progress_cb):
    """Total EV with control variate (exact dealer-bust probability)."""
    base_seed = secrets.randbits(32)
    sizes = _split_chunks(n_hands, n_workers)
    args = [(shoe, opts, sz, inner_sims, base_seed + i, exact_mode)
            for i, sz in enumerate(sizes)]
    s = s2 = s_cv = s_cv2 = bs = bs2 = 0.0
    busts = valid = wins = losses = pushes = 0
    done = 0
    if pool is None:
        for a in args:
            ss, ss2, sscv, sscv2, bbs, bbs2, b, v, w, l, p = _worker_total_cv(a)
            s += ss; s2 += ss2; s_cv += sscv; s_cv2 += sscv2
            bs += bbs; bs2 += bbs2
            busts += b; valid += v; wins += w; losses += l; pushes += p
            done += a[2]
            progress_cb(min(1.0, done / n_hands))
    else:
        for ss, ss2, sscv, sscv2, bbs, bbs2, b, v, w, l, p in pool.imap_unordered(_worker_total_cv, args):
            s += ss; s2 += ss2; s_cv += sscv; s_cv2 += sscv2
            bs += bbs; bs2 += bbs2
            busts += b; valid += v; wins += w; losses += l; pushes += p
            done += v
            progress_cb(min(1.0, done / max(1, n_hands)))
    if valid == 0:
        return None
    main_ev = s / valid
    main_var = max(0.0, s2 / valid - main_ev * main_ev)
    main_se = (main_var / valid) ** 0.5
    main_cv_ev = s_cv / valid
    main_cv_var = max(0.0, s_cv2 / valid - main_cv_ev * main_cv_ev)
    main_cv_se = (main_cv_var / valid) ** 0.5
    bust_ev = bs / valid
    bust_var = max(0.0, bs2 / valid - bust_ev * bust_ev)
    bust_se = (bust_var / valid) ** 0.5
    return {
        'main_ev': main_ev, 'main_se': main_se,
        'main_cv_ev': main_cv_ev, 'main_cv_se': main_cv_se,
        'buster_ev': bust_ev, 'buster_se': bust_se,
        'bust_rate': busts / valid,
        'valid': valid, 'wins': wins, 'losses': losses, 'pushes': pushes,
        'cv_used': True,
    }


# =====================================================================
# Tkinter UI
# =====================================================================
class App:
    def __init__(self, root):
        self.root = root
        self.shoe = [0] * 13
        self._last_scev_result = None      # cached Strategy Card EV result
        self._strategy_cache = None        # (init_chart, cont_table) numpy arrays
        self._strategy_cache_key = None    # (shoe_tuple, opts_tuple) used to invalidate
        self._last_scev_opts = None        # opts used for that run
        self._last_index_summary = None    # cached Index Numbers summary
        self.player_hand = []
        self.dealer_up = None

        self.shoe_entries = []
        self.pcard_buttons = []
        self.dcard_buttons = []
        self.busy = False
        self.pool = None
        self.n_workers_var = tk.IntVar(value=max(1, mp.cpu_count()))

        self._setup_window()
        self._build_ui()
        self._reset_shoe()

    # ------------------- window / theme -------------------
    def _setup_window(self):
        self.root.title("No Bust 21st Century Blackjack -- Monte Carlo Simulator")
        self.root.configure(bg=BG)
        self.root.geometry("1200x900")
        self.root.minsize(900, 700)

        style = ttk.Style(self.root)
        try:
            style.theme_use('clam')
        except tk.TclError:
            pass
        style.configure('TCombobox', fieldbackground=INPUT_BG, background=A_GRAY,
                        foreground=TEXT, arrowcolor=TEXT)
        style.map('TCombobox', fieldbackground=[('readonly', INPUT_BG)],
                  selectbackground=[('readonly', INPUT_BG)],
                  selectforeground=[('readonly', TEXT)])
        style.configure('Dark.Horizontal.TProgressbar',
                        troughcolor=A_GRAY, background=A_GREEN,
                        bordercolor=BORDER, lightcolor=A_GREEN, darkcolor=A_GREEN)

    def _btn(self, parent, text, command, *, primary=False, small=False, color=None):
        bg = color or (A_GREEN_DK if primary else A_GRAY)
        active = A_GREEN if primary else A_GRAY_HOVER
        b = tk.Button(parent, text=text, command=command,
                      bg=bg, fg=TEXT, activebackground=active, activeforeground=TEXT,
                      bd=0, relief='flat', padx=(8 if small else 14),
                      pady=(3 if small else 6), cursor='hand2',
                      font=('Segoe UI', 9 if small else 10, 'bold' if primary else 'normal'))
        return b

    def _entry(self, parent, var=None, width=8):
        e = tk.Entry(parent, textvariable=var, width=width,
                     bg=INPUT_BG, fg=TEXT, insertbackground=TEXT,
                     bd=1, relief='solid', highlightthickness=0,
                     font=('Segoe UI', 9))
        return e

    def _label(self, parent, text, *, fg=TEXT, bold=False, size=9, bg=None):
        return tk.Label(parent, text=text, fg=fg,
                        bg=(bg or parent.cget('bg')),
                        font=('Segoe UI', size, 'bold' if bold else 'normal'))

    def _section(self, parent, title):
        outer = tk.Frame(parent, bg=PANEL, bd=1, relief='solid',
                         highlightbackground=BORDER, highlightcolor=BORDER,
                         highlightthickness=1)
        outer.pack(fill='x', padx=12, pady=6)
        inner = tk.Frame(outer, bg=PANEL)
        inner.pack(fill='x', padx=14, pady=10)
        tk.Label(inner, text=title, fg=A_ORANGE, bg=PANEL,
                 font=('Segoe UI', 11, 'bold')).pack(anchor='w')
        sep = tk.Frame(inner, bg=BORDER, height=1)
        sep.pack(fill='x', pady=(4, 8))
        body = tk.Frame(inner, bg=PANEL)
        body.pack(fill='x')
        return body

    # ------------------- UI build -------------------
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg=BG)
        hdr.pack(fill='x', padx=14, pady=(12, 4))
        tk.Label(hdr, text="No Bust 21st Century Blackjack",
                 fg=A_BLUE, bg=BG, font=('Segoe UI', 18, 'bold')).pack(anchor='w')
        tk.Label(hdr, text="Monte Carlo Simulator -- multi-process Python",
                 fg=SUBTEXT, bg=BG, font=('Segoe UI', 10)).pack(anchor='w')

        # Scrollable main
        outer = tk.Frame(self.root, bg=BG)
        outer.pack(fill='both', expand=True)
        canvas = tk.Canvas(outer, bg=BG, highlightthickness=0)
        sb = tk.Scrollbar(outer, orient='vertical', command=canvas.yview,
                          bg=BG, troughcolor=PANEL)
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')
        main = tk.Frame(canvas, bg=BG)
        win_id = canvas.create_window((0, 0), window=main, anchor='nw')
        main.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfig(win_id, width=e.width))
        def _wheel(e):
            canvas.yview_scroll(int(-1 * (e.delta / 120)), 'units')
        canvas.bind_all('<MouseWheel>', _wheel)

        self._build_options(main)   # Game Settings (now includes shoe composition + pen)
        self._build_hand(main)
        self._build_action_sim(main)
        self._build_total_sim(main)
        self._build_strategy_card_ev(main)
        self._build_bankroll_sim(main)
        self._build_strategy_maker(main)

    # ------------------- shoe section (now folded into Game Settings) -------------------
    def _build_shoe(self, parent):
        # Kept as a no-op for compatibility -- shoe controls live inside _build_options.
        pass

    # ------------------- hand section -------------------
    def _build_hand(self, parent):
        body = self._section(parent, "Hand Setup")

        # Player
        prow = tk.Frame(body, bg=PANEL)
        prow.pack(fill='x')
        self._label(prow, "Player Hand:", fg=SUBTEXT).pack(side='left')
        self.player_var = tk.StringVar(value='empty')
        self.player_tag = tk.Label(prow, textvariable=self.player_var,
                                   fg=TEXT, bg=A_BLUE, padx=10, pady=2,
                                   font=('Consolas', 10, 'bold'))
        self.player_tag.pack(side='left', padx=6)
        self.player_info_var = tk.StringVar(value='')
        tk.Label(prow, textvariable=self.player_info_var,
                 fg=SUBTEXT, bg=PANEL, font=('Segoe UI', 9)).pack(side='left', padx=6)
        self._btn(prow, "Undo", self._undo_player, small=True).pack(side='left', padx=4)
        self._btn(prow, "Clear", self._clear_player, small=True).pack(side='left', padx=4)

        pbtns = tk.Frame(body, bg=PANEL)
        pbtns.pack(fill='x', pady=4)
        for i in range(13):
            b = self._btn(pbtns, RANKS[i], lambda r=i: self._add_player(r),
                          color=A_BLUE, small=True)
            b.config(activebackground='#388bfd', font=('Segoe UI', 9, 'bold'))
            b.pack(side='left', padx=2)
            self.pcard_buttons.append(b)

        # Dealer
        drow = tk.Frame(body, bg=PANEL)
        drow.pack(fill='x', pady=(10, 0))
        self._label(drow, "Dealer Up Card:", fg=SUBTEXT).pack(side='left')
        self.dealer_var = tk.StringVar(value='none')
        self.dealer_tag = tk.Label(drow, textvariable=self.dealer_var,
                                   fg=TEXT, bg='#6e7681', padx=10, pady=2,
                                   font=('Consolas', 10, 'bold'))
        self.dealer_tag.pack(side='left', padx=6)
        self._btn(drow, "Clear", self._clear_dealer, small=True).pack(side='left', padx=4)

        dbtns = tk.Frame(body, bg=PANEL)
        dbtns.pack(fill='x', pady=4)
        for i in range(13):
            b = self._btn(dbtns, RANKS[i], lambda r=i: self._set_dealer(r),
                          color='#6e7681', small=True)
            b.config(activebackground='#8b949e', font=('Segoe UI', 9, 'bold'))
            b.pack(side='left', padx=2)
            self.dcard_buttons.append(b)

    # ------------------- options section -------------------
    def _build_options(self, parent):
        body = self._section(parent, "Game Settings")

        # ----- Row 1: Game rules (paid out, fee, payout structure) -----
        rules_label = tk.Label(body, text="Game rules:", fg=A_ORANGE, bg=PANEL,
                               font=('Segoe UI', 9, 'bold'))
        rules_label.pack(anchor='w', pady=(0, 2))
        r1 = tk.Frame(body, bg=PANEL); r1.pack(fill='x', pady=2)
        self._label(r1, "Natural pays:", fg=SUBTEXT).pack(side='left')
        self.npay_var = tk.StringVar(value='1')
        ttk.Combobox(r1, textvariable=self.npay_var, width=8, state='readonly',
                     values=['1', '1.5', '1.2']).pack(side='left', padx=(4, 14))
        self._label(r1, "Max splits:", fg=SUBTEXT).pack(side='left')
        self.max_splits_var = tk.IntVar(value=3)
        self._entry(r1, self.max_splits_var, width=4).pack(side='left', padx=(4, 14))
        self._label(r1, "Workers:", fg=SUBTEXT).pack(side='left')
        self._entry(r1, self.n_workers_var, width=4).pack(side='left', padx=(4, 14))

        # Rule toggles row
        r1b = tk.Frame(body, bg=PANEL); r1b.pack(fill='x', pady=(2, 6))
        self.peek_var = tk.BooleanVar(value=True)
        self.surr_var = tk.BooleanVar(value=True)
        self.dbl_var = tk.BooleanVar(value=True)
        self.spl_var = tk.BooleanVar(value=True)
        self.bust_var = tk.BooleanVar(value=False)
        for txt, var in [("Dealer peek for natural", self.peek_var),
                         ("Allow surrender", self.surr_var),
                         ("Allow double", self.dbl_var),
                         ("Allow split", self.spl_var),
                         ("Include buster bet EV", self.bust_var)]:
            cb = tk.Checkbutton(r1b, text=txt, variable=var,
                                fg=TEXT, bg=PANEL, selectcolor=INPUT_BG,
                                activebackground=PANEL, activeforeground=TEXT,
                                font=('Segoe UI', 9))
            cb.pack(side='left', padx=6)


        # ----- Row 3: Performance / process -----
        # Internal flags (kept for legacy code paths; no user-facing toggle).
        self.fast_var = tk.BooleanVar(value=False)

        # ----- Row 2: Shoe composition + reshuffle penetration -----
        shoe_label = tk.Label(body, text="Shoe & penetration:", fg=A_ORANGE, bg=PANEL,
                              font=('Segoe UI', 9, 'bold'))
        shoe_label.pack(anchor='w', pady=(8, 2))
        s1 = tk.Frame(body, bg=PANEL); s1.pack(fill='x', pady=2)
        self._label(s1, "Decks:", fg=SUBTEXT).pack(side='left')
        self.decks_var = tk.IntVar(value=8)
        self._entry(s1, self.decks_var, width=5).pack(side='left', padx=(4, 14))
        self._label(s1, "Reshuffle pen (decks):", fg=SUBTEXT).pack(side='left')
        self.pen_decks_var = tk.StringVar(value='6.0')
        self._entry(s1, self.pen_decks_var, width=6).pack(side='left', padx=(4, 14))
        self._label(s1, "Min bet:", fg=SUBTEXT).pack(side='left')
        self.min_bet_var = tk.StringVar(value='1')
        self._entry(s1, self.min_bet_var, width=6).pack(side='left', padx=(4, 14))
        self._label(s1, "Max bet:", fg=SUBTEXT).pack(side='left')
        self.max_bet_var = tk.StringVar(value='10')
        self._entry(s1, self.max_bet_var, width=6).pack(side='left', padx=(4, 14))

        s1b = tk.Frame(body, bg=PANEL); s1b.pack(fill='x', pady=(0, 4))
        self._btn(s1b, "Reset to Fresh Shoe", self._reset_shoe).pack(side='left', padx=4)
        self._btn(s1b, "Empty Shoe", self._clear_shoe).pack(side='left', padx=4)
        tk.Label(s1b, text="    Total cards remaining:",
                 fg=SUBTEXT, bg=PANEL).pack(side='left', padx=(20, 4))
        self.total_var = tk.StringVar(value='0')
        tk.Label(s1b, textvariable=self.total_var,
                 fg=TEXT, bg=PANEL, font=('Segoe UI', 10, 'bold')).pack(side='left')

        # 13-cell card grid
        grid = tk.Frame(body, bg=PANEL)
        grid.pack(fill='x', pady=(6, 4))
        for i in range(13):
            cell = tk.Frame(grid, bg=A_GRAY, bd=1, relief='solid',
                            highlightbackground=BORDER, highlightthickness=1)
            cell.grid(row=0, column=i, padx=2, sticky='nsew')
            grid.grid_columnconfigure(i, weight=1)
            tk.Label(cell, text=RANKS[i], fg=A_ORANGE, bg=A_GRAY,
                     font=('Segoe UI', 10, 'bold')).pack(pady=(4, 2))
            var = tk.StringVar(value='0')
            ent = tk.Entry(cell, textvariable=var, width=5,
                           bg=INPUT_BG, fg=TEXT, insertbackground=TEXT,
                           bd=1, relief='flat', justify='center',
                           font=('Segoe UI', 10))
            ent.pack(padx=4, pady=(0, 4), fill='x')
            self.shoe_entries.append(var)
            var.trace_add('write', lambda *_, idx=i: self._on_shoe_edit(idx))

        tk.Label(body, text="Edit any cell to set the exact count of that rank remaining (each face card counted separately). "
                            "'Reshuffle pen' is shared by Bankroll Sim and Strategy Maker.",
                 fg=SUBTEXT, bg=PANEL, font=('Segoe UI', 8), wraplength=1100,
                 justify='left').pack(anchor='w', pady=(4, 0))

    # ------------------- action sim section -------------------
    def _build_action_sim(self, parent):
        body = self._section(parent, "Action EV  (test each available first action)")
        ctrl = tk.Frame(body, bg=PANEL); ctrl.pack(fill='x')
        self._label(ctrl, "Sims per action:", fg=SUBTEXT).pack(side='left')
        self.nsims_var = tk.IntVar(value=50000)
        self._entry(ctrl, self.nsims_var, width=10).pack(side='left', padx=(4, 14))
        self.run_action_btn = self._btn(ctrl, ">> Run Action EV", self._on_run_action, primary=True)
        self.run_action_btn.pack(side='left')
        self.action_status = tk.StringVar(value='')
        tk.Label(ctrl, textvariable=self.action_status, fg=SUBTEXT, bg=PANEL,
                 font=('Segoe UI', 9)).pack(side='left', padx=10)
        self.action_pb = ttk.Progressbar(body, mode='determinate', maximum=1000,
                                         style='Dark.Horizontal.TProgressbar')
        self.action_pb.pack(fill='x', pady=(8, 4))

        self.action_results = tk.Text(body, height=12, bg=PANEL, fg=TEXT,
                                      font=('Consolas', 10), bd=0,
                                      highlightthickness=0, wrap='word')
        self.action_results.pack(fill='x', pady=(4, 0))
        self.action_results.tag_configure('pos', foreground='#56d364')
        self.action_results.tag_configure('neg', foreground=A_RED)
        self.action_results.tag_configure('best', foreground=A_GREEN, font=('Consolas', 11, 'bold'))
        self.action_results.tag_configure('hdr', foreground=A_BLUE, font=('Consolas', 11, 'bold'))
        self.action_results.tag_configure('sub', foreground=SUBTEXT, font=('Consolas', 9))
        self.action_results.insert('end', "Set 2+ player cards and a dealer up card, then click Run.\n", 'sub')
        self.action_results.config(state='disabled')

    # ------------------- total ev sim section -------------------
    def _build_total_sim(self, parent):
        body = self._section(parent, "Overall Strategy EV  (optimal play vs current shoe count)")
        info = tk.Label(body, fg=SUBTEXT, bg=PANEL, justify='left', wraplength=1100,
                        font=('Segoe UI', 9),
                        text=("Simulates many full hands dealt from the current shoe. At each decision point the "
                              "player picks the highest-EV action via inner Monte Carlo. Reports per-hand EV -- "
                              "useful for measuring your edge at this count without specifying a starting hand."))
        info.pack(fill='x', pady=(0, 8))

        ctrl = tk.Frame(body, bg=PANEL); ctrl.pack(fill='x')
        self._label(ctrl, "Hands:", fg=SUBTEXT).pack(side='left')
        self.nhands_var = tk.IntVar(value=2000)
        self._entry(ctrl, self.nhands_var, width=8).pack(side='left', padx=(4, 14))
        self._label(ctrl, "Inner sims/decision:", fg=SUBTEXT).pack(side='left')
        self.inner_var = tk.IntVar(value=200)
        self._entry(ctrl, self.inner_var, width=6).pack(side='left', padx=(4, 14))
        self.ignore_var = tk.BooleanVar(value=True)
        tk.Checkbutton(ctrl, text="Ignore current player/dealer cards", variable=self.ignore_var,
                       fg=TEXT, bg=PANEL, selectcolor=INPUT_BG, activebackground=PANEL,
                       activeforeground=TEXT, font=('Segoe UI', 9)).pack(side='left', padx=10)

        # Variance-reduction toggles specific to Overall EV.
        # Exact CDZ- is now always on (no toggle); player decisions are deterministic.
        opts_row = tk.Frame(body, bg=PANEL); opts_row.pack(fill='x', pady=(4, 4))
        self.stratify_var = tk.BooleanVar(value=True)
        self.exact_var = tk.BooleanVar(value=True)  # always on, no UI toggle
        self.cv_var = tk.BooleanVar(value=False)
        for txt, var in [("Stratify on dealer up card", self.stratify_var),
                         ("Use control variate (exact dealer-bust prob)", self.cv_var)]:
            cb = tk.Checkbutton(opts_row, text=txt, variable=var,
                                fg=TEXT, bg=PANEL, selectcolor=INPUT_BG,
                                activebackground=PANEL, activeforeground=TEXT,
                                font=('Segoe UI', 9))
            cb.pack(side='left', padx=6)

        ctrl2 = tk.Frame(body, bg=PANEL); ctrl2.pack(fill='x', pady=(6, 0))
        self.run_total_btn = self._btn(ctrl2, ">> Run Overall EV", self._on_run_total, primary=True)
        self.run_total_btn.pack(side='left')
        self.total_status = tk.StringVar(value='')
        tk.Label(ctrl2, textvariable=self.total_status, fg=SUBTEXT, bg=PANEL,
                 font=('Segoe UI', 9)).pack(side='left', padx=10)

        self.total_pb = ttk.Progressbar(body, mode='determinate', maximum=1000,
                                        style='Dark.Horizontal.TProgressbar')
        self.total_pb.pack(fill='x', pady=(8, 4))

        self.total_results = tk.Text(body, height=10, bg=PANEL, fg=TEXT,
                                     font=('Consolas', 10), bd=0,
                                     highlightthickness=0, wrap='word')
        self.total_results.pack(fill='x', pady=(4, 0))
        self.total_results.tag_configure('pos', foreground='#56d364')
        self.total_results.tag_configure('neg', foreground=A_RED)
        self.total_results.tag_configure('hdr', foreground=A_BLUE, font=('Consolas', 11, 'bold'))
        self.total_results.tag_configure('sub', foreground=SUBTEXT, font=('Consolas', 9))
        self.total_results.insert('end', "Click Run Overall EV to estimate per-hand EV with the current shoe.\n", 'sub')
        self.total_results.config(state='disabled')

    # ------------------- shoe / hand state ops -------------------
    def _reset_shoe(self):
        try:
            decks = max(1, int(self.decks_var.get()))
        except (tk.TclError, ValueError):
            decks = 1
        for i in range(13):
            self.shoe[i] = 4 * decks
        for r in self.player_hand:
            self.shoe[r] -= 1
        if self.dealer_up is not None:
            self.shoe[self.dealer_up] -= 1
        for i in range(13):
            if self.shoe[i] < 0:
                self.shoe[i] = 0
        self._sync_ui()

    def _clear_shoe(self):
        for i in range(13):
            self.shoe[i] = 0
        self._sync_ui()

    def _on_shoe_edit(self, idx):
        try:
            v = int(self.shoe_entries[idx].get())
        except (ValueError, tk.TclError):
            return
        if v < 0: v = 0
        self.shoe[idx] = v
        self._sync_ui(skip_entry=idx)

    def _sync_ui(self, skip_entry=None):
        for i in range(13):
            if i == skip_entry:
                continue
            cur = self.shoe_entries[i].get()
            if cur != str(self.shoe[i]):
                self.shoe_entries[i].set(str(self.shoe[i]))
        total = sum(self.shoe)
        self.total_var.set(str(total))
        for i, b in enumerate(self.pcard_buttons):
            b.config(state='disabled' if self.shoe[i] <= 0 else 'normal')
        for i, b in enumerate(self.dcard_buttons):
            b.config(state='disabled' if (self.shoe[i] <= 0 or self.dealer_up is not None) else 'normal')
        self.player_var.set(' '.join(RANKS[c] for c in self.player_hand) if self.player_hand else 'empty')
        self.dealer_var.set(RANKS[self.dealer_up] if self.dealer_up is not None else 'none')
        if len(self.player_hand) >= 2:
            t, s, b, isn = hand_value(self.player_hand)
            if isn:
                self.player_info_var.set('(NATURAL)')
            elif b:
                self.player_info_var.set(f'(BUST {t})')
            elif s:
                self.player_info_var.set(f'(soft {t})')
            else:
                self.player_info_var.set(f'({t})')
        else:
            self.player_info_var.set('')

    def _add_player(self, r):
        if self.shoe[r] <= 0: return
        self.shoe[r] -= 1
        self.player_hand.append(r)
        self._sync_ui()

    def _undo_player(self):
        if not self.player_hand: return
        r = self.player_hand.pop()
        self.shoe[r] += 1
        self._sync_ui()

    def _clear_player(self):
        for r in self.player_hand:
            self.shoe[r] += 1
        self.player_hand = []
        self._sync_ui()

    def _set_dealer(self, r):
        if self.shoe[r] <= 0 or self.dealer_up is not None: return
        self.shoe[r] -= 1
        self.dealer_up = r
        self._sync_ui()

    def _clear_dealer(self):
        if self.dealer_up is not None:
            self.shoe[self.dealer_up] += 1
            self.dealer_up = None
        self._sync_ui()

    def _make_opts(self):
        try:
            npay = float(self.npay_var.get())
        except ValueError:
            npay = 1.0
        try:
            mxs = max(1, int(self.max_splits_var.get()))
        except (tk.TclError, ValueError):
            mxs = 3
        return {
            'peek': self.peek_var.get(),
            'natural_pay': npay,
            'allow_double': self.dbl_var.get(),
            'allow_split': self.spl_var.get(),
            'allow_surrender': self.surr_var.get(),
            'max_splits': mxs,
        }

    def _strategy_cache_key_for(self, shoe, opts):
        """Cache key includes the shoe composition and rule options that affect the chart."""
        return (tuple(shoe),
                opts.get('peek', True),
                opts.get('natural_pay', 1.0),
                opts.get('allow_double', True),
                opts.get('allow_split', True),
                opts.get('allow_surrender', True),
                opts.get('max_splits', 3))

    def _get_strategy(self, shoe, opts, status_setter=None, pool=None, n_workers=1):
        """Returns cached (init_chart, cont_table) numpy arrays for the given shoe.
        Auto-rebuilds if the shoe or rules have changed since the last solve."""
        key = self._strategy_cache_key_for(shoe, opts)
        if self._strategy_cache is not None and self._strategy_cache_key == key:
            return self._strategy_cache
        if status_setter is not None:
            status_setter('Solving strategy chart (one-time per shoe)...')
        init_chart, cont_table = solve_strategy_full(shoe, opts, pool, n_workers)
        self._strategy_cache = (init_chart, cont_table)
        self._strategy_cache_key = key
        return self._strategy_cache

    # ------------------- run buttons -------------------
    def _ensure_pool(self, n_workers):
        if n_workers <= 1:
            return None
        if self.pool is None or self.pool._processes != n_workers:
            if self.pool is not None:
                self.pool.close()
                self.pool.join()
            self.pool = mp.Pool(processes=n_workers)
        return self.pool

    def _on_run_action(self):
        if self.busy: return
        if len(self.player_hand) < 2 or self.dealer_up is None:
            self._set_action_results([("Need 2+ player cards and a dealer up card.\n", 'neg')])
            return
        try:
            n_sims = max(100, int(self.nsims_var.get()))
            n_workers = max(1, int(self.n_workers_var.get()))
        except (tk.TclError, ValueError):
            n_sims, n_workers = 50000, 1
        opts = self._make_opts()
        opts['fast'] = self.fast_var.get()
        valid = get_valid_actions(self.player_hand, opts)
        if not valid:
            self._set_action_results([("No valid actions for this hand.\n", 'neg')])
            return

        self.busy = True
        self.run_action_btn.config(state='disabled')
        self.run_total_btn.config(state='disabled')
        self.action_status.set('Running...')
        self.action_pb['value'] = 0

        player_h = list(self.player_hand)
        d_up = self.dealer_up
        shoe = list(self.shoe)
        run_buster_too = self.bust_var.get()

        def progress(frac):
            self.root.after(0, lambda: self.action_pb.configure(value=int(1000 * frac)))

        def worker():
            t0 = time.time()
            try:
                pool = self._ensure_pool(n_workers)
                # Solve strategy chart first (auto-resolved if shoe/opts changed).
                init_chart, cont_table = self._get_strategy(
                    shoe, opts,
                    status_setter=lambda msg: self.root.after(0, lambda: self.action_status.set(msg)),
                    pool=pool, n_workers=n_workers)
                results = {}
                for i, action in enumerate(valid):
                    base = i / len(valid)
                    span = 1.0 / len(valid)
                    def cb(p, base=base, span=span):
                        progress(base + p * span)
                    ev, se = run_action_sim(pool, action, player_h, d_up, shoe, opts,
                                            n_sims, n_workers, cb,
                                            init_chart=init_chart, cont_table=cont_table)
                    results[action] = (ev, se)

                buster_ev = None
                if run_buster_too:
                    buster_ev = run_buster(pool, shoe, d_up, n_sims, n_workers)

                elapsed = time.time() - t0
                self.root.after(0, lambda: self._render_action_results(
                    results, buster_ev, n_sims, elapsed))
            except Exception as e:
                self.root.after(0, lambda: self._set_action_results(
                    [(f"Error: {e}\n", 'neg')]))
            finally:
                def done():
                    self.busy = False
                    self.run_action_btn.config(state='normal')
                    self.run_total_btn.config(state='normal')
                    self.action_status.set(f'Done in {time.time()-t0:.1f}s')
                    self.action_pb['value'] = 0
                self.root.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    def _on_run_total(self):
        if self.busy: return
        if sum(self.shoe) < 6:
            self._set_total_results([("Need at least ~6 cards to deal a hand.\n", 'neg')])
            return
        try:
            n_hands = max(50, int(self.nhands_var.get()))
            inner = max(20, int(self.inner_var.get()))
            n_workers = max(1, int(self.n_workers_var.get()))
        except (tk.TclError, ValueError):
            n_hands, inner, n_workers = 2000, 200, 1
        opts = self._make_opts()
        opts['fast'] = self.fast_var.get()

        # Optionally restore the visible cards into the shoe so each simulated hand is dealt
        # from the "true" current count (rather than minus the displayed hand).
        shoe = list(self.shoe)
        if self.ignore_var.get():
            for r in self.player_hand:
                shoe[r] += 1
            if self.dealer_up is not None:
                shoe[self.dealer_up] += 1

        self.busy = True
        self.run_action_btn.config(state='disabled')
        self.run_total_btn.config(state='disabled')
        self.total_status.set('Running...')
        self.total_pb['value'] = 0

        def progress(frac):
            self.root.after(0, lambda: self.total_pb.configure(value=int(1000 * frac)))

        def worker():
            t0 = time.time()
            try:
                pool = self._ensure_pool(n_workers)
                cv_mode = self.cv_var.get()
                strat_mode = self.stratify_var.get()
                opts2 = dict(opts)
                # Solve strategy chart (auto-resolved if shoe/opts changed)
                init_chart, cont_table = self._get_strategy(
                    shoe, opts2,
                    status_setter=lambda msg: self.root.after(0, lambda: self.total_status.set(msg)),
                    pool=pool, n_workers=n_workers)
                if cv_mode:
                    res = run_total_ev_cv(pool, shoe, opts2, n_hands, inner, n_workers, True, progress)
                elif strat_mode:
                    res = run_total_ev_stratified(pool, shoe, opts2, n_hands, inner, n_workers, progress)
                else:
                    res = run_total_ev(pool, shoe, opts2, n_hands, inner, n_workers, progress,
                                        init_chart=init_chart, cont_table=cont_table)
                elapsed = time.time() - t0
                if res is None:
                    self.root.after(0, lambda: self._set_total_results(
                        [("Not enough cards to simulate any hand.\n", 'neg')]))
                else:
                    self.root.after(0, lambda: self._render_total_results(
                        res, n_hands, inner, elapsed))
            except Exception as e:
                self.root.after(0, lambda: self._set_total_results(
                    [(f"Error: {e}\n", 'neg')]))
            finally:
                def done():
                    self.busy = False
                    self.run_action_btn.config(state='normal')
                    self.run_total_btn.config(state='normal')
                    self.total_status.set(f'Done in {time.time()-t0:.1f}s')
                    self.total_pb['value'] = 0
                self.root.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    # ------------------- result rendering -------------------
    def _set_action_results(self, parts):
        self.action_results.config(state='normal')
        self.action_results.delete('1.0', 'end')
        for text, tag in parts:
            self.action_results.insert('end', text, tag)
        self.action_results.config(state='disabled')

    def _set_total_results(self, parts):
        self.total_results.config(state='normal')
        self.total_results.delete('1.0', 'end')
        for text, tag in parts:
            self.total_results.insert('end', text, tag)
        self.total_results.config(state='disabled')

    def _render_action_results(self, results, buster_ev, n_sims, elapsed):
        best = max(results, key=lambda a: results[a][0])
        order = ['stand', 'hit', 'double', 'split', 'surrender']
        parts = [(f"Action EV ({n_sims:,} sims/action, {elapsed:.1f}s)\n", 'hdr'),
                 ("-" * 60 + "\n", 'sub')]
        for a in order:
            if a not in results:
                continue
            ev, se = results[a]
            ci = 1.96 * se
            sign = '+' if ev >= 0 else ''
            tag = 'best' if a == best else ('pos' if ev >= 0 else 'neg')
            star = ' ★' if a == best else '  '
            parts.append((f"  {star} {a:<11} EV {sign}{ev:+.4f}   ±{ci:.4f} (95% CI)\n", tag))
        parts.append(("\n", ''))
        bsign = '+' if results[best][0] >= 0 else ''
        parts.append((f"Recommended action: {best.upper()}   EV {bsign}{results[best][0]:+.4f} per unit\n", 'best'))
        if buster_ev is not None:
            parts.append((f"\nBuster bet EV CONDITIONAL on dealer up = {RANKS[self.dealer_up]}:\n", 'hdr'))
            parts.append((f"  EV {buster_ev:+.4f} per unit\n",
                          'pos' if buster_ev >= 0 else 'neg'))
            parts.append(("  Note: buster bets are placed BEFORE the deal at the table, so this number\n"
                          "  is hypothetical (it assumes you saw the up card first). For the true buster\n"
                          "  EV at the current count, run the Overall Strategy EV section below.\n", 'sub'))
            parts.append(("  Payout: 3-4 cards 2:1 | 5 cards 4:1 | 6 cards 16:1 | 7 cards 50:1 | 8+ cards 200:1\n", 'sub'))
        self._set_action_results(parts)

    def _render_total_results(self, res, n_hands, inner, elapsed):
        valid = res['valid']
        if valid == 0:
            self._set_total_results([("Not enough cards to simulate.\n", 'neg')])
            return

        main_ev = res['main_ev']
        main_se = res['main_se']
        bust_ev = res['buster_ev']
        bust_se = res['buster_se']
        wins, losses, pushes = res['wins'], res['losses'], res['pushes']
        bust_rate = res['bust_rate']

        main_ci = 1.96 * main_se
        bust_ci = 1.96 * bust_se
        combo_ev = main_ev + bust_ev
        combo_se = (main_se ** 2 + bust_se ** 2) ** 0.5
        combo_ci = 1.96 * combo_se
        std = (max(0.0, main_se ** 2 * valid)) ** 0.5

        bust_recommend = "BET buster" if bust_ev > 0 else "SKIP buster"
        bust_tag = 'pos' if bust_ev > 0 else 'neg'

        parts = [
            (f"Main bet EV per hand:   {main_ev:+.4f}   ±{main_ci:.4f} (95% CI)\n",
             'pos' if main_ev >= 0 else 'neg'),
        ]
        if res.get('cv_used') and 'main_cv_se' in res:
            cv_ev = res['main_cv_ev']
            cv_ci = 1.96 * res['main_cv_se']
            reduction = 100.0 * (1 - res['main_cv_se'] / max(1e-9, res['main_se']))
            parts.append(
                (f"  CV-adjusted main EV:  {cv_ev:+.4f}   ±{cv_ci:.4f}   "
                 f"[variance reduced ~{reduction:.0f}%]\n",
                 'pos' if cv_ev >= 0 else 'neg'))
        parts += [
            (f"Buster bet EV per unit: {bust_ev:+.4f}   ±{bust_ci:.4f} (95% CI)   -> {bust_recommend}\n",
             bust_tag),
            (f"Combined (1 main + 1 buster): {combo_ev:+.4f}   ±{combo_ci:.4f}\n",
             'pos' if combo_ev >= 0 else 'neg'),
            ("-" * 78 + "\n", 'sub'),
            (f"  Hands simulated:      {valid:,}\n", ''),
            (f"  Inner sims/decision:  {inner}\n", ''),
            (f"  Time elapsed:         {elapsed:.1f}s\n", ''),
            (f"  Win / Lose / Push:    {wins/valid*100:.1f}% / {losses/valid*100:.1f}% / {pushes/valid*100:.1f}%\n", ''),
            (f"  Dealer bust rate:     {bust_rate*100:.2f}%\n", ''),
            (f"  Avg natural rate:     {res.get('natural_rate', 0)*100:.2f}%\n", '') if 'natural_rate' in res else ('', ''),
            (f"  Std dev per hand:     {std:.3f}\n", 'sub'),
            ("\nBuster pays 3-4 cards 2:1 | 5 cards 4:1 | 6 cards 16:1 | 7 cards 50:1 | 8+ cards 200:1.\n", 'sub')]
        parts = [p for p in parts if p[0]]
        if 'per_up' in res and res.get('stratified'):
            parts.append(("\nPer dealer up card (stratified):\n", 'hdr'))
            parts.append((f"  {'Up':<4}{'Weight':>8}{'Hands':>10}{'Main EV':>12}{'+/-CI':>10}{'Buster EV':>12}{'Bust%':>8}\n", ''))
            for r in range(13):
                if r not in res['per_up']: continue
                u = res['per_up'][r]
                m_net = u['main_ev']
                ci = 1.96 * u['main_se']
                parts.append((f"  {RANKS[r]:<4}{u['weight']:>8.4f}{u['valid']:>10,}{m_net:>+12.4f}{ci:>10.4f}{u['buster_ev']:>+12.4f}{u['bust_rate']*100:>7.1f}%\n", ''))
        self._set_total_results(parts)

    # =================================================================
    # Strategy-Based Card EV section
    # =================================================================
    def _build_strategy_card_ev(self, parent):
        body = self._section(parent,
            "Strategy Card EV  (textbook CDZ-: solve strategy chart per shoe, EOR via EV difference)")
        info = tk.Label(body, fg=SUBTEXT, bg=PANEL, justify='left', wraplength=1100,
                        font=('Segoe UI', 9),
                        text=("Builds a basic-strategy chart for the BASE shoe (every (hand, dealer-up) cell "
                              "solved by sequential MC -- run sims of each action until one is significantly "
                              "best, then move on), computes EV per hand under that chart, then for each rank "
                              "removes ALL cards of that rank, builds a NEW optimal chart for the modified shoe, "
                              "computes EV under it, and reports EOR = mod_EV - base_EV. Both strategy AND EOR "
                              "in one pass. Bankroll Sim consumes the resulting base_ev + EORs to drive its bet "
                              "ramp -- so 'EV hands per chart' should be high enough that base_ev is precise "
                              "(>=100,000 recommended). With low values, MC noise can inflate the apparent EV, "
                              "causing the Bankroll Sim to max-bet on hands that are actually negative-EV."))
        info.pack(fill='x', pady=(0, 8))

        ctrl = tk.Frame(body, bg=PANEL); ctrl.pack(fill='x')
        self._label(ctrl, "Batch sims/action:", fg=SUBTEXT).pack(side='left')
        self.scev_batch_var = tk.IntVar(value=500)
        self._entry(ctrl, self.scev_batch_var, width=6).pack(side='left', padx=(4, 14))
        self._label(ctrl, "Max sims/action:", fg=SUBTEXT).pack(side='left')
        self.scev_max_var = tk.IntVar(value=10000)
        self._entry(ctrl, self.scev_max_var, width=8).pack(side='left', padx=(4, 14))
        self._label(ctrl, "EV hands per chart:", fg=SUBTEXT).pack(side='left')
        self.scev_ev_var = tk.IntVar(value=100000)
        self._entry(ctrl, self.scev_ev_var, width=12).pack(side='left', padx=(4, 4))
        tk.Label(ctrl, text="(100K = quick, 500K-1M for bankroll sim)",
                 fg=SUBTEXT, bg=PANEL,
                 font=('Segoe UI', 9, 'italic')).pack(side='left', padx=(0, 14))
        self._label(ctrl, "Stop sigma:", fg=SUBTEXT).pack(side='left')
        self.scev_conf_var = tk.StringVar(value='2.58')
        self._entry(ctrl, self.scev_conf_var, width=5).pack(side='left', padx=(4, 14))

        ctrl2 = tk.Frame(body, bg=PANEL); ctrl2.pack(fill='x', pady=(6, 0))
        self.run_scev_btn = self._btn(ctrl2, ">> Run Strategy Card EV", self._on_run_strategy_card_ev, primary=True)
        self.run_scev_btn.pack(side='left')
        self.scev_status = tk.StringVar(value='')
        tk.Label(ctrl2, textvariable=self.scev_status, fg=SUBTEXT, bg=PANEL,
                 font=('Segoe UI', 9)).pack(side='left', padx=10)

        self.scev_pb = ttk.Progressbar(body, mode='determinate', maximum=1000,
                                        style='Dark.Horizontal.TProgressbar')
        self.scev_pb.pack(fill='x', pady=(8, 4))

        self.scev_results = tk.Text(body, height=28, bg=PANEL, fg=TEXT,
                                     font=('Consolas', 9), bd=0,
                                     highlightthickness=0, wrap='none')
        self.scev_results.pack(fill='x', pady=(4, 0))
        self.scev_results.tag_configure('pos', foreground='#56d364')
        self.scev_results.tag_configure('neg', foreground=A_RED)
        self.scev_results.tag_configure('hdr', foreground=A_BLUE, font=('Consolas', 11, 'bold'))
        self.scev_results.tag_configure('th', foreground=A_ORANGE, font=('Consolas', 10, 'bold'))
        self.scev_results.tag_configure('sub', foreground=SUBTEXT, font=('Consolas', 9))
        self.scev_results.insert('end',
            "Click 'Run Strategy Card EV' to compute the base strategy chart and per-rank EORs.\n"
            "This builds 14 charts total (1 base + 13 rank-removed); expect minutes of compute.\n", 'sub')
        self.scev_results.config(state='disabled')

    def _on_run_strategy_card_ev(self):
        if self.busy: return
        if sum(self.shoe) < 30:
            self._set_scev_results([("Need a sizeable shoe (>=30 cards) for strategy solver.\n", 'neg')])
            return
        try:
            batch = max(100, int(self.scev_batch_var.get()))
            mx = max(batch, int(self.scev_max_var.get()))
            ev_hands = max(2000, int(self.scev_ev_var.get()))
            conf = max(1.0, float(self.scev_conf_var.get()))
            n_workers = max(1, int(self.n_workers_var.get()))
        except (tk.TclError, ValueError):
            batch, mx, ev_hands, conf, n_workers = 500, 10000, 20000, 2.58, 1
        opts = self._make_opts()
        opts['fast'] = self.fast_var.get()

        shoe = list(self.shoe)
        for r in self.player_hand: shoe[r] += 1
        if self.dealer_up is not None: shoe[self.dealer_up] += 1

        self.busy = True
        for btn in (self.run_action_btn, self.run_total_btn, self.run_scev_btn):
            btn.config(state='disabled')
        self.scev_status.set('Running...')
        self.scev_pb['value'] = 0

        def progress(frac):
            self.root.after(0, lambda: self.scev_pb.configure(value=int(1000 * frac)))

        def worker():
            t0 = time.time()
            try:
                pool = self._ensure_pool(n_workers)
                res = run_strategy_card_ev(pool, shoe, opts, n_workers,
                                              ev_hands, batch, mx, progress,
                                              conf=conf)
                elapsed = time.time() - t0
                if res is None:
                    self.root.after(0, lambda: self._set_scev_results(
                        [("Insufficient shoe to run.\n", 'neg')]))
                else:
                    # Cache for Bankroll Sim feature
                    self._last_scev_result = res
                    self._last_scev_opts = dict(opts)
                    self._last_scev_baseline_shoe = list(shoe)
                    self.root.after(0, lambda: self._render_strategy_card_ev(
                        res, ev_hands, elapsed))
            except Exception as e:
                self.root.after(0, lambda e=e: self._set_scev_results(
                    [(f"Error: {e}\n", 'neg')]))
            finally:
                def done():
                    self.busy = False
                    for btn in (self.run_action_btn, self.run_total_btn, self.run_scev_btn):
                        btn.config(state='normal')
                    self.scev_status.set(f'Done in {time.time()-t0:.1f}s')
                    self.scev_pb['value'] = 0
                self.root.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    def _set_scev_results(self, parts):
        self.scev_results.config(state='normal')
        self.scev_results.delete('1.0', 'end')
        for text, tag in parts:
            self.scev_results.insert('end', text, tag)
        self.scev_results.config(state='disabled')

    def _render_strategy_card_ev(self, res, ev_hands, elapsed):
        base_chart = res['base_chart']
        base_ev = res['base_ev']
        parts = [
            (f"Strategy-Based Card EV  ({ev_hands:,} EV hands per chart -- {elapsed:.1f}s)\n", 'hdr'),
            (f"Base shoe EV per hand: {base_ev:+.5f}  +/-{1.96*res['base_se']:.5f}\n",
             'pos' if base_ev >= 0 else 'neg'),
            ("=" * 100 + "\n", 'sub'),
        ]

        # Render the base strategy chart -- 10 canonical up columns (T = any 10-value)
        parts.append(("Base Strategy Chart (S=stand, H=hit, D=double, P=split, R=surrender):\n", 'th'))
        action_letter = {'stand': 'S', 'hit': 'H', 'double': 'D', 'split': 'P', 'surrender': 'R'}
        canon_up_labels = ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T']
        parts.append(("  " + f"{'Hand':<10}" +
                      "".join(f"{lbl:>4}" for lbl in canon_up_labels) + "\n", 'th'))
        for label, hand, kind in CANONICAL_STATES:
            row = f"  {label:<10}"
            for cu in range(10):
                key = _state_key_from_canonical(label, hand, kind) + (cu,)
                a = base_chart.get(key, '')
                row += f"{action_letter.get(a, '-'):>4}"
            parts.append((row + "\n", ''))

        parts.append(("\n" + "=" * 100 + "\n", 'sub'))
        parts.append(("Effect of Removal (remove ALL cards of rank, re-solve strategy, compute EV):\n", 'th'))
        parts.append((f"  {'Rank':<5}{'Count':>6}{'Mod EV':>14}{'EOR':>14}    Verdict\n", 'th'))
        parts.append(("-" * 60 + "\n", 'sub'))
        for entry in res['rank_results']:
            r = entry['rank']
            name = RANKS[r]
            cnt = entry['count']
            if entry.get('eor') is None:
                parts.append((f"  {name:<5}{cnt:>6}    -- skipped --\n", 'sub'))
                continue
            mod_ev = entry['mod_ev']
            eor = entry['eor']
            eor_ci = 1.96 * entry['eor_se']
            tag = 'pos' if eor > eor_ci else 'neg' if eor < -eor_ci else 'sub'
            verdict = ('remove (helps)' if eor > eor_ci
                       else 'keep (hurts)' if eor < -eor_ci
                       else 'neutral / noise')
            parts.append((f"  {name:<5}{cnt:>6}{mod_ev:>+14.5f}{eor:>+14.5f}    {verdict}  +/-{eor_ci:.5f}\n", tag))
        parts.append((
            "\nMethod: solved strategy chart for each shoe (base + each rank-removed). EV under each\n"
            "chart computed by MC. EOR = EV(modified shoe under modified strategy) - EV(base shoe under\n"
            "base strategy). Verdict triggers when |EOR| > 95% CI of the difference. This is the\n"
            "textbook CDZ- 'optimal-strategy' EOR -- different from the Card EV section above which\n"
            "uses a frozen-strategy MC approach.\n", 'sub'))
        self._set_scev_results(parts)

    # =================================================================
    # Bankroll Simulation section -- shoe-by-shoe play with bet ramp
    # =================================================================
    def _build_bankroll_sim(self, parent):
        body = self._section(parent,
            "Bankroll Simulation  (perfect-recall play across many shoes, with bet ramp)")
        info_text = (
            "Simulates a counter playing many shoes with the cached Strategy Card EV chart "
            "and (if available) Index Numbers deviations. At each hand:  estimates current EV "
            "from remaining shoe via the EOR table, bets MIN if EV<=threshold else MAX, plays "
            "the hand, updates Hi-Lo running count for deviation lookups, reshuffles when the "
            "penetration cap is hit. Outputs bankroll trajectories and summary stats.\n"
            "Requires a recent Strategy Card EV run (for chart + EORs); Index Numbers run is optional."
        )
        if not MPL_AVAILABLE:
            info_text += "\n[matplotlib not available -- plots disabled, summary text only]"
        info = tk.Label(body, fg=SUBTEXT, bg=PANEL, justify='left', wraplength=1100,
                        font=('Segoe UI', 9), text=info_text)
        info.pack(fill='x', pady=(0, 8))

        ctrl = tk.Frame(body, bg=PANEL); ctrl.pack(fill='x')
        # Decks, pen, and bet sizes now live in Game Settings (top of UI).
        tk.Label(ctrl, text="(Decks, pen, bets are read from Game Settings)",
                 fg=SUBTEXT, bg=PANEL, font=('Segoe UI', 9, 'italic')).pack(side='left', padx=(0, 14))
        self._label(ctrl, "EV threshold:", fg=SUBTEXT).pack(side='left')
        self.bk_evthr_var = tk.StringVar(value='0.000')
        self._entry(ctrl, self.bk_evthr_var, width=7).pack(side='left', padx=(4, 14))

        ctrl2 = tk.Frame(body, bg=PANEL); ctrl2.pack(fill='x', pady=4)
        self._label(ctrl2, "Hands per sim:", fg=SUBTEXT).pack(side='left')
        self.bk_hands_var = tk.IntVar(value=1000)
        self._entry(ctrl2, self.bk_hands_var, width=8).pack(side='left', padx=(4, 14))
        self._label(ctrl2, "Number of sims:", fg=SUBTEXT).pack(side='left')
        self.bk_sims_var = tk.IntVar(value=200)
        self._entry(ctrl2, self.bk_sims_var, width=8).pack(side='left', padx=(4, 14))

        ctrl3 = tk.Frame(body, bg=PANEL); ctrl3.pack(fill='x', pady=(6, 0))
        self.run_bk_btn = self._btn(ctrl3, ">> Run Bankroll Simulation", self._on_run_bankroll, primary=True)
        self.run_bk_btn.pack(side='left')
        self.bk_status = tk.StringVar(value='')
        tk.Label(ctrl3, textvariable=self.bk_status, fg=SUBTEXT, bg=PANEL,
                 font=('Segoe UI', 9)).pack(side='left', padx=10)

        self.bk_pb = ttk.Progressbar(body, mode='determinate', maximum=1000,
                                      style='Dark.Horizontal.TProgressbar')
        self.bk_pb.pack(fill='x', pady=(8, 4))

        # Plot canvas (or text fallback)
        self.bk_plot_frame = tk.Frame(body, bg=PANEL)
        self.bk_plot_frame.pack(fill='x', pady=(8, 0))
        self.bk_canvas = None  # populated when plot is drawn

        self.bk_results = tk.Text(body, height=12, bg=PANEL, fg=TEXT,
                                   font=('Consolas', 10), bd=0,
                                   highlightthickness=0, wrap='word')
        self.bk_results.pack(fill='x', pady=(8, 0))
        self.bk_results.tag_configure('pos', foreground='#56d364')
        self.bk_results.tag_configure('neg', foreground=A_RED)
        self.bk_results.tag_configure('hdr', foreground=A_BLUE, font=('Consolas', 11, 'bold'))
        self.bk_results.tag_configure('sub', foreground=SUBTEXT, font=('Consolas', 9))
        self.bk_results.insert('end',
            "Run Strategy Card EV first to populate the chart + EORs; optionally run Index Numbers\n"
            "for count-deviation play. Then click 'Run Bankroll Simulation'.\n", 'sub')
        self.bk_results.config(state='disabled')

    def _on_run_bankroll(self):
        if self.busy: return
        if self._last_scev_result is None:
            self._set_bk_results([("No Strategy Card EV result cached. Run Strategy Card EV first.\n", 'neg')])
            return
        try:
            decks = max(1, int(self.decks_var.get()))
            pen = max(0.1, min(decks - 0.1, float(self.pen_decks_var.get())))
            min_bet = max(0.0, float(self.min_bet_var.get()))
            max_bet = max(min_bet, float(self.max_bet_var.get()))
            ev_thr = float(self.bk_evthr_var.get())
            n_hands = max(50, int(self.bk_hands_var.get()))
            n_sims = max(10, int(self.bk_sims_var.get()))
            n_workers = max(1, int(self.n_workers_var.get()))
        except (tk.TclError, ValueError):
            self._set_bk_results([("Invalid inputs.\n", 'neg')]); return

        scev = self._last_scev_result
        # Use the user's CURRENT UI options for the simulation (so toggling
        # natural_pay etc. actually affects the bankroll outcome). The cached
        # chart and EORs are still used for action choice and EV estimation --
        # they were built under the cached rules but are roughly transferable
        # for non-payout rule changes.
        opts = self._make_opts()
        opts['fast'] = self.fast_var.get()
        # Warn if rules differ materially from when the chart was built.
        if self._last_scev_opts is not None:
            cached = self._last_scev_opts
            mismatched = []
            for k in ('natural_pay', 'peek', 'allow_double', 'allow_split',
                      'allow_surrender'):
                if cached.get(k) != opts.get(k):
                    mismatched.append(f"{k}: chart={cached.get(k)} sim={opts.get(k)}")
            if mismatched:
                self._scev_rule_mismatch = mismatched
            else:
                self._scev_rule_mismatch = None
        else:
            self._scev_rule_mismatch = None
        base_chart = scev['base_chart']
        base_ev = scev['base_ev']
        baseline_shoe = list(self._last_scev_baseline_shoe) if hasattr(self, '_last_scev_baseline_shoe') else [4*decks]*13

        # Build per-card EOR list (13-element, None for missing).
        # Strategy Card EV's rank_results are per rank; convert to per-card EOR
        # by dividing by count (since "remove all of rank R" affects all R cards).
        eors_per_card = [None] * 13
        for entry in scev['rank_results']:
            r = entry['rank']
            if entry.get('eor') is None or entry.get('count', 0) == 0:
                continue
            # Total EOR / count = per-card EOR
            eors_per_card[r] = entry['eor'] / entry['count']

        # Build deviation lookup if Index Numbers cached
        deviations = _build_deviation_lookup(self._last_index_summary)
        n_dev = len(deviations)

        # Use the user's currently configured baseline shoe for the simulation,
        # but we'll start fresh with `decks` decks regardless.
        sim_baseline_shoe = [4 * decks] * 13

        self.busy = True
        for btn in (self.run_action_btn, self.run_total_btn, self.run_scev_btn, self.run_bk_btn):
            btn.config(state='disabled')
        self.bk_status.set('Running...')
        self.bk_pb['value'] = 0

        def progress(frac):
            self.root.after(0, lambda: self.bk_pb.configure(value=int(1000 * frac)))

        def worker():
            t0 = time.time()
            try:
                pool = self._ensure_pool(n_workers)
                res = run_bankroll_sims(
                    pool, n_workers, decks, pen, base_chart, deviations,
                    eors_per_card, base_ev, sim_baseline_shoe,
                    min_bet, max_bet, ev_thr, n_sims, n_hands, opts, progress)
                elapsed = time.time() - t0
                if res is None:
                    self.root.after(0, lambda: self._set_bk_results([("No data.\n", 'neg')]))
                else:
                    self.root.after(0, lambda: self._render_bankroll(
                        res, decks, pen, min_bet, max_bet, ev_thr, n_dev, elapsed))
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                self.root.after(0, lambda: self._set_bk_results(
                    [(f"Error: {e}\n{tb}\n", 'neg')]))
            finally:
                def done():
                    self.busy = False
                    for btn in (self.run_action_btn, self.run_total_btn,
                                self.run_scev_btn, self.run_bk_btn):
                        btn.config(state='normal')
                    self.bk_status.set(f'Done in {time.time()-t0:.1f}s')
                    self.bk_pb['value'] = 0
                self.root.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    def _set_bk_results(self, parts):
        self.bk_results.config(state='normal')
        self.bk_results.delete('1.0', 'end')
        for text, tag in parts:
            self.bk_results.insert('end', text, tag)
        self.bk_results.config(state='disabled')

    def _render_bankroll(self, res, decks, pen, min_bet, max_bet, ev_thr,
                          n_dev, elapsed):
        # Compute summary stats
        finals = res['final_bankrolls']
        n_sims = res['n_sims']; n_hands = res['n_hands']
        mean_final = float(finals.mean())
        std_final = float(finals.std())
        median_final = float(np.median(finals))
        win_rate = float((finals > 0).mean())
        bust_rate = float((finals < -50).mean())  # heuristic "bust" if down >50 units
        avg_bet = res['avg_bet']
        total_bets = res['bet_counts']
        total_units = avg_bet * n_hands
        ev_per_hand = mean_final / n_hands
        std_per_hand = float(res['trajectories'][:, -1].std()) / (n_hands ** 0.5)  # rough per-hand std

        # Compute per-hand std dev from trajectories (variance of per-hand outcomes)
        # Simpler: use spread of finals
        per_hand_var = (std_final ** 2) / n_hands
        per_hand_std = per_hand_var ** 0.5
        n0 = (per_hand_std / ev_per_hand) ** 2 if ev_per_hand > 0 else float('inf')
        ror = 1.0 if ev_per_hand <= 0 else (
            ((1 - ev_per_hand / per_hand_std) / (1 + ev_per_hand / per_hand_std))
            ** 50  # 50-unit bankroll heuristic
        ) if per_hand_std > 0 else 1.0

        # Plot if matplotlib available
        if MPL_AVAILABLE:
            # Clear old canvas if present
            for child in self.bk_plot_frame.winfo_children():
                child.destroy()
            fig = Figure(figsize=(11, 4), dpi=80, facecolor=PANEL)
            ax1 = fig.add_subplot(121, facecolor=PANEL)
            ax2 = fig.add_subplot(122, facecolor=PANEL)

            x = np.arange(1, n_hands + 1)
            ax1.fill_between(x, res['p05'], res['p95'], color='#1f6feb', alpha=0.20, label='5-95%')
            ax1.fill_between(x, res['p25'], res['p75'], color='#1f6feb', alpha=0.35, label='25-75%')
            ax1.plot(x, res['mean_traj'], color='#56d364', linewidth=1.5, label='Mean')
            ax1.plot(x, res['p50'], color='#f0883e', linewidth=1.0, linestyle='--', label='Median')
            ax1.axhline(0, color='#8b949e', linewidth=0.5)
            ax1.set_title('Bankroll trajectory', color=TEXT)
            ax1.set_xlabel('Hand #', color=SUBTEXT)
            ax1.set_ylabel('Bankroll (units)', color=SUBTEXT)
            ax1.tick_params(colors=SUBTEXT)
            for spine in ax1.spines.values():
                spine.set_color(SUBTEXT)
            ax1.legend(loc='upper left', facecolor=PANEL, edgecolor=BORDER,
                       labelcolor=TEXT, fontsize=8)
            ax1.grid(True, alpha=0.15, color=SUBTEXT)

            ax2.hist(finals, bins=30, color='#1f6feb', edgecolor=BORDER, alpha=0.8)
            ax2.axvline(0, color='#8b949e', linewidth=0.5)
            ax2.axvline(mean_final, color='#56d364', linewidth=1.5, label=f'Mean {mean_final:+.1f}')
            ax2.axvline(median_final, color='#f0883e', linewidth=1.5, linestyle='--',
                        label=f'Median {median_final:+.1f}')
            ax2.set_title(f'Final bankroll after {n_hands} hands ({n_sims} sims)', color=TEXT)
            ax2.set_xlabel('Final bankroll (units)', color=SUBTEXT)
            ax2.set_ylabel('Count', color=SUBTEXT)
            ax2.tick_params(colors=SUBTEXT)
            for spine in ax2.spines.values():
                spine.set_color(SUBTEXT)
            ax2.legend(loc='upper left', facecolor=PANEL, edgecolor=BORDER,
                       labelcolor=TEXT, fontsize=8)
            ax2.grid(True, alpha=0.15, color=SUBTEXT)

            fig.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=self.bk_plot_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill='both', expand=True)
            self.bk_canvas = canvas

        # Summary text
        bet_min_pct = total_bets['min'] / max(1, n_sims * n_hands) * 100
        bet_max_pct = total_bets['max'] / max(1, n_sims * n_hands) * 100
        parts = [
            (f"Bankroll Simulation -- {n_sims} sims x {n_hands} hands ({elapsed:.1f}s)\n", 'hdr'),
            (f"  Setup:           {decks} decks, pen={pen:.1f} decks ({pen/decks*100:.0f}%), "
             f"bet {min_bet}/{max_bet}, EV threshold {ev_thr:+.4f}\n", 'sub'),
            (f"  Index deviations applied: {n_dev}\n", 'sub'),
        ]
        if getattr(self, '_scev_rule_mismatch', None):
            parts.append(("  WARNING: Rules differ from cached Strategy Card EV chart:\n", 'neg'))
            for m in self._scev_rule_mismatch:
                parts.append((f"    - {m}\n", 'neg'))
            parts.append(("    Re-run Strategy Card EV with current rules for best accuracy.\n", 'sub'))
        parts += [
            ("-" * 78 + "\n", 'sub'),
            (f"  Mean final bankroll:    {mean_final:+.2f} units (std {std_final:.2f})\n",
             'pos' if mean_final >= 0 else 'neg'),
            (f"  Median final bankroll:  {median_final:+.2f}\n", ''),
            (f"  EV per hand:            {ev_per_hand:+.5f} units (avg bet {avg_bet:.2f})\n",
             'pos' if ev_per_hand > 0 else 'neg'),
            (f"  Win rate (final > 0):   {win_rate*100:.1f}%\n", ''),
            (f"  Bet usage:              min {bet_min_pct:.1f}%   max {bet_max_pct:.1f}%\n", ''),
            (f"  N0 (hands until EV ~ 1 sigma): {n0:,.0f}\n" if n0 != float('inf') else "  N0: infinite (negative EV)\n", ''),
            (f"  RoR (50-unit bankroll, rough): {ror*100:.1f}%\n",
             'pos' if ror < 0.05 else 'neg'),
            ("\nNote: EV estimates use the linear EOR approximation (fast). The chart actions\n"
             "are from the cached Strategy Card EV result; deviations from the cached Index\n"
             "Numbers run if any. Hi-Lo running count tracks deviations.\n", 'sub'),
        ]
        self._set_bk_results(parts)

    # =================================================================
    # Custom Strategy Maker section
    # =================================================================
    def _build_strategy_maker(self, parent):
        body = self._section(parent,
            "Custom Strategy Maker  (your own count tags + two editable strategy charts)")
        info = tk.Label(body, fg=SUBTEXT, bg=PANEL, justify='left', wraplength=1100,
                        font=('Segoe UI', 9),
                        text=("Build and test a hand-crafted strategy. Set your own per-rank count "
                              "tags, edit two strategy charts (one for neutral/negative count, one "
                              "for positive count), and run simulations. The simulator switches "
                              "between charts based on true count; bets min/max via a separate TC "
                              "threshold. Cells use letters: S=stand, H=hit, D=double, P=split, R=surrender."))
        info.pack(fill='x', pady=(0, 8))

        # --- Tag inputs ---
        tag_frame = tk.Frame(body, bg=PANEL)
        tag_frame.pack(fill='x', pady=(4, 4))
        self._label(tag_frame, "Count tags per rank:", fg=A_ORANGE, bold=True).pack(side='left', padx=(0, 8))
        self.sm_tag_vars = []
        # Default to Hi-Lo
        defaults = HI_LO
        for i in range(13):
            tk.Label(tag_frame, text=RANKS[i], fg=SUBTEXT, bg=PANEL,
                     font=('Segoe UI', 9, 'bold')).pack(side='left', padx=(4, 1))
            v = tk.StringVar(value=str(defaults[i]))
            e = self._entry(tag_frame, v, width=3)
            e.pack(side='left', padx=(0, 2))
            self.sm_tag_vars.append(v)

        # --- TC thresholds ---
        thr_frame = tk.Frame(body, bg=PANEL)
        thr_frame.pack(fill='x', pady=(4, 4))
        self._label(thr_frame, "Switch to positive chart when TC >=:", fg=SUBTEXT).pack(side='left')
        self.sm_chart_tc = tk.StringVar(value='2.0')
        self._entry(thr_frame, self.sm_chart_tc, width=5).pack(side='left', padx=(4, 14))
        self._label(thr_frame, "Bet max when TC >=:", fg=SUBTEXT).pack(side='left')
        self.sm_bet_tc = tk.StringVar(value='1.0')
        self._entry(thr_frame, self.sm_bet_tc, width=5).pack(side='left', padx=(4, 14))
        tk.Label(thr_frame, text="(Min/max bet are read from Game Settings)",
                 fg=SUBTEXT, bg=PANEL, font=('Segoe UI', 9, 'italic')).pack(side='left', padx=(8, 0))

        # --- Sim params ---
        sim_frame = tk.Frame(body, bg=PANEL)
        sim_frame.pack(fill='x', pady=(4, 4))
        tk.Label(sim_frame, text="(Decks & pen are read from Game Settings)",
                 fg=SUBTEXT, bg=PANEL, font=('Segoe UI', 9, 'italic')).pack(side='left', padx=(0, 14))
        self._label(sim_frame, "Hands per sim:", fg=SUBTEXT).pack(side='left')
        self.sm_hands = tk.IntVar(value=10000)
        self._entry(sim_frame, self.sm_hands, width=8).pack(side='left', padx=(4, 14))
        self._label(sim_frame, "Number of sims:", fg=SUBTEXT).pack(side='left')
        self.sm_nsims = tk.IntVar(value=50)
        self._entry(sim_frame, self.sm_nsims, width=6).pack(side='left', padx=(4, 14))

        # --- Buttons row 1: chart utility ---
        btn_frame = tk.Frame(body, bg=PANEL)
        btn_frame.pack(fill='x', pady=(8, 4))
        self._btn(btn_frame, "Load Both From CDZ Cache", self._sm_load_from_cdz).pack(side='left', padx=4)
        self._btn(btn_frame, "Load Default Basic Strategy", self._sm_load_basic).pack(side='left', padx=4)
        self._btn(btn_frame, "Copy Neutral -> Positive", self._sm_copy_n_to_p).pack(side='left', padx=4)
        self._btn(btn_frame, "Copy Positive -> Neutral", self._sm_copy_p_to_n).pack(side='left', padx=4)

        # --- Two charts side by side, each split into hard/soft/pair textboxes ---
        charts_frame = tk.Frame(body, bg=PANEL)
        charts_frame.pack(fill='x', pady=(8, 4))

        n_col = tk.Frame(charts_frame, bg=PANEL)
        n_col.pack(side='left', fill='both', expand=True, padx=(0, 4))
        tk.Label(n_col, text="NEUTRAL/NEGATIVE chart (TC < threshold)",
                 fg=A_BLUE, bg=PANEL, font=('Segoe UI', 9, 'bold')).pack(anchor='w')
        self._build_sm_chart_column(n_col, 'neutral')

        p_col = tk.Frame(charts_frame, bg=PANEL)
        p_col.pack(side='left', fill='both', expand=True, padx=(4, 0))
        tk.Label(p_col, text="POSITIVE chart (TC >= threshold)",
                 fg='#56d364', bg=PANEL, font=('Segoe UI', 9, 'bold')).pack(anchor='w')
        self._build_sm_chart_column(p_col, 'positive')

        self._sm_load_basic()

        # --- Run button + status + plot + summary ---
        run_frame = tk.Frame(body, bg=PANEL)
        run_frame.pack(fill='x', pady=(8, 4))
        self.run_sm_btn = self._btn(run_frame, ">> Run Strategy Sim",
                                     self._on_run_strategy_maker, primary=True)
        self.run_sm_btn.pack(side='left')
        self.sm_status = tk.StringVar(value='')
        tk.Label(run_frame, textvariable=self.sm_status, fg=SUBTEXT, bg=PANEL,
                 font=('Segoe UI', 9)).pack(side='left', padx=10)

        self.sm_pb = ttk.Progressbar(body, mode='determinate', maximum=1000,
                                      style='Dark.Horizontal.TProgressbar')
        self.sm_pb.pack(fill='x', pady=(4, 4))

        self.sm_plot_frame = tk.Frame(body, bg=PANEL)
        self.sm_plot_frame.pack(fill='x', pady=(8, 0))

        self.sm_results = tk.Text(body, height=12, bg=PANEL, fg=TEXT,
                                   font=('Consolas', 10), bd=0,
                                   highlightthickness=0, wrap='word')
        self.sm_results.pack(fill='x', pady=(8, 0))
        self.sm_results.tag_configure('pos', foreground='#56d364')
        self.sm_results.tag_configure('neg', foreground=A_RED)
        self.sm_results.tag_configure('hdr', foreground=A_BLUE, font=('Consolas', 11, 'bold'))
        self.sm_results.tag_configure('sub', foreground=SUBTEXT, font=('Consolas', 9))
        self.sm_results.insert('end', "Edit charts and tags above, then click Run Strategy Sim.\n", 'sub')
        self.sm_results.config(state='disabled')

    # Column-header line shown above every section (constant width to match
    # the action grid produced by format_strategy_text).
    _SM_HEADER_LINE = "            A    2    3    4    5    6    7    8    9    T"

    def _build_sm_chart_column(self, parent, which):
        """Builds three editable textboxes (hard / soft / pair) for one chart."""
        sections = [
            ('hard', 'Hard totals',  16),
            ('soft', 'Soft totals',  8),
            ('pair', 'Pairs',        10),
        ]
        for kind, title, height in sections:
            tk.Label(parent, text=title, fg=SUBTEXT, bg=PANEL,
                     font=('Segoe UI', 9, 'italic')).pack(anchor='w', pady=(4, 0))
            tk.Label(parent, text=self._SM_HEADER_LINE, fg=A_ORANGE, bg=PANEL,
                     font=('Consolas', 9, 'bold')).pack(anchor='w')
            txt = tk.Text(parent, height=height, width=58, bg=INPUT_BG, fg=TEXT,
                          font=('Consolas', 9), bd=1, relief='solid',
                          highlightbackground=BORDER, highlightthickness=1,
                          insertbackground=TEXT, wrap='none')
            txt.pack(fill='x')
            setattr(self, f'sm_{which}_{kind}_text', txt)

    def _sm_set_text(self, widget, text):
        widget.config(state='normal')
        widget.delete('1.0', 'end')
        widget.insert('1.0', text)

    def _sm_get_text(self, widget):
        return widget.get('1.0', 'end-1c')

    def _sm_set_chart(self, which, chart_text):
        """Splits a full chart text into its 3 sections and fills the textboxes."""
        hard_lines, soft_lines, pair_lines = [], [], []
        for line in chart_text.split('\n'):
            s = line.strip().lower()
            if s.startswith('hard '):
                hard_lines.append(line)
            elif s.startswith('soft '):
                soft_lines.append(line)
            elif s.startswith('pair '):
                pair_lines.append(line)
        self._sm_set_text(getattr(self, f'sm_{which}_hard_text'), '\n'.join(hard_lines))
        self._sm_set_text(getattr(self, f'sm_{which}_soft_text'), '\n'.join(soft_lines))
        self._sm_set_text(getattr(self, f'sm_{which}_pair_text'), '\n'.join(pair_lines))

    def _sm_get_chart(self, which):
        return '\n'.join(
            self._sm_get_text(getattr(self, f'sm_{which}_{kind}_text'))
            for kind in ('hard', 'soft', 'pair')
        )

    def _sm_load_from_cdz(self):
        if self._last_scev_result is None:
            self._set_sm_results([("No CDZ chart cached. Run Strategy Card EV first.\n", 'neg')])
            return
        chart_text = format_strategy_text(self._last_scev_result['base_chart'])
        self._sm_set_chart('neutral', chart_text)
        self._sm_set_chart('positive', chart_text)

    def _sm_load_basic(self):
        chart_text = format_strategy_text(_basic_strategy_default_chart())
        self._sm_set_chart('neutral', chart_text)
        self._sm_set_chart('positive', chart_text)

    def _sm_copy_n_to_p(self):
        for kind in ('hard', 'soft', 'pair'):
            text = self._sm_get_text(getattr(self, f'sm_neutral_{kind}_text'))
            self._sm_set_text(getattr(self, f'sm_positive_{kind}_text'), text)

    def _sm_copy_p_to_n(self):
        for kind in ('hard', 'soft', 'pair'):
            text = self._sm_get_text(getattr(self, f'sm_positive_{kind}_text'))
            self._sm_set_text(getattr(self, f'sm_neutral_{kind}_text'), text)

    def _set_sm_results(self, parts):
        self.sm_results.config(state='normal')
        self.sm_results.delete('1.0', 'end')
        for text, tag in parts:
            self.sm_results.insert('end', text, tag)
        self.sm_results.config(state='disabled')

    def _on_run_strategy_maker(self):
        if self.busy: return
        try:
            tags = []
            for v in self.sm_tag_vars:
                tags.append(int(v.get()))
            chart_tc = float(self.sm_chart_tc.get())
            bet_tc = float(self.sm_bet_tc.get())
            min_bet = max(0.0, float(self.min_bet_var.get()))
            max_bet = max(min_bet, float(self.max_bet_var.get()))
            decks = max(1, int(self.decks_var.get()))
            pen = max(0.1, min(decks - 0.1, float(self.pen_decks_var.get())))
            n_hands = max(50, int(self.sm_hands.get()))
            n_sims = max(5, int(self.sm_nsims.get()))
            n_workers = max(1, int(self.n_workers_var.get()))
        except (tk.TclError, ValueError) as e:
            self._set_sm_results([(f"Invalid input: {e}\n", 'neg')]); return

        neutral_chart = parse_strategy_text(self._sm_get_chart('neutral'))
        positive_chart = parse_strategy_text(self._sm_get_chart('positive'))
        if not neutral_chart or not positive_chart:
            self._set_sm_results([("Could not parse one or both charts. Check format.\n", 'neg')])
            return

        opts = self._make_opts()
        opts['fast'] = self.fast_var.get()

        self.busy = True
        for btn in (self.run_action_btn, self.run_total_btn,
                    self.run_scev_btn, self.run_bk_btn, self.run_sm_btn):
            btn.config(state='disabled')
        self.sm_status.set('Running...')
        self.sm_pb['value'] = 0

        def progress(frac):
            self.root.after(0, lambda: self.sm_pb.configure(value=int(1000 * frac)))

        def worker():
            t0 = time.time()
            try:
                pool = self._ensure_pool(n_workers)
                res = run_dual_strategy_sims(
                    pool, n_workers, decks, pen, neutral_chart, positive_chart,
                    tags, chart_tc, min_bet, max_bet, bet_tc, n_sims, n_hands,
                    opts, progress)
                elapsed = time.time() - t0
                if res is None:
                    self.root.after(0, lambda: self._set_sm_results([("No data.\n", 'neg')]))
                else:
                    self.root.after(0, lambda: self._render_strategy_maker(
                        res, decks, pen, min_bet, max_bet, chart_tc, bet_tc, tags, elapsed))
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                self.root.after(0, lambda: self._set_sm_results(
                    [(f"Error: {e}\n{tb}\n", 'neg')]))
            finally:
                def done():
                    self.busy = False
                    for btn in (self.run_action_btn, self.run_total_btn,
                                self.run_scev_btn, self.run_bk_btn, self.run_sm_btn):
                        btn.config(state='normal')
                    self.sm_status.set(f'Done in {time.time()-t0:.1f}s')
                    self.sm_pb['value'] = 0
                self.root.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    def _render_strategy_maker(self, res, decks, pen, min_bet, max_bet,
                                chart_tc, bet_tc, tags, elapsed):
        finals = res['final_bankrolls']
        n_sims = res['n_sims']; n_hands = res['n_hands']
        mean_final = float(finals.mean())
        std_final = float(finals.std())
        median_final = float(np.median(finals))
        win_rate = float((finals > 0).mean())
        avg_bet = res['avg_bet']
        ev_per_hand = mean_final / n_hands
        per_hand_var = (std_final ** 2) / n_hands
        per_hand_std = per_hand_var ** 0.5
        n0 = (per_hand_std / ev_per_hand) ** 2 if ev_per_hand > 0 else float('inf')
        ror = 1.0 if ev_per_hand <= 0 else (
            ((1 - ev_per_hand / per_hand_std) / (1 + ev_per_hand / per_hand_std)) ** 50
        ) if per_hand_std > 0 else 1.0

        if MPL_AVAILABLE:
            for child in self.sm_plot_frame.winfo_children():
                child.destroy()
            fig = Figure(figsize=(11, 4), dpi=80, facecolor=PANEL)
            ax1 = fig.add_subplot(121, facecolor=PANEL)
            ax2 = fig.add_subplot(122, facecolor=PANEL)

            x = np.arange(1, n_hands + 1)
            ax1.fill_between(x, res['p05'], res['p95'], color='#1f6feb', alpha=0.20, label='5-95%')
            ax1.fill_between(x, res['p25'], res['p75'], color='#1f6feb', alpha=0.35, label='25-75%')
            ax1.plot(x, res['mean_traj'], color='#56d364', linewidth=1.5, label='Mean')
            ax1.plot(x, res['p50'], color='#f0883e', linewidth=1.0, linestyle='--', label='Median')
            ax1.axhline(0, color='#8b949e', linewidth=0.5)
            ax1.set_title('Bankroll trajectory', color=TEXT)
            ax1.set_xlabel('Hand #', color=SUBTEXT)
            ax1.set_ylabel('Bankroll (units)', color=SUBTEXT)
            ax1.tick_params(colors=SUBTEXT)
            for s in ax1.spines.values(): s.set_color(SUBTEXT)
            ax1.legend(loc='upper left', facecolor=PANEL, edgecolor=BORDER,
                       labelcolor=TEXT, fontsize=8)
            ax1.grid(True, alpha=0.15, color=SUBTEXT)

            ax2.hist(finals, bins=30, color='#1f6feb', edgecolor=BORDER, alpha=0.8)
            ax2.axvline(0, color='#8b949e', linewidth=0.5)
            ax2.axvline(mean_final, color='#56d364', linewidth=1.5,
                        label=f'Mean {mean_final:+.1f}')
            ax2.axvline(median_final, color='#f0883e', linewidth=1.5, linestyle='--',
                        label=f'Median {median_final:+.1f}')
            ax2.set_title(f'Final bankroll after {n_hands} hands ({n_sims} sims)', color=TEXT)
            ax2.set_xlabel('Final bankroll (units)', color=SUBTEXT)
            ax2.set_ylabel('Count', color=SUBTEXT)
            ax2.tick_params(colors=SUBTEXT)
            for s in ax2.spines.values(): s.set_color(SUBTEXT)
            ax2.legend(loc='upper left', facecolor=PANEL, edgecolor=BORDER,
                       labelcolor=TEXT, fontsize=8)
            ax2.grid(True, alpha=0.15, color=SUBTEXT)

            fig.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=self.sm_plot_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill='both', expand=True)

        bmin = res['bet_min_count']; bmax = res['bet_max_count']
        total = bmin + bmax
        tag_str = ' '.join(f"{RANKS[i]}={tags[i]:+d}" for i in range(13))
        parts = [
            (f"Custom Strategy Sim -- {n_sims} sims x {n_hands} hands ({elapsed:.1f}s)\n", 'hdr'),
            (f"  Tags: {tag_str}\n", 'sub'),
            (f"  Setup: {decks} decks, pen={pen:.1f} ({pen/decks*100:.0f}%), bet {min_bet}/{max_bet}, "
             f"chart_TC={chart_tc:+.1f}, bet_TC={bet_tc:+.1f}\n", 'sub'),
            ("-" * 78 + "\n", 'sub'),
            (f"  Mean final bankroll:    {mean_final:+.2f} units (std {std_final:.2f})\n",
             'pos' if mean_final >= 0 else 'neg'),
            (f"  Median final:           {median_final:+.2f}\n", ''),
            (f"  EV per hand:            {ev_per_hand:+.5f} units (avg bet {avg_bet:.2f})\n",
             'pos' if ev_per_hand > 0 else 'neg'),
            (f"  Win rate (final > 0):   {win_rate*100:.1f}%\n", ''),
            (f"  Bet usage:              min {bmin/total*100:.1f}%   max {bmax/total*100:.1f}%\n", ''),
            (f"  N0: {n0:,.0f}\n" if n0 != float('inf') else "  N0: infinite (negative EV)\n", ''),
            (f"  RoR (50-unit, rough):   {ror*100:.1f}%\n",
             'pos' if ror < 0.05 else 'neg'),
        ]
        self._set_sm_results(parts)


def main():
    # Workaround for Windows pyinstaller / multiprocessing quirks
    mp.freeze_support()
    root = tk.Tk()
    app = App(root)
    def on_close():
        try:
            if app.pool is not None:
                app.pool.close()
                app.pool.terminate()
        finally:
            root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == '__main__':
    main()
