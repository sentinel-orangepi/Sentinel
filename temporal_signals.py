"""
Pure geometry — no model, no training required.
Derives A-category signals from position history alone.
Imported by main.py, called once per frame.
"""

from __future__ import annotations
import math


def evaluate_temporal(
    position_history: list[tuple[float, float]],
    dwell_seconds:    float,
    frame_width:      int,
    frame_height:     int,
    entry_x:          float = 0.5,
    entry_y:          float = 0.85,
) -> set[str]:
    """
    Returns set of signal IDs that fire this frame.
    All coordinates are normalised [0, 1].
    """
    fired: set[str] = set()

    if len(position_history) < 2:
        return fired

    pos = position_history

    # ── A9 — Loitering ───────────────────────────────────────────────────────
    # In scene > 30s, net displacement < 15% of frame width
    if dwell_seconds >= 30 and len(pos) >= 10:
        window     = pos[-min(len(pos), 30):]
        start, end = window[0], window[-1]
        net        = math.hypot(end[0] - start[0], end[1] - start[1])
        if net < 0.15:
            fired.add("A9")

    # ── A2 / A2+ — Dwell near entry ──────────────────────────────────────────
    if pos:
        cx, cy        = pos[-1]
        dist_to_entry = math.hypot(cx - entry_x, cy - entry_y)
        if dist_to_entry < 0.20:
            if dwell_seconds >= 60:
                fired.add("A2+")
            elif dwell_seconds >= 15:
                fired.add("A2")

    # ── A5 — Property-facing stillness ───────────────────────────────────────
    # Near entry, barely moving, > 10s
    if dwell_seconds >= 10 and len(pos) >= 5:
        recent   = pos[-5:]
        movement = sum(
            math.hypot(recent[i][0] - recent[i-1][0],
                       recent[i][1] - recent[i-1][1])
            for i in range(1, len(recent))
        )
        cx, cy        = pos[-1]
        dist_to_entry = math.hypot(cx - entry_x, cy - entry_y)
        if movement < 0.03 and dist_to_entry < 0.30:
            fired.add("A5")

    # ── A3 — Circling / indirect approach ────────────────────────────────────
    # High total travel, low net displacement ratio
    if len(pos) >= 12:
        seg          = pos[-12:]
        total_travel = sum(
            math.hypot(seg[i][0] - seg[i-1][0],
                       seg[i][1] - seg[i-1][1])
            for i in range(1, len(seg))
        )
        direct = math.hypot(seg[-1][0] - seg[0][0], seg[-1][1] - seg[0][1])
        if total_travel > 0.01 and (direct / total_travel) < 0.35:
            fired.add("A3")

    # ── A4 / A4+ — Approach-retreat ──────────────────────────────────────────
    if len(pos) >= 8:
        dists = [
            math.hypot(p[0] - entry_x, p[1] - entry_y)
            for p in pos[-8:]
        ]
        reversals = sum(
            1 for i in range(1, len(dists) - 1)
            if (dists[i] < dists[i-1]) != (dists[i+1] < dists[i])
        )
        if reversals >= 4:
            fired.add("A4+")
        elif reversals >= 2:
            fired.add("A4")

    # ── A7 — Velocity spike near entry ───────────────────────────────────────
    if len(pos) >= 4:
        cx, cy        = pos[-1]
        dist_to_entry = math.hypot(cx - entry_x, cy - entry_y)
        if dist_to_entry < 0.25:
            recent_vel = math.hypot(
                pos[-1][0] - pos[-4][0],
                pos[-1][1] - pos[-4][1],
            )
            if recent_vel > 0.08:
                fired.add("A7")

    # ── A1 — Transit deviation ───────────────────────────────────────────────
    # Moving but not progressing toward exit
    if len(pos) >= 6 and dwell_seconds < 10:
        seg = pos[-6:]
        ys  = [p[1] for p in seg]
        if max(ys) - min(ys) < 0.05:
            fired.add("A1")

    return fired