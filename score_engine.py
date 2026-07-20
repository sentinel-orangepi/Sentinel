"""
Sentinel  Threat Scoring Engine 

Formula:
    S_composite = S_peak + S_accum + S_diversity
    S_final     = max(F_override, min(100, S_composite))

Component ceilings:
    S_peak      → max 60  (highest single signal × context)
    S_accum     → max 30  (exponential saturation × context)
    S_diversity → max 10  (category breadth bonus)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── Risk Levels ───────────────────────────────────────────────────────────────

class RiskLevel(str, Enum):
    LOW      = "LOW"       # 0–20
    MEDIUM   = "MEDIUM"    # 21–50
    HIGH     = "HIGH"      # 51–80
    CRITICAL = "CRITICAL"  # 81–100

    @classmethod
    def from_score(cls, score: float) -> "RiskLevel":
        if score <= 20: return cls.LOW
        if score <= 50: return cls.MEDIUM
        if score <= 80: return cls.HIGH
        return cls.CRITICAL

    @property
    def colour(self) -> str:
        return {
            "LOW":      "#22c55e",
            "MEDIUM":   "#f59e0b",
            "HIGH":     "#ef4444",
            "CRITICAL": "#dc2626",
        }[self.value]


# ── Signal Pool ───────────────────────────────────────────────────────────────

class Pool(str, Enum):
    BEHAVIOURAL = "behavioural"   # Compensatory within pool
    CRITICAL    = "critical"      # Non-compensatory — independent floor


# ── Signal Definition ─────────────────────────────────────────────────────────

class Signal(NamedTuple):
    id:             str
    weight:         int
    pool:           Pool
    override_floor: int | None = None   # None = no per-signal floor
    description:    str        = ""


# ── Signal Registry ───────────────────────────────────────────────────────────
# Single source of truth. All 45 dimensions. Weights on 0–60 scale (S_peak max).

SIGNALS: dict[str, Signal] = {
    # ── Category A — Behavioural ──────────────────────────────────────────────
    "A1":  Signal("A1",  5,  Pool.BEHAVIOURAL, None, "Transit deviation"),
    "A2":  Signal("A2",  15, Pool.BEHAVIOURAL, None, "Dwell 15–60s near entry"),
    "A2+": Signal("A2+", 25, Pool.BEHAVIOURAL, 60,   "Dwell >60s near entry"),
    "A3":  Signal("A3",  10, Pool.BEHAVIOURAL, None, "Indirect/circling approach"),
    "A4":  Signal("A4",  10, Pool.BEHAVIOURAL, None, "Approach-retreat ×1"),
    "A4+": Signal("A4+", 20, Pool.BEHAVIOURAL, None, "Approach-retreat ×2+"),
    "A5":  Signal("A5",  15, Pool.BEHAVIOURAL, None, "Property-facing stillness"),
    "A6":  Signal("A6",  10, Pool.BEHAVIOURAL, None, "Environmental scanning head movement"),
    "A7":  Signal("A7",  10, Pool.BEHAVIOURAL, None, "Velocity spike near entry"),
    "A8":  Signal("A8",  15, Pool.BEHAVIOURAL, None, "Re-entry ×2 within 10 min"),
    "A9":  Signal("A9",  15, Pool.BEHAVIOURAL, None, "Loitering without purpose"),
    "A10": Signal("A10", 20, Pool.BEHAVIOURAL, None, "Camera-evasion / shadow-seeking"),
    "A11": Signal("A11", 10, Pool.BEHAVIOURAL, None, "Restless weight-shifting"),
    "A12": Signal("A12", 10, Pool.BEHAVIOURAL, None, "Coordinated group movement"),
    # ── Category B — Carried Items (Critical Indicators) ─────────────────────
    "B1":  Signal("B1",  30, Pool.CRITICAL, 65, "Rigid elongated object (bat, pipe)"),
    "B2":  Signal("B2",  20, Pool.CRITICAL, 45, "Bag arrival without departure"),
    "B3":  Signal("B3",  25, Pool.CRITICAL, 70, "Unattended object — subject departed"),
    "B4":  Signal("B4",  50, Pool.CRITICAL, 90, "Concealed weapon silhouette"),
    "B5":  Signal("B5",  30, Pool.CRITICAL, 65, "Tactical grip / striking posture"),
    "B6":  Signal("B6",  20, Pool.CRITICAL, 45, "Spray directed at surface/camera"),
    "B7":  Signal("B7",  55, Pool.CRITICAL, 85, "Forced entry tool detected"),
    "B8":  Signal("B8",  25, Pool.CRITICAL, 60, "Concealment garment + carried item"),
    "B9":  Signal("B9",  20, Pool.CRITICAL, 40, "Filming security fixtures"),
    # ── Category C — Clothing ─────────────────────────────────────────────────
    "C1":  Signal("C1",  25, Pool.BEHAVIOURAL, None, "Face occlusion — hood/balaclava"),
    "C2":  Signal("C2",  15, Pool.BEHAVIOURAL, None, "Inappropriate clothing weight"),
    "C3":  Signal("C3",  5,  Pool.BEHAVIOURAL, None, "All-dark ensemble"),
    "C4":  Signal("C4",  0,  Pool.BEHAVIOURAL, None, "Uniform matches role (subtractive via multiplier)"),
    "C5":  Signal("C5",  10, Pool.BEHAVIOURAL, None, "Camouflage/disrupted-pattern clothing"),
    # ── Category D — Proximity / Spatial ─────────────────────────────────────
    "D1":  Signal("D1",  20, Pool.BEHAVIOURAL, None, "Subject <1m to entry + dwell"),
    "D2":  Signal("D2",  15, Pool.BEHAVIOURAL, None, "Slow incremental approach"),
    "D4":  Signal("D4",  20, Pool.BEHAVIOURAL, None, "Camera obstruction posture"),
    "D5":  Signal("D5",  20, Pool.BEHAVIOURAL, None, "Multi-point perimeter testing"),
    # ── Category E — Temporal ─────────────────────────────────────────────────
    "E1":  Signal("E1",  10, Pool.BEHAVIOURAL, None, "Dwell anomalous for zone"),
    "E2":  Signal("E2",  15, Pool.BEHAVIOURAL, None, "Session extension / return"),
    "E3":  Signal("E3",  0,  Pool.BEHAVIOURAL, None, "Historical zone recurrence (feeds multiplier)"),
    "E4":  Signal("E4",  15, Pool.BEHAVIOURAL, None, "Event time clustering"),
    # ── Category F — Environmental ────────────────────────────────────────────
    "F4":  Signal("F4",  25, Pool.CRITICAL,    65,   "Physical contact with entry hardware"),
    "F6":  Signal("F6",  10, Pool.BEHAVIOURAL, None, "Vehicle: occupant remaining"),
}

# Composite floor conditions — evaluated from set of active signal IDs
_COMPOSITE_FLOORS: list[tuple[set[str], int, str]] = [
    (set(),          0,   ""),   # placeholder — G1 handled separately
    ({"A12", "D5"}, 80,  "G: Coordinated group + multi-point perimeter"),
    ({"F4"},        80,  "G: Rear zone + physical contact"),   # requires D3_REAR context flag
    ({"A4", "A5", "A6", "A9", "A10"}, 85, "G4: de Becker full PIN stack"),
]


def _composite_floor(active_ids: set[str], active_count: int, rear_zone: bool) -> tuple[int, list[str]]:
    floor, triggered = 0, []

    # G1: 5+ simultaneous active signals
    if active_count >= 5:
        floor = max(floor, 60)
        triggered.append("G1: 5+ simultaneous signals → floor=60")

    # G2: missing signal in high-stakes zone (uncertainty escalation)
    # Handled upstream by caller setting a context flag

    # Composite pattern overrides
    if {"A12", "D5"}.issubset(active_ids):
        floor = max(floor, 80)
        triggered.append("G: Coordinated group + multi-point perimeter → floor=80")

    if rear_zone and "F4" in active_ids:
        floor = max(floor, 80)
        triggered.append("G: Rear zone + physical contact → floor=80")

    # G4: de Becker PIN stack (all 5 pre-incident indicators present)
    if {"A4", "A5", "A6", "A9", "A10"}.issubset(active_ids):
        floor = max(floor, 85)
        triggered.append("G4: de Becker full PIN stack → floor=85")

    return floor, triggered


# ── Active Signal (timestamped for decay) ────────────────────────────────────

@dataclass
class ActiveSignal:
    signal:       Signal
    detected_at:  float = field(default_factory=time.monotonic)

    # Decay constants — SNT-MATH-001 §3.1
    _LAMBDA: float = field(default=0.90, init=False, repr=False)
    _TAU:    float = field(default=300.0, init=False, repr=False)  # 5-minute half-life

    def decay_factor(self, now: float | None = None) -> float:
        """δ = λ^(age/τ)  — returns [0, 1]."""
        age = (now or time.monotonic()) - self.detected_at
        return self._LAMBDA ** (age / self._TAU)

    def effective_weight(self, now: float | None = None) -> float:
        return self.signal.weight * self.decay_factor(now)

    @property
    def age_seconds(self) -> float:
        return time.monotonic() - self.detected_at


# ── Context (multipliers) ─────────────────────────────────────────────────────

@dataclass
class Context:
    """
    Encodes all zone and environmental multipliers.
    combined_multiplier() is capped at 3.5× per SNT-MATH-001 §3.4.
    """
    zone_multiplier:   float = 1.0    # D3: front=1.0, side=1.4, rear=2.0, roof=2.5
    low_visibility:    bool  = False   # F1: ×1.2
    group_3plus:       bool  = False   # F2: ×1.4
    zone_flagged_24h:  bool  = False   # E3: ×1.2
    face_occluded:     bool  = False   # C1: ×1.15
    uniform_matches:   bool  = False   # C4: −0.3 subtractive
    uniform_mismatches: bool = False   # G3: ×1.4
    is_rear_zone:      bool  = False   # for composite floor G check
    missing_signal_high_stakes: bool = False  # G2: uncertain reading in sensitive zone

    _MULTIPLIER_CAP: float = 3.5

    def combined_multiplier(self) -> float:
        product = self.zone_multiplier
        if self.low_visibility:       product *= 1.2
        if self.group_3plus:          product *= 1.4
        if self.zone_flagged_24h:     product *= 1.2
        if self.face_occluded:        product *= 1.15
        if self.uniform_mismatches:   product *= 1.4
        product = min(self._MULTIPLIER_CAP, product)
        if self.uniform_matches:
            product = max(0.1, product - 0.3)
        return product


# ── Score Result ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ScoreResult:
    s_final:             float
    risk_level:          RiskLevel
    s_peak:              float
    s_accum:             float
    s_diversity:         float
    s_composite:         float
    c_multiplier:        float
    f_override:          int
    active_signals:      tuple[str, ...]
    overrides_triggered: tuple[str, ...]
    category_count:      int
    computed_at:         float = field(default_factory=time.monotonic)

    def explain(self) -> str:
        lines = [
            f"S_FINAL = {self.s_final}  →  {self.risk_level.value}",
            f"  Components: peak={self.s_peak} + accum={self.s_accum} + diversity={self.s_diversity} = {self.s_composite}",
            f"  Multiplier: ×{self.c_multiplier} (capped at 3.5×)",
            f"  Floor override: {self.f_override}" if self.f_override else "  No floor override triggered",
            f"  Active signals ({len(self.active_signals)}): {', '.join(self.active_signals)}",
        ]
        if self.overrides_triggered:
            lines.append(f"  Overrides: {'; '.join(self.overrides_triggered)}")
        return "\n".join(lines)


# ── Score Engine ──────────────────────────────────────────────────────────────

def compute_score(active: list[ActiveSignal], context: Context) -> ScoreResult:
    """
    Pure function. No I/O, no side effects. Fully testable in isolation.

    V2 formula (SNT-MATH-001 §3.1):
        S_peak      = min(60, max(w_i × δ_i) × C)
        S_accum_raw = Σ(w_i × δ_i)
        S_accum_adj = 100 × (1 − e^(−raw/60))      ← exponential saturation
        S_accum     = min(30, S_accum_adj × C)
        S_diversity = min(10, 5 × category_count)
        S_composite = S_peak + S_accum + S_diversity
        F_override  = max of all triggered floors
        S_final     = max(F_override, min(100, S_composite))
    """
    now = time.monotonic()

    if not active:
        g2_floor = 40 if context.missing_signal_high_stakes else 0
        return ScoreResult(
            s_final=float(g2_floor), risk_level=RiskLevel.from_score(g2_floor),
            s_peak=0, s_accum=0, s_diversity=0, s_composite=0,
            c_multiplier=context.combined_multiplier(),
            f_override=g2_floor, active_signals=(), overrides_triggered=(),
            category_count=0,
        )

    c = context.combined_multiplier()
    active_ids = {a.signal.id for a in active}

    # ── S_peak ────────────────────────────────────────────────────────────────
    peak_eff = max(a.effective_weight(now) for a in active)
    s_peak   = min(60.0, peak_eff * c)

    # ── S_accum ───────────────────────────────────────────────────────────────
    s_accum_raw = sum(a.effective_weight(now) for a in active)
    s_accum_adj = 100.0 * (1.0 - math.exp(-s_accum_raw / 60.0))
    s_accum     = min(30.0, s_accum_adj * c)

    # ── S_diversity ───────────────────────────────────────────────────────────
    categories  = {sid[0] for sid in active_ids if sid[0].isalpha()}
    s_diversity = min(10.0, 5.0 * len(categories))

    s_composite = s_peak + s_accum + s_diversity

    # ── Floor overrides ───────────────────────────────────────────────────────
    f_override   = 0
    override_log: list[str] = []

    # Per-signal floors (Pool B Critical Indicators)
    for a in active:
        if a.signal.override_floor:
            if a.signal.override_floor > f_override:
                f_override = a.signal.override_floor
            override_log.append(f"{a.signal.id} → floor={a.signal.override_floor}")

    # Composite pattern floors
    comp_floor, comp_log = _composite_floor(active_ids, len(active), context.is_rear_zone)
    if comp_floor > f_override:
        f_override = comp_floor
    override_log.extend(comp_log)

    # G2: missing-signal uncertainty escalation
    if context.missing_signal_high_stakes:
        if 40 > f_override:
            f_override = 40
        override_log.append("G2: missing signal in high-stakes zone → floor=40")

    s_final = max(float(f_override), min(100.0, s_composite))

    return ScoreResult(
        s_final             = round(s_final, 1),
        risk_level          = RiskLevel.from_score(s_final),
        s_peak              = round(s_peak, 1),
        s_accum             = round(s_accum, 1),
        s_diversity         = round(s_diversity, 1),
        s_composite         = round(s_composite, 1),
        c_multiplier        = round(c, 3),
        f_override          = f_override,
        active_signals      = tuple(sorted(active_ids)),
        overrides_triggered = tuple(override_log),
        category_count      = len(categories),
    )
    
    
if __name__ == "__main__":
    import time

    # Hoodie subject — should score HIGH (G4 fires if all 5 PINs present)
    now = time.monotonic()
    active = [
        ActiveSignal(SIGNALS["A9"], now),
        ActiveSignal(SIGNALS["A5"], now),
        ActiveSignal(SIGNALS["A10"], now),
        ActiveSignal(SIGNALS["C1"], now),
        ActiveSignal(SIGNALS["A4"], now),
        ActiveSignal(SIGNALS["A6"], now),
        ActiveSignal(SIGNALS["C2"], now),
    ]
    ctx = Context(zone_multiplier=1.0, face_occluded=True)
    result = compute_score(active, ctx)
    print(result.explain())