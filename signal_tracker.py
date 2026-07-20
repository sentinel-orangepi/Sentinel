# signal_tracker.py
from __future__ import annotations

import time
from dataclasses import dataclass, field
from score_engine import ActiveSignal, Signal, SIGNALS


@dataclass
class TrackedSignal:
    signal:         Signal
    first_seen:     float          # monotonic
    last_seen:      float          # monotonic
    confirm_count:  int   = 0      # frames detected consecutively
    confirmed:      bool  = False  # promoted past minimum threshold

    # Minimum consecutive frames before a signal is scored
    CONFIRM_FRAMES: int   = 3      # ~0.1s at 30fps — filters single-frame noise
    # Frames of absence before a confirmed signal expires
    EXPIRE_FRAMES:  int   = 90     # 3 seconds — survives brief YOLO misses

    def seen(self) -> None:
        self.last_seen    = time.monotonic()
        self.confirm_count += 1
        if self.confirm_count >= self.CONFIRM_FRAMES:
            self.confirmed = True

    def missed(self) -> None:
        # Don't reset confirm_count — only expire via age check
        pass

    def is_expired(self, now: float, fps: float = 30.0) -> bool:
        age_frames = (now - self.last_seen) * fps
        return age_frames > self.EXPIRE_FRAMES

    def to_active(self) -> ActiveSignal:
        # Use first_seen as detection time so decay is calculated from when
        # the signal was first confirmed, not when it was last seen
        return ActiveSignal(self.signal, self.first_seen)


class SignalTracker:
    """
    Manages signal lifecycle across frames.
    
    States:
        pending   → seen but not yet confirmed (< CONFIRM_FRAMES)
        confirmed → promoted to scoring pool
        expired   → absent too long, evicted

    This is the only place signal state lives.
    compute_score() receives only confirmed, non-expired signals.
    """

    def __init__(self):
        self._tracked: dict[str, TrackedSignal] = {}

    def update(self, detected_ids: set[str]) -> None:
        """Call once per frame with the set of signal IDs detected this frame."""
        now = time.monotonic()

        # Mark detected signals as seen
        for sid in detected_ids:
            if sid not in self._tracked:
                self._tracked[sid] = TrackedSignal(
                    signal     = SIGNALS[sid],
                    first_seen = now,
                    last_seen  = now,
                )
            self._tracked[sid].seen()

        # Mark absent signals as missed
        for sid in list(self._tracked.keys()):
            if sid not in detected_ids:
                self._tracked[sid].missed()

        # Evict expired signals
        self._tracked = {
            sid: ts for sid, ts in self._tracked.items()
            if not ts.is_expired(now)
        }

    def confirmed_signals(self) -> list[ActiveSignal]:
        """Returns only signals that have passed the confirmation threshold."""
        return [
            ts.to_active()
            for ts in self._tracked.values()
            if ts.confirmed
        ]

    def pending_count(self) -> int:
        return sum(1 for ts in self._tracked.values() if not ts.confirmed)

    def debug_state(self) -> str:
        lines = []
        for sid, ts in sorted(self._tracked.items()):
            status = "CONFIRMED" if ts.confirmed else f"pending({ts.confirm_count})"
            age    = time.monotonic() - ts.first_seen
            lines.append(f"  {sid:6s} {status:16s} age={age:.1f}s")
        return "\n".join(lines) if lines else "  (empty)"