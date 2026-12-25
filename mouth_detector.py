"""Temporal mouth movement detection for ExamGuard.

Uses multi-frame geometric and oscillatory analysis of MediaPipe FaceMesh
landmarks to distinguish normal facial expressions (smiling, slight mouth
opening, ordinary conversation, brief laughter) from sustained, exaggerated
mouth movement.

Note on camera-only limitations:
Visual landmark tracking cannot measure acoustic volume (decibels) or vocal
phonation. Loud speech vs. exaggerated silent articulation, or intense laughter
vs. wide oscillatory mouthing, cannot be separated with 100% certainty without
audio input.
"""

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Optional, Sequence, Tuple


# MediaPipe FaceMesh landmark indices
UPPER_LIP_INNER = 13
LOWER_LIP_INNER = 14
MOUTH_LEFT_CORNER = 61
MOUTH_RIGHT_CORNER = 291
CHEEK_LEFT = 234
CHEEK_RIGHT = 454


@dataclass
class MouthDetectionConfig:
    """Configurable parameters for temporal mouth movement detection."""

    window_size: int = 30
    min_window_frames: int = 8
    confidence_threshold: float = 0.45
    persistence_frames: int = 8
    release_frames: int = 8
    min_oscillation_cycles: int = 1
    retrigger_cooldown_sec: float = 4.0

    # Geometric thresholds (Mouth Aspect Ratio = mouth_height / mouth_width)
    mar_deadzone: float = 0.16
    mar_exaggerated: float = 0.36
    mar_range_min: float = 0.08
    mar_range_exaggerated: float = 0.20
    velocity_min: float = 0.012
    velocity_exaggerated: float = 0.045

    # Oscillation hysteresis bounds
    cycle_low_mar: float = 0.12
    cycle_high_mar: float = 0.20

    # Smile suppression thresholds (suppress static/low-motion smiles, allow dynamic laughter)
    smile_width_norm_min: float = 0.42
    smile_corner_lift_min: float = 0.030
    smile_max_mar: float = 0.34
    smile_static_range_max: float = 0.11
    smile_static_vel_max: float = 0.018


@dataclass
class MouthDetectionResult:
    """Per-frame output from MouthMovementDetector."""

    mar: float
    width_norm: float
    corner_lift: float
    confidence: float
    cycle_count: int
    persistence_count: int
    is_smile: bool
    is_active: bool
    should_trigger: bool


def _dist(p1: Sequence[float], p2: Sequence[float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _clamp01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile on an already-sorted sequence (q in [0, 1])."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


class MouthMovementDetector:
    """Multi-frame temporal mouth movement analyzer with hysteresis and cooldown."""

    def __init__(self, config: Optional[MouthDetectionConfig] = None) -> None:
        self.config = config or MouthDetectionConfig()
        self._mar_history: deque[float] = deque(maxlen=self.config.window_size)
        self._smile_history: deque[bool] = deque(maxlen=self.config.window_size)
        self._smoothed_confidence: float = 0.0
        self._persistence_count: int = 0
        self._release_count: int = 0
        self._alert_latched: bool = False
        self._is_active: bool = False
        self._last_alert_time: float = -1e9

    def reset(self) -> None:
        """Reset temporal state (e.g., when face is lost/covered)."""
        self._mar_history.clear()
        self._smile_history.clear()
        self._smoothed_confidence = 0.0
        self._persistence_count = 0
        self._release_count = 0
        self._alert_latched = False
        self._is_active = False

    def _count_oscillation_cycles(self, mar_seq: Sequence[float]) -> int:
        """Count distinct open-close articulation cycles using hysteresis bounds."""
        cycles = 0
        state = "low" if mar_seq[0] < self.config.cycle_high_mar else "high"
        for val in mar_seq[1:]:
            if state == "low" and val >= self.config.cycle_high_mar:
                state = "high"
            elif state == "high" and val <= self.config.cycle_low_mar:
                state = "low"
                cycles += 1
        return cycles

    def update(
        self,
        face_landmarks: Sequence[Sequence[float]],
        timestamp: Optional[float] = None,
    ) -> MouthDetectionResult:
        """Process one frame of FaceMesh landmarks and return temporal detection state."""
        now = time.monotonic() if timestamp is None else timestamp
        cfg = self.config

        upper_lip = face_landmarks[UPPER_LIP_INNER]
        lower_lip = face_landmarks[LOWER_LIP_INNER]
        mouth_left = face_landmarks[MOUTH_LEFT_CORNER]
        mouth_right = face_landmarks[MOUTH_RIGHT_CORNER]
        cheek_left = face_landmarks[CHEEK_LEFT]
        cheek_right = face_landmarks[CHEEK_RIGHT]

        mouth_height = _dist(upper_lip, lower_lip)
        mouth_width = max(_dist(mouth_left, mouth_right), 1e-6)
        cheek_width = max(_dist(cheek_left, cheek_right), 1e-6)

        mar = mouth_height / mouth_width
        width_norm = mouth_width / cheek_width

        lip_center_y = 0.5 * (upper_lip[1] + lower_lip[1])
        corners_y = 0.5 * (mouth_left[1] + mouth_right[1])
        corner_lift = (lip_center_y - corners_y) / mouth_width

        is_smile_frame = (
            width_norm >= cfg.smile_width_norm_min
            and (corner_lift >= cfg.smile_corner_lift_min or mar < 0.30)
            and mar < cfg.smile_max_mar
        )

        self._mar_history.append(mar)
        self._smile_history.append(is_smile_frame)

        cycle_count = 0
        raw_confidence = 0.0

        if len(self._mar_history) >= cfg.min_window_frames:
            mar_list = list(self._mar_history)
            sorted_mar = sorted(mar_list)
            p10_mar = _percentile(sorted_mar, 0.10)
            p90_mar = _percentile(sorted_mar, 0.90)
            mar_range = p90_mar - p10_mar

            deltas = [abs(mar_list[i] - mar_list[i - 1]) for i in range(1, len(mar_list))]
            mean_vel = sum(deltas) / len(deltas) if deltas else 0.0

            cycle_count = self._count_oscillation_cycles(mar_list)
            smile_ratio = sum(1 for s in self._smile_history if s) / len(self._smile_history)

            # Reject resting/closed mouths, static expressions, and single-frame spikes
            if p90_mar > cfg.mar_deadzone and mar_range > cfg.mar_range_min and cycle_count >= 1:
                aperture_score = _clamp01(
                    (p90_mar - cfg.mar_deadzone) / (cfg.mar_exaggerated - cfg.mar_deadzone)
                )
                dynamic_score = _clamp01(
                    (mar_range - cfg.mar_range_min) / (cfg.mar_range_exaggerated - cfg.mar_range_min)
                )
                velocity_score = _clamp01(
                    (mean_vel - cfg.velocity_min) / (cfg.velocity_exaggerated - cfg.velocity_min)
                )
                cycle_score = _clamp01(cycle_count / max(cfg.min_oscillation_cycles, 1))

                raw_confidence = (
                    0.30 * aperture_score
                    + 0.30 * dynamic_score
                    + 0.20 * velocity_score
                    + 0.20 * cycle_score
                )

                # Suppress static normal/toothy smiles, but DO NOT suppress dynamic laughter
                if smile_ratio > 0.55 and (
                    mar_range < cfg.smile_static_range_max or mean_vel < cfg.smile_static_vel_max
                ):
                    raw_confidence = 0.0

        # Smooth confidence slightly to avoid single-frame jitter
        self._smoothed_confidence = 0.40 * raw_confidence + 0.60 * self._smoothed_confidence
        conf = self._smoothed_confidence

        recent_window = list(self._mar_history)[-8:]
        has_recent_opening = bool(recent_window) and max(recent_window) > cfg.mar_deadzone

        if (
            conf >= cfg.confidence_threshold
            and cycle_count >= cfg.min_oscillation_cycles
            and has_recent_opening
        ):
            self._persistence_count = min(cfg.persistence_frames, self._persistence_count + 1)
            self._release_count = 0
        else:
            self._persistence_count = max(0, self._persistence_count - 2)
            if self._alert_latched and conf < (cfg.confidence_threshold * 0.70):
                self._release_count += 1
                if self._release_count >= cfg.release_frames:
                    self._alert_latched = False
                    self._is_active = False
                    self._persistence_count = 0
                    self._release_count = 0

        should_trigger = False
        if self._persistence_count >= cfg.persistence_frames:
            self._is_active = True
            if not self._alert_latched and (now - self._last_alert_time) >= cfg.retrigger_cooldown_sec:
                should_trigger = True
                self._alert_latched = True
                self._last_alert_time = now
        elif not self._alert_latched:
            self._is_active = False

        return MouthDetectionResult(
            mar=mar,
            width_norm=width_norm,
            corner_lift=corner_lift,
            confidence=conf,
            cycle_count=cycle_count,
            persistence_count=self._persistence_count,
            is_smile=is_smile_frame,
            is_active=self._is_active,
            should_trigger=should_trigger,
        )
