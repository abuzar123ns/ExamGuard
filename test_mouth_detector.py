"""Behavioral tests for MouthMovementDetector."""

import math
import unittest

from mouth_detector import (
    CHEEK_LEFT,
    CHEEK_RIGHT,
    LOWER_LIP_INNER,
    MOUTH_LEFT_CORNER,
    MOUTH_RIGHT_CORNER,
    UPPER_LIP_INNER,
    MouthDetectionConfig,
    MouthMovementDetector,
)


def make_face_landmarks(
    mouth_height: float,
    mouth_width: float = 60.0,
    cheek_width: float = 160.0,
    corner_lift_px: float = 0.0,
):
    """Build a synthetic 468-point landmark list with realistic mouth/cheek geometry."""
    landmarks = [[0.0, 0.0] for _ in range(468)]
    cx, cy = 640.0, 360.0

    landmarks[CHEEK_LEFT] = [cx - cheek_width / 2.0, cy - 10.0]
    landmarks[CHEEK_RIGHT] = [cx + cheek_width / 2.0, cy - 10.0]

    landmarks[UPPER_LIP_INNER] = [cx, cy - mouth_height / 2.0]
    landmarks[LOWER_LIP_INNER] = [cx, cy + mouth_height / 2.0]

    # In image coords, smaller Y means higher (elevated corners)
    landmarks[MOUTH_LEFT_CORNER] = [cx - mouth_width / 2.0, cy - corner_lift_px]
    landmarks[MOUTH_RIGHT_CORNER] = [cx + mouth_width / 2.0, cy - corner_lift_px]
    return landmarks


class TestMouthMovementDetector(unittest.TestCase):
    def run_sequence(self, detector, frames, fps=15.0, start_t=0.0):
        results = []
        for idx, lm in enumerate(frames):
            results.append(detector.update(lm, timestamp=start_t + idx / fps))
        return results

    def test_normal_closed_smiling_no_alert(self):
        detector = MouthMovementDetector()
        # Wide closed smile held steady
        frames = [
            make_face_landmarks(mouth_height=4.0, mouth_width=78.0, corner_lift_px=5.0)
            for _ in range(60)
        ]
        results = self.run_sequence(detector, frames)
        self.assertFalse(any(r.should_trigger for r in results))
        self.assertFalse(any(r.is_active for r in results))

    def test_visible_teeth_smiling_no_alert(self):
        detector = MouthMovementDetector()
        # Wide smile with visible teeth (static parted lips with slight natural jitter)
        frames = [
            make_face_landmarks(
                mouth_height=16.0 + 1.5 * math.sin(i * 0.25),
                mouth_width=78.0,
                corner_lift_px=5.5,
            )
            for i in range(60)
        ]
        results = self.run_sequence(detector, frames)
        self.assertFalse(any(r.should_trigger for r in results))
        self.assertFalse(any(r.is_active for r in results))

    def test_single_frame_open_spike_no_alert(self):
        detector = MouthMovementDetector()
        frames = [make_face_landmarks(mouth_height=4.0, mouth_width=60.0) for _ in range(40)]
        frames[15] = make_face_landmarks(mouth_height=36.0, mouth_width=60.0)
        results = self.run_sequence(detector, frames)
        self.assertFalse(any(r.should_trigger for r in results))

    def test_normal_speaking_triggers_alert(self):
        detector = MouthMovementDetector()
        # Normal speaking at ~15fps: MAR oscillates between ~0.06 and ~0.28
        frames = [
            make_face_landmarks(
                mouth_height=(0.17 + 0.11 * math.sin(i * 0.85)) * 60.0,
                mouth_width=60.0,
            )
            for i in range(60)
        ]
        results = self.run_sequence(detector, frames)
        triggers = [r for r in results if r.should_trigger]
        self.assertEqual(len(triggers), 1)
        self.assertTrue(any(r.is_active for r in results))

    def test_laughing_triggers_alert(self):
        detector = MouthMovementDetector()
        # Laughing: wide mouth + raised corners WITH active open-close oscillation
        frames = [
            make_face_landmarks(
                mouth_height=(0.24 + 0.16 * math.sin(i * 0.95)) * 72.0,
                mouth_width=72.0,
                corner_lift_px=5.0,
            )
            for i in range(60)
        ]
        results = self.run_sequence(detector, frames)
        triggers = [r for r in results if r.should_trigger]
        self.assertEqual(len(triggers), 1)
        self.assertTrue(any(r.is_active for r in results))

    def test_loud_exaggerated_speaking_triggers_alert(self):
        detector = MouthMovementDetector()
        # Loud/exaggerated speaking: wide vertical oscillation (MAR 0.08 to 0.54)
        frames = [
            make_face_landmarks(
                mouth_height=(0.31 + 0.23 * math.sin(i * 0.85)) * 58.0,
                mouth_width=58.0,
            )
            for i in range(60)
        ]
        results = self.run_sequence(detector, frames)
        triggers = [r for r in results if r.should_trigger]
        self.assertEqual(len(triggers), 1)
        self.assertTrue(any(r.is_active for r in results))

    def test_cooldown_and_retrigger_after_rest(self):
        cfg = MouthDetectionConfig(retrigger_cooldown_sec=3.0)
        detector = MouthMovementDetector(cfg)

        ep1 = [
            make_face_landmarks(
                mouth_height=(0.22 + 0.16 * math.sin(i * 0.85)) * 58.0,
                mouth_width=58.0,
            )
            for i in range(45)
        ]
        res1 = self.run_sequence(detector, ep1, fps=15.0, start_t=0.0)
        self.assertEqual(sum(1 for r in res1 if r.should_trigger), 1)

        rest = [make_face_landmarks(mouth_height=3.0, mouth_width=60.0) for _ in range(50)]
        res_rest = self.run_sequence(detector, rest, fps=15.0, start_t=3.0)
        self.assertFalse(any(r.should_trigger for r in res_rest))

        res2 = self.run_sequence(detector, ep1, fps=15.0, start_t=6.5)
        self.assertEqual(sum(1 for r in res2 if r.should_trigger), 1)


if __name__ == "__main__":
    unittest.main()
