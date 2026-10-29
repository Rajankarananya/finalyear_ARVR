"""Unit tests for the interaction state machine."""

import pytest
from ar_assist.state import InteractionStateMachine, AppState
from ar_assist.gestures import GestureEvent


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.current = start

    def __call__(self) -> float:
        return self.current

    def advance(self, dt: float) -> None:
        self.current += dt


def test_clutch_activation_and_hold():
    clock = FakeClock()
    sm = InteractionStateMachine(
        config={"state": {"clutch_hold_s": 0.5, "lost_timeout_s": 0.5}},
        clock_fn=clock,
    )
    assert sm.current_state == AppState.IDLE

    # 1. Start FIST gesture with object present -> enters CLUTCH_ARMED
    fist_ev = [GestureEvent("FIST", confidence=0.9, timestamp=clock())]
    state, _ = sm.update(clock(), has_object=True, has_hand=True, gesture_events=fist_ev)
    assert state == AppState.CLUTCH_ARMED

    # 2. Advance clock by 0.3s (< 0.5s hold time) -> still CLUTCH_ARMED
    clock.advance(0.3)
    state, _ = sm.update(clock(), has_object=True, has_hand=True, gesture_events=fist_ev)
    assert state == AppState.CLUTCH_ARMED

    # 3. Advance clock another 0.25s (total 0.55s >= 0.5s) -> transitions to ACTIVE
    clock.advance(0.25)
    state, _ = sm.update(clock(), has_object=True, has_hand=True, gesture_events=fist_ev)
    assert state == AppState.ACTIVE


def test_clutch_early_release_aborts_to_idle():
    clock = FakeClock()
    sm = InteractionStateMachine(
        config={"state": {"clutch_hold_s": 0.5, "clutch_grace_s": 0.3}},
        clock_fn=clock,
    )
    # Start fist
    fist_ev = [GestureEvent("FIST", confidence=0.9, timestamp=clock())]
    sm.update(clock(), has_object=True, has_hand=True, gesture_events=fist_ev, fist_held=True)
    assert sm.current_state == AppState.CLUTCH_ARMED

    # Release for longer than grace period (0.35s > 0.3s)
    clock.advance(0.35)
    state, _ = sm.update(clock(), has_object=True, has_hand=True, gesture_events=[], fist_held=False)
    assert state == AppState.IDLE


def test_clutch_hold_with_short_dropout():
    """A fist that drops out for 2 frames during the 0.5s hold must still reach ACTIVE."""
    clock = FakeClock(1000.0)
    sm = InteractionStateMachine(
        config={"state": {"clutch_hold_s": 0.5, "clutch_grace_s": 0.3}},
        clock_fn=clock,
    )
    # Frame 0 (t=1000.0): Fist starts -> CLUTCH_ARMED
    state, _ = sm.update(clock(), has_object=True, has_hand=True, gesture_events=[], fist_held=True)
    assert state == AppState.CLUTCH_ARMED

    # Frame 1 (t=1000.1): Fist held -> CLUTCH_ARMED
    clock.advance(0.1)
    state, _ = sm.update(clock(), has_object=True, has_hand=True, gesture_events=[], fist_held=True)
    assert state == AppState.CLUTCH_ARMED

    # Frame 2 (t=1000.133): Drop 1 (fist_held=False) -> within grace, still CLUTCH_ARMED
    clock.advance(0.033)
    state, _ = sm.update(clock(), has_object=True, has_hand=True, gesture_events=[], fist_held=False)
    assert state == AppState.CLUTCH_ARMED

    # Frame 3 (t=1000.166): Drop 2 (fist_held=False) -> within grace, still CLUTCH_ARMED
    clock.advance(0.033)
    state, _ = sm.update(clock(), has_object=True, has_hand=True, gesture_events=[], fist_held=False)
    assert state == AppState.CLUTCH_ARMED

    # Frame 4 (t=1000.200): Fist returns (fist_held=True) -> CLUTCH_ARMED
    clock.advance(0.034)
    state, _ = sm.update(clock(), has_object=True, has_hand=True, gesture_events=[], fist_held=True)
    assert state == AppState.CLUTCH_ARMED

    # Advance to t=1000.55 (total elapsed 0.55s >= 0.5s hold time)
    clock.advance(0.35)
    state, _ = sm.update(clock(), has_object=True, has_hand=True, gesture_events=[], fist_held=True)
    assert state == AppState.ACTIVE


def test_open_palm_dismissal():
    clock = FakeClock()
    sm = InteractionStateMachine(
        config={"state": {"clutch_hold_s": 0.5, "palm_hold_s": 0.3}},
        clock_fn=clock,
    )
    # Arm and activate
    fist = [GestureEvent("FIST", confidence=0.9, timestamp=clock())]
    sm.update(clock(), True, True, fist)
    clock.advance(0.6)
    sm.update(clock(), True, True, fist)
    assert sm.current_state == AppState.ACTIVE

    # Hold OPEN_PALM to dismiss
    palm = [GestureEvent("OPEN_PALM", confidence=0.9, timestamp=clock())]
    sm.update(clock(), True, True, palm)
    assert sm.current_state == AppState.ACTIVE

    clock.advance(0.35)
    state, _ = sm.update(clock(), True, True, palm)
    assert state == AppState.IDLE


def test_safe_hide_when_target_lost_and_no_commands():
    clock = FakeClock()
    sm = InteractionStateMachine(
        config={"state": {"clutch_hold_s": 0.5, "lost_timeout_s": 0.5}},
        clock_fn=clock,
    )
    # Get into ACTIVE
    fist = [GestureEvent("FIST", confidence=0.9, timestamp=clock())]
    sm.update(clock(), True, True, fist)
    clock.advance(0.6)
    sm.update(clock(), True, True, fist)
    assert sm.current_state == AppState.ACTIVE

    # Lose target for 0.6s (> 0.5s lost_timeout_s)
    clock.advance(0.6)
    tap_event = [GestureEvent("TAP", confidence=0.9, timestamp=clock())]
    state, cmds = sm.update(clock(), has_object=False, has_hand=False, gesture_events=tap_event)
    assert state == AppState.SAFE_HIDE
    # In SAFE_HIDE no commands must be emitted (fail-safe)
    assert len(cmds) == 0

    # Remaining in SAFE_HIDE, gestures still suppressed
    state, cmds = sm.update(clock(), has_object=False, has_hand=False, gesture_events=tap_event)
    assert state == AppState.SAFE_HIDE
    assert len(cmds) == 0

    # Once object and hand return without fist, transitions back to IDLE
    clock.advance(0.1)
    state, _ = sm.update(clock(), has_object=True, has_hand=True, gesture_events=[])
    assert state == AppState.IDLE
