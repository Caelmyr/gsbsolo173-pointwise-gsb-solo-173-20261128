"""Candidate eclipse periods and their surviving start-cell hypotheses."""

from dataclasses import dataclass

from .photometry import HIGH, LOW, UNKNOWN
from ..values import InputError, integer


@dataclass(frozen=True)
class Hypothesis:
    period: int
    start: int
    eclipse_length: int

    def state_at(self, slot):
        """Low on ``eclipse_length`` consecutive cells beginning at ``start``."""

        phase = (slot - self.start) % self.period
        return LOW if 0 <= phase < self.eclipse_length else HIGH

    def signature(self, slots):
        return tuple(self.state_at(slot) for slot in slots)

    def public(self):
        return {"period": self.period, "start": self.start,
                "low_cells": [(self.start + k) % self.period for k in range(self.eclipse_length)]}


def parse_candidate_periods(payload, eclipse_length):
    if not isinstance(payload, (list, tuple)) or not payload:
        raise InputError("Provide at least one candidate integer period.")
    periods = []
    for item in payload:
        period = integer(item, "Candidate period", 1, 10**9)
        if period < eclipse_length:
            raise InputError("Candidate periods must be at least the eclipse length in cells.")
        if period not in periods:
            periods.append(period)
    return periods


def surviving_hypotheses(period, eclipse_length, history):
    """Every start cell whose repeating eclipse still fits the known history."""

    survivors = []
    known = {slot: state for slot, state in history.items() if state in (LOW, HIGH)}
    for start in range(period):
        hypothesis = Hypothesis(period, start, eclipse_length)
        if all(hypothesis.state_at(slot) == state for slot, state in known.items()):
            survivors.append(hypothesis)
    return survivors


def history_states(measurements):
    """Map calendar cell to the decided low/high/unknown state."""

    return {measurement.slot: measurement.state for measurement in measurements}


def build_models(periods, eclipse_length, history):
    models = {}
    for period in periods:
        models[period] = surviving_hypotheses(period, eclipse_length, history)
    return models


def guaranteed_periods(selected_slots, models):
    """Periods whose every surviving hypothesis yields a unique signature.

    Two hypotheses from different periods sharing a signature over the
    observed cells could never be told apart, so neither period is guaranteed
    to be recognised once the exposures are taken.
    """

    slots = tuple(sorted(selected_slots))
    signatures = {}
    for period, hypotheses in models.items():
        signatures[period] = {hypothesis.signature(slots) for hypothesis in hypotheses}

    guaranteed = set()
    for period, own in signatures.items():
        other = set()
        for rival, rival_signatures in signatures.items():
            if rival != period:
                other |= rival_signatures
        if own and not (own & other):
            guaranteed.add(period)
    return guaranteed


def compatible_hypotheses(models):
    return {period: hypotheses for period, hypotheses in models.items() if hypotheses}


def common_low_slots(hypotheses, window):
    """Cells that are low for every listed hypothesis and inside ``window``."""

    if not hypotheses:
        return set()
    shared = set(window)
    for hypothesis in hypotheses:
        shared = {slot for slot in shared if hypothesis.state_at(slot) == LOW}
    return shared


def each_has_a_low_window(hypotheses, window):
    window = set(window)
    return all(any(hypothesis.state_at(slot) == LOW for slot in window) for hypothesis in hypotheses)
