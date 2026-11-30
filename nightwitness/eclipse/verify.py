"""Verify returned make-up exposures and decide on the next booking."""

from .periods import common_low_slots, each_has_a_low_window
from .photometry import HIGH, LOW, UNKNOWN
from ..values import InputError

VERIFY = "verify"
PENDING = "pending"
NO_WINDOW = "no_window"
RETURN_CONFLICT = "return_conflict"


def fold_measurements(models, measurements):
    """Filter every candidate's hypotheses against newly observed cells.

    Cells that remain unknown (a missed exposure, or an unreadable aperture)
    impose no constraint.  A period with no surviving hypothesis is dropped.
    """

    updated = {}
    for period, hypotheses in models.items():
        kept = list(hypotheses)
        for measurement in measurements:
            if measurement.state == UNKNOWN:
                continue
            kept = [hypothesis for hypothesis in kept
                    if hypothesis.state_at(measurement.slot) == measurement.state]
        if kept:
            updated[period] = kept
    return updated


def any_conflict(history_measurements, returned_measurements, models):
    """True when no surviving hypothesis matches history plus returned cells."""

    merged = {m.slot: m.state for m in history_measurements}
    for measurement in returned_measurements:
        merged[measurement.slot] = measurement.state
    for period, hypotheses in models.items():
        known = {slot: state for slot, state in merged.items() if state in (LOW, HIGH)}
        if any(all(h.state_at(slot) == state for slot, state in known.items())
               for h in hypotheses):
            return False
    return True


def decide_verification(models, bookable_slots):
    window = sorted(set(bookable_slots))
    all_hypotheses = [hypothesis for hypotheses in models.values() for hypothesis in hypotheses]
    if not all_hypotheses:
        raise InputError("No compatible period/start interpretation remains to verify.")

    shared = common_low_slots(all_hypotheses, window)
    if shared:
        slot = min(shared)
        return {
            "decision": VERIFY,
            "slot": slot,
            "common_low_slots": sorted(shared),
            "reservation": {
                "slot": slot,
                "state": LOW,
                "note": "Every surviving interpretation is low in this bookable cell.",
            },
        }

    if each_has_a_low_window(all_hypotheses, window):
        return {
            "decision": PENDING,
            "common_low_slots": [],
            "reservation": None,
            "note": "Each interpretation still has a low cell, but no single cell is low for all of them; take more exposures first.",
        }

    return {
        "decision": NO_WINDOW,
        "common_low_slots": [],
        "reservation": None,
        "note": "At least one surviving interpretation has no low state in any bookable cell; no guaranteed booking exists.",
    }


def verification_report(models, bookable_slots):
    window = sorted(set(bookable_slots))
    decision = decide_verification(models, window)
    interpretations = []
    for period in sorted(models):
        interpretations.append({
            "period": period,
            "starts": sorted(hypothesis.start for hypothesis in models[period]),
            "hypothesis_count": len(models[period]),
        })
    decision["bookable_slots"] = window
    decision["interpretations"] = interpretations
    return decision
