"""Choose the make-up exposure list that maximises guaranteed recognition."""

from dataclasses import dataclass
from math import comb

from .periods import guaranteed_periods
from ..values import InputError, integer

MAX_COMBINATIONS = 200_000


@dataclass(frozen=True)
class ScheduleCard:
    slots: tuple
    runs: int
    guaranteed: frozenset
    equivalent_cards: int


def count_runs(slots, max_gap):
    """Adjacent bookings at most ``max_gap`` cells apart are one run."""

    ordered = sorted(slots)
    if not ordered:
        return 0
    runs = 1
    for previous, current in zip(ordered, ordered[1:]):
        if current - previous > max_gap:
            runs += 1
    return runs


def run_groups(slots, max_gap):
    ordered = sorted(slots)
    if not ordered:
        return []
    groups = [[ordered[0]]]
    for slot in ordered[1:]:
        if slot - groups[-1][-1] > max_gap:
            groups.append([slot])
        else:
            groups[-1].append(slot)
    return groups


def plan_schedule(available_slots, exposure_count, max_gap, models, focus_period):
    available = sorted(set(available_slots))
    count = integer(exposure_count, "Make-up exposure count", 1, max(1, len(available)))
    if count > len(available):
        raise InputError("Not enough usable calendar cells for the requested make-up count.")
    if comb(len(available), count) > MAX_COMBINATIONS:
        raise InputError(
            f"Choosing {count} of {len(available)} cells needs more than {MAX_COMBINATIONS:,} "
            "combinations; narrow the available cells or reduce the make-up count."
        )
    if focus_period is not None and focus_period not in models:
        raise InputError("The focus period must be one of the candidate periods.")

    best = []
    best_key = None

    def consider(combo):
        nonlocal best, best_key
        guaranteed = guaranteed_periods(combo, models)
        runs = count_runs(combo, max_gap)
        focus_ok = focus_period in guaranteed if focus_period is not None else False
        key = (
            len(guaranteed),                          # primary: most recognisable periods
            -runs,                                    # then: fewest opening runs
            int(focus_ok),                            # then: focus period guaranteed
            tuple(-slot for slot in sorted(combo)),   # smaller cells win on ties
        )
        if best_key is None or key > best_key:
            best_key = key
            best = [tuple(sorted(combo))]
        elif key == best_key:
            best.append(tuple(sorted(combo)))

    def search(start, chosen):
        remaining = count - len(chosen)
        if remaining == 0:
            consider(chosen)
            return
        for index in range(start, len(available) - remaining + 1):
            search(index + 1, chosen + [available[index]])

    search(0, [])
    chosen = best[0]
    runs = count_runs(chosen, max_gap)
    return ScheduleCard(chosen, runs, frozenset(guaranteed_periods(chosen, models)), len(best))


def schedule_report(available_slots, exposure_count, max_gap, models, focus_period):
    card = plan_schedule(available_slots, exposure_count, max_gap, models, focus_period)
    guaranteed = set(card.guaranteed)
    not_guaranteed = sorted(period for period in models if period not in guaranteed)
    focus_guaranteed = focus_period in guaranteed if focus_period is not None else None
    if focus_period is None:
        focus_advice = None
    elif focus_guaranteed:
        focus_advice = (
            f"Period {focus_period} is guaranteed by this card inside the same opening runs; "
            "no extra trip is needed for it."
        )
    else:
        focus_advice = (
            f"Period {focus_period} cannot be separated from its rivals within a maximum-recognition "
            f"card of {exposure_count} cells; open an extra trip targeting it if it must be settled."
        )
    report = {
        "slots": list(card.slots),
        "exposure_count": len(card.slots),
        "max_run_gap": max_gap,
        "runs": card.runs,
        "run_groups": run_groups(list(card.slots), max_gap),
        "guaranteed_periods": sorted(guaranteed),
        "unsecured_periods": not_guaranteed,
        "focus_period": focus_period,
        "focus_guaranteed": focus_guaranteed,
        "focus_advice": focus_advice,
        "equivalent_cards": card.equivalent_cards,
    }
    return card, report
