"""End-to-end campaign orchestration: history, scheduling, finding, verification."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .photometry import (
    HIGH,
    LOW,
    apertures_from_payload,
    classify_frame,
    reduce_template,
    template_threshold,
)
from .periods import build_models, parse_candidate_periods
from .schedule import schedule_report
from .verify import (
    RETURN_CONFLICT,
    any_conflict,
    fold_measurements,
    verification_report,
)
from ..colour import rgb_luma
from ..values import InputError, integer, mapping, sequence, value_range


def _frame_list(payload, name):
    if name not in payload:
        return []
    items = sequence(payload.get(name), name, 0, 100000)
    return [mapping(item, f"{name} entry") for item in items]


def parse_config(payload):
    data = mapping(payload, "Campaign input")
    eclipse_length = integer(data.get("eclipse_length"), "Consecutive low cells per eclipse", 1, 10**6)
    low_proportion = value_range(data.get("low_proportion", 0.9), "Low-state proportion", 1e-9, 10.0)
    max_gap = integer(data.get("max_run_gap", 1), "Maximum gap within one opening run", 0, 10**9)
    periods = parse_candidate_periods(data.get("candidate_periods"), eclipse_length)
    focus = data.get("focus_period")
    focus_period = integer(focus, "Focus period", 1, 10**9) if focus is not None else None
    if focus_period is not None and focus_period not in periods:
        raise InputError("The focus period must be one of the candidate periods.")
    return {
        "eclipse_length": eclipse_length,
        "low_proportion": low_proportion,
        "max_run_gap": max_gap,
        "candidate_periods": periods,
        "focus_period": focus_period,
    }


def _planes_for(frame_payload, frame_lookup):
    frame_id = frame_payload.get("frame_id")
    if frame_id is None:
        return None, None
    if frame_lookup is None or frame_id not in frame_lookup:
        raise InputError(f"Unknown frame_id {frame_id!r}; load that exposure first.")
    frame = frame_lookup[frame_id]
    light = rgb_luma(frame.rgb)
    light = np.where(frame.valid, light, float("nan"))
    return light, frame.valid


def reduce_history(apertures, config, template_payload, history_payload, frame_lookup=None):
    light, valid = _planes_for(template_payload, frame_lookup)
    template = reduce_template(
        apertures,
        frame_payload=template_payload,
        light=light,
        valid=valid,
        numeric=template_payload.get("patches"),
    )
    template_ratio, limit = template_threshold(template, config["low_proportion"])

    measurements = []
    for frame_payload in history_payload:
        slot = integer(frame_payload.get("slot"), "History calendar cell", -10**9, 10**9)
        light, valid = _planes_for(frame_payload, frame_lookup)
        measurements.append(
            classify_frame(slot, apertures, limit, frame_payload=frame_payload, light=light, valid=valid)
        )
    return template, template_ratio, limit, measurements


def available_slots(payload, measurements):
    decided = {measurement.slot for measurement in measurements
               if measurement.state in (LOW, HIGH)}
    if "available_slots" in payload:
        values = sequence(payload.get("available_slots"), "Available calendar cells", 1, 10**7)
        slots = sorted({integer(value, "Available calendar cell", -10**9, 10**9) for value in values})
    else:
        horizon = integer(payload.get("horizon", 64), "Scheduling horizon", 1, 10**7)
        slots = list(range(horizon))
    # Re-shooting a cell that already has a decided state adds no information.
    return [slot for slot in slots if slot not in decided]


def make_schedule(payload, frame_lookup=None):
    config = parse_config(payload)
    aperture_records = payload.get("apertures")
    if aperture_records is None:
        raise InputError("Provide the three template apertures.")
    grid_shape = next(iter(frame_lookup.values())).shape if frame_lookup else None
    apertures = apertures_from_payload(aperture_records, grid_shape)
    template_payload = mapping(payload.get("template") or {}, "Template record")
    history_payload = _frame_list(payload, "history")

    template, template_ratio, limit, measurements = reduce_history(
        apertures, config, template_payload, history_payload, frame_lookup
    )
    history = {m.slot: m.state for m in measurements}
    models = build_models(config["candidate_periods"], config["eclipse_length"], history)

    conflict = not any(models.values())
    if conflict:
        return {
            "decision": "history_conflict",
            "template_ratio": round(template_ratio, 8),
            "low_limit_ratio": round(limit, 8),
            "history": [m.public() for m in measurements],
            "models": {str(period): [] for period in config["candidate_periods"]},
            "note": "Every candidate period/start is ruled out by the observed history.",
        }

    slots = available_slots(payload, measurements)
    exposure_count = integer(payload.get("exposure_count"), "Make-up exposure count", 1, len(slots))
    _, report = schedule_report(
        slots, exposure_count, config["max_run_gap"], models, config["focus_period"]
    )
    report.update({
        "decision": "schedule",
        "template_ratio": round(template_ratio, 8),
        "low_limit_ratio": round(limit, 8),
        "history": [m.public() for m in measurements],
        "available_slots": slots,
        "models": {
            str(period): [hypothesis.public() for hypothesis in hypotheses]
            for period, hypotheses in models.items()
        },
        "eclipse_length": config["eclipse_length"],
        "candidate_periods": config["candidate_periods"],
    })
    return report


def finding_payload(schedule, aperture_records, config, limit, template_ratio):
    return {
        "kind": "eclipse-makeup-finding",
        "slots": schedule["slots"],
        "guaranteed_periods": schedule["guaranteed_periods"],
        "unsecured_periods": schedule["unsecured_periods"],
        "runs": schedule["runs"],
        "run_groups": schedule["run_groups"],
        "focus_period": config["focus_period"],
        "apertures": aperture_records,
        "eclipse_length": config["eclipse_length"],
        "low_proportion": config["low_proportion"],
        "low_limit_ratio": limit,
        "template_ratio": template_ratio,
        "candidate_periods": config["candidate_periods"],
        "max_run_gap": config["max_run_gap"],
    }


def save_finding(data_root, finding):
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    record = dict(finding)
    record["saved_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    index = root / "eclipse_findings.jsonl"
    with index.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    target = root / f"eclipse-finding-{stamp}-{len(record['slots'])}.json"
    target.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return target


def verify_campaign(payload, frame_lookup=None):
    config = parse_config(payload)
    aperture_records = payload.get("apertures")
    grid_shape = next(iter(frame_lookup.values())).shape if frame_lookup else None
    apertures = apertures_from_payload(aperture_records, grid_shape)
    template_payload = mapping(payload.get("template") or {}, "Template record")
    history_payload = _frame_list(payload, "history")
    template, template_ratio, limit, history_measurements = reduce_history(
        apertures, config, template_payload, history_payload, frame_lookup
    )
    history = {m.slot: m.state for m in history_measurements}
    models = build_models(config["candidate_periods"], config["eclipse_length"], history)
    if not any(models.values()):
        return {"decision": RETURN_CONFLICT,
                "note": "History alone rules out every candidate interpretation."}

    finding = payload.get("finding") or {}
    planned = list(finding.get("slots") or payload.get("planned_slots") or [])
    returned_payload = _frame_list(payload, "returned")
    by_slot = {integer(item.get("slot"), "Returned calendar cell", -10**9, 10**9): item
               for item in returned_payload}

    returned_measurements = []
    for slot in planned:
        frame_payload = by_slot.get(slot)
        if frame_payload is None:
            returned_measurements.append(
                classify_frame(slot, apertures, limit,
                               frame_payload={"slot": slot, "patches": _missing_patches(apertures)},
                               light=None, valid=None)
            )
            continue
        light, valid = _planes_for(frame_payload, frame_lookup)
        returned_measurements.append(
            classify_frame(slot, apertures, limit, frame_payload=frame_payload, light=light, valid=valid)
        )

    if any_conflict(history_measurements, returned_measurements, models):
        return {
            "decision": RETURN_CONFLICT,
            "returned": [m.public() for m in returned_measurements],
            "note": "No candidate period/start fits history together with the returned exposures.",
        }

    updated = fold_measurements(models, returned_measurements)
    window = [integer(value, "Bookable calendar cell", -10**9, 10**9)
              for value in sequence(payload.get("bookable_slots"), "Bookable cells for next shift", 1, 10**7)]
    report = verification_report(updated, window)
    report["returned"] = [m.public() for m in returned_measurements]
    report["history"] = [m.public() for m in history_measurements]
    report["template_ratio"] = round(template_ratio, 8)
    report["low_limit_ratio"] = round(limit, 8)
    return report


def _missing_patches(apertures):
    return {
        role: [[float("nan")] * aperture.size for _ in range(aperture.size)]
        for role, aperture in apertures.items()
    }
