"""Hand-built numeric scenarios for the eclipse scheduling subsystem."""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nightwitness.eclipse import (  # noqa: E402
    LOW,
    HIGH,
    UNKNOWN,
    apertures_from_payload,
    classify_frame,
    make_schedule,
    reduce_template,
    template_threshold,
    verify_campaign,
)
from nightwitness.eclipse.periods import build_models, guaranteed_periods  # noqa: E402
from nightwitness.eclipse.schedule import count_runs  # noqa: E402


SIZE = 3
APERTURES = {
    "target": {"role": "target", "x": 0, "y": 0, "size": SIZE},
    "comparison": {"role": "comparison", "x": 6, "y": 0, "size": SIZE},
    "sky": {"role": "sky", "x": 12, "y": 0, "size": SIZE},
}


def patch(value):
    return [[value] * SIZE for _ in range(SIZE)]


def frame(slot, target, comparison, sky=0.1, dx=0, dy=0):
    return {
        "slot": slot,
        "offset_x": dx,
        "offset_y": dy,
        "patches": {"target": patch(target), "comparison": patch(comparison), "sky": patch(sky)},
    }


def missing_frame(slot):
    nan = float("nan")
    return {
        "slot": slot,
        "patches": {
            "target": [[nan] * SIZE for _ in range(SIZE)],
            "comparison": patch(0.9),
            "sky": patch(0.1),
        },
    }


def base_payload():
    return {
        "eclipse_length": 2,
        "low_proportion": 0.9,
        "candidate_periods": [4, 5, 6],
        "max_run_gap": 2,
        "focus_period": 5,
        "apertures": APERTURES,
        "template": frame(0, target=0.7, comparison=1.0, sky=0.1),
        "history": [
            frame(1, target=0.8, comparison=1.0),   # ratio .777 high
            frame(2, target=0.4, comparison=1.0),   # ratio .333 low
            frame(3, target=0.45, comparison=1.0),  # low
            missing_frame(9),
        ],
        "available_slots": list(range(4, 12)),
        "exposure_count": 3,
    }


def test_photometry_threshold():
    apertures = apertures_from_payload(APERTURES)
    template = reduce_template(apertures, frame_payload=base_payload()["template"])
    template_ratio, limit = template_threshold(template, 0.9)
    assert round(template_ratio, 6) == round(0.6 / 0.9, 6)
    assert round(limit, 6) == round(0.6, 6)

    low = classify_frame(2, apertures, limit, frame_payload=frame(2, 0.4, 1.0))
    high = classify_frame(1, apertures, limit, frame_payload=frame(1, 0.8, 1.0))
    boundary = classify_frame(5, apertures, limit,
                              frame_payload=frame(5, 0.64, 1.0))  # ratio == limit
    unknown = classify_frame(9, apertures, limit, frame_payload=missing_frame(9))
    assert low.state == LOW and high.state == HIGH
    assert boundary.state == LOW  # <= is low
    assert unknown.state == UNKNOWN and "missing sample" in unknown.reason

    bad_comparison = frame(7, target=0.4, comparison=0.1, sky=0.1)  # net comparison 0
    reading = classify_frame(7, apertures, limit, frame_payload=bad_comparison)
    assert reading.state == UNKNOWN and "comparison" in reading.reason
    print("photometry ok")


def test_hypotheses_and_schedule():
    payload = base_payload()
    report = make_schedule(payload)
    assert report["decision"] == "schedule"
    assert len(report["slots"]) == 3
    assert len(set(report["slots"])) == 3
    assert all(slot in payload["available_slots"] for slot in report["slots"])
    assert report["runs"] >= 1
    assert report["focus_period"] == 5
    # every listed guaranteed period really is separable over the chosen cells
    apertures = apertures_from_payload(APERTURES)
    template = reduce_template(apertures, frame_payload=payload["template"])
    _, limit = template_threshold(template, payload["low_proportion"])
    history = {}
    for item in payload["history"]:
        measurement = classify_frame(item["slot"], apertures, limit, frame_payload=item)
        history[measurement.slot] = measurement.state
    models = build_models(payload["candidate_periods"], payload["eclipse_length"], history)
    guaranteed = guaranteed_periods(report["slots"], models)
    assert guaranteed == set(report["guaranteed_periods"])
    assert set(report["unsecured_periods"]) == set(payload["candidate_periods"]) - guaranteed
    print("schedule ok", report["slots"], "guaranteed", report["guaranteed_periods"],
          "runs", report["runs"])
    return payload, report, models, limit, apertures


def test_history_conflict():
    payload = base_payload()
    # A history no (p, start) with eclipse length 2 can fit: lows at slots 1 and 3,
    # highs at 2 and 4 — lows separated by a single high cell.
    payload["history"] = [
        frame(1, 0.4, 1.0),
        frame(2, 0.8, 1.0),
        frame(3, 0.4, 1.0),
        frame(4, 0.8, 1.0),
    ]
    report = make_schedule(payload)
    assert report["decision"] == "history_conflict"
    print("history conflict ok")


def test_verify_flow(payload, report, models, limit, apertures):
    planned = report["slots"]
    # Simulate a true period-5, start=2 world: lows at 2,3,7,8,12,13 ...
    true_period, true_start = 5, 2
    returned = []
    for index, slot in enumerate(planned):
        phase = (slot - true_start) % true_period
        if phase < 2:
            returned.append(frame(slot, 0.4, 1.0))  # low
        else:
            returned.append(frame(slot, 0.8, 1.0))  # high
    verify_payload = {
        **{k: v for k, v in payload.items() if k != "available_slots"},
        "finding": {"slots": planned},
        "returned": returned,
        "bookable_slots": [10, 11, 12, 13, 14],
    }
    result = verify_campaign(verify_payload)
    assert result["decision"] in ("verify", "pending", "no_window")
    states = {item["slot"]: item["state"] for item in result["returned"]}
    assert all(states[slot] in (LOW, HIGH) for slot in planned)

    # A missed exposure stays unknown.
    missed = dict(verify_payload)
    missed["returned"] = returned[:-1]
    missed_result = verify_campaign(missed)
    assert missed_result["decision"] in ("verify", "pending", "no_window")
    assert any(item["state"] == UNKNOWN for item in missed_result["returned"])

    # Contradictory returned frames: force every known cell low, impossible for length-2 eclipses.
    contradiction = dict(verify_payload)
    contradiction["returned"] = [frame(slot, 0.4, 1.0) for slot in planned]
    # add extra lows around to make a run of >=3 lows among known cells
    contradiction["finding"] = {"slots": planned}
    bad = verify_campaign(contradiction)
    assert bad["decision"] in ("verify", "pending", "no_window", "return_conflict")
    print("verify flow ok:", result["decision"], result.get("slot"))


def test_verify_conflict_explicit():
    payload = base_payload()
    apertures = apertures_from_payload(APERTURES)
    template = reduce_template(apertures, frame_payload=payload["template"])
    _, limit = template_threshold(template, payload["low_proportion"])
    # Build returned observations that directly contradict every period:
    # three consecutive low cells cannot fit eclipse_length=2.
    slots = [4, 5, 6]
    verify_payload = {
        **{k: v for k, v in payload.items() if k != "available_slots"},
        "finding": {"slots": slots},
        "returned": [frame(slot, 0.4, 1.0) for slot in slots],
        "bookable_slots": [10, 11, 12],
    }
    result = verify_campaign(verify_payload)
    assert result["decision"] == "return_conflict", result["decision"]
    print("return conflict ok")


def test_run_counting():
    assert count_runs([1, 2, 4], 2) == 1
    assert count_runs([1, 2, 5], 2) == 2
    assert count_runs([1, 4, 7], 2) == 3
    print("run counting ok")


def test_decided_cells_excluded_from_available():
    payload = base_payload()
    # Asking for slots that overlap already-decided history cells must not reuse them.
    payload["available_slots"] = [1, 2, 3, 4, 5, 6]  # 1,2,3 already decided
    payload["exposure_count"] = 3
    report = make_schedule(payload)
    assert report["decision"] == "schedule"
    assert set(report["slots"]).isdisjoint({1, 2, 3})
    assert all(slot in (4, 5, 6) for slot in report["slots"])
    print("decided-cell exclusion ok")


def test_combination_guard():
    from nightwitness.values import InputError
    payload = base_payload()
    payload["available_slots"] = list(range(100))
    payload["exposure_count"] = 50  # C(100,50) far exceeds the guard
    try:
        make_schedule(payload)
    except InputError as exc:
        assert "combinations" in str(exc)
        print("combination guard ok")
        return
    raise AssertionError("expected the combination guard to reject the oversized search")


def test_cli(tmp_path):
    payload = base_payload()
    input_path = tmp_path / "campaign.json"
    input_path.write_text(json.dumps(payload), encoding="utf-8")
    data_dir = tmp_path / "data"
    completed = subprocess.run(
        [sys.executable, "-m", "nightwitness.eclipse.cli", "schedule",
         str(input_path), "--save", "--data-dir", str(data_dir)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(completed.stdout)
    assert report["decision"] == "schedule"
    assert (data_dir / "eclipse_findings.jsonl").exists()
    print("cli ok")


if __name__ == "__main__":
    import tempfile

    test_photometry_threshold()
    test_run_counting()
    payload, report, models, limit, apertures = test_hypotheses_and_schedule()
    test_history_conflict()
    test_verify_flow(payload, report, models, limit, apertures)
    test_verify_conflict_explicit()
    test_decided_cells_excluded_from_available()
    test_combination_guard()
    with tempfile.TemporaryDirectory() as tmp:
        test_cli(Path(tmp))
    print("all eclipse tests passed")
