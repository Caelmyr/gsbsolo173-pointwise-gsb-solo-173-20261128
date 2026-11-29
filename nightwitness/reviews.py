"""Review saved surface findings against the operation's actual evidence."""

from uuid import uuid4

import numpy as np

from .store import StaleRecord
from .values import InputError, integer, member, now_iso, text_value


STATES = ("verified", "retake", "note")


def eligibility(result, arrays):
    decision = result.report.get("decision")
    if isinstance(decision, dict) and decision.get("usable") is False:
        return {
            "eligible": False,
            "evidence_revision": result.fingerprint,
            "reason": decision.get("reason") or "The operation did not meet its measurement requirements.",
        }
    if result.operation == "slit-plan":
        stats = result.report.get("statistics", {})
        if not stats.get("all_plates_verified") or stats.get("plates_released", 0) == 0:
            return {
                "eligible": False,
                "evidence_revision": result.fingerprint,
                "reason": "Every plate must pass its native dither checks before the opening plan can be verified.",
            }
        failures = []
        for frame_check in result.report.get("frame_checks", []):
            for plate_check in frame_check.get("plates", []):
                if not plate_check.get("ok"):
                    failures.append((frame_check.get("frame_name"), plate_check.get("plate")))
        if failures:
            return {
                "eligible": False,
                "evidence_revision": result.fingerprint,
                "reason": "Plate dither verification still reports leaks, misses or missing measurements.",
            }
        return {
            "eligible": True, "evidence_revision": result.fingerprint,
            "reason": "All released plates passed the native dither checks on every frame.",
        }
    plane = arrays["main"]
    support = arrays["support"].astype(bool)
    usable = int(np.count_nonzero(support & np.isfinite(plane)))
    if usable < 4:
        return {
            "eligible": False, "evidence_revision": result.fingerprint,
            "reason": "Fewer than four valid measured pixels are saved with this finding.",
        }
    return {
        "eligible": True, "evidence_revision": result.fingerprint,
        "reason": "This saved finding has enough original evidence to be accepted.",
    }


def change_status(store, result_id, payload):
    result = store.find_result(result_id)
    store.verify_result_sources(result)
    planes = store.load_result_arrays(result)
    state = member(payload.get("status"), STATES, "Review decision")
    permission = eligibility(result, planes)
    if state == "verified" and not permission["eligible"]:
        raise InputError(permission["reason"])
    expected = integer(payload.get("revision", 0), "Previous review revision", 0, 100000)
    observer = text_value(payload.get("reviewer", ""), "Inspector initials", 50)
    note = text_value(payload.get("note", ""), "Review note", 700, required=state != "verified")
    identity = uuid4().hex
    latest = None
    with store.transaction() as conn:
        previous = conn.execute(
            "SELECT id,revision,status FROM review WHERE result_id=? ORDER BY revision DESC LIMIT 1",
            (result.id,),
        ).fetchone()
        revision = previous["revision"] if previous is not None else 0
        if revision != expected:
            raise StaleRecord("The review changed after this page opened. Reload before recording a decision.")
        if previous is not None:
            latest = previous["id"]
        if state == "note" and previous is not None:
            state = previous["status"]
        conn.execute(
            "INSERT INTO review VALUES (?,?,?,?,?,?,?,?)",
            (identity, result.id, latest, state, observer, note, now_iso(), revision + 1),
        )
    records = store.review_history(result.id)
    return {"record": next(item for item in records if item["id"] == identity), "eligibility": permission}


def review_directory(store, result):
    arrays = store.load_result_arrays(result)
    records = store.review_history(result.id)
    return {"history": records, "eligibility": eligibility(result, arrays), "decision": records[-1] if records else None}
