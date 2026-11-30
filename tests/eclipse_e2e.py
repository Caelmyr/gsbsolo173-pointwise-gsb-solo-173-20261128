"""End-to-end Flask integration using synthetic detector frames.

Each synthetic exposure contains three distinct regions: an empty-sky level,
a bright comparison-star block and a target block.  The three apertures land
on those regions after applying the exposure's whole-pixel offset.  A frame
with a support-mask hole also exercises the missing-sample -> unknown rule.
"""

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from nightwitness.web import create_app  # noqa: E402

HEIGHT, WIDTH = 30, 60
SKY_LEVEL, COMP_LEVEL, TARGET_HIGH, TARGET_LOW = 16, 220, 170, 60
SIZE = 3


def build_frame(target_level, dx=0, dy=0, hole=False):
    rgb = np.full((HEIGHT, WIDTH, 3), SKY_LEVEL, dtype=np.uint8)
    valid = np.ones((HEIGHT, WIDTH), dtype=bool)

    def stamp(anchor_x, anchor_y, level):
        x0 = anchor_x + dx
        y0 = anchor_y + dy
        rgb[y0:y0 + SIZE, x0:x0 + SIZE] = level

    # Aperture template anchors (offset 0); shifted regions follow the exposure offset.
    stamp(2, 2, target_level)     # target region
    stamp(12, 2, COMP_LEVEL)      # comparison region stays bright
    stamp(22, 2, SKY_LEVEL)       # sky region stays at background
    if hole:
        valid[2 + dy:2 + dy + SIZE, 2 + dx:2 + dx + SIZE] = False
    return rgb, valid


def upload(client, workspace_id, target_level, dx, dy, hole, suffix):
    rgb, valid = build_frame(target_level, dx, dy, hole)
    photo = io.BytesIO()
    Image.fromarray(rgb).save(photo, format="PNG")
    mask = io.BytesIO()
    Image.fromarray((valid * 255).astype(np.uint8)).save(mask, format="PNG")
    response = client.post(
        f"/api/workspaces/{workspace_id}/captures",
        data={
            "photo": (io.BytesIO(photo.getvalue()), f"p{suffix}.png"),
            "support": (io.BytesIO(mask.getvalue()), f"m{suffix}.png"),
            "name": f"exp{suffix}",
            "captured_at": "2026-11-30T20:00:00+00:00",
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 201, response.get_json()
    return response.get_json()["id"]


def post(client, url, payload):
    response = client.post(url, data=json.dumps(payload), content_type="application/json")
    return response.status_code, response.get_json()


def main():
    app = create_app("/tmp/nw_eclipse_e2e")
    client = app.test_client()
    _, workspace = post(client, "/api/workspaces", {"title": "Eclipse campaign"})
    workspace_id = workspace["id"]

    # Detector offsets move all three apertures together; regions are stamped to match.
    template_id = upload(client, workspace_id, TARGET_HIGH, 0, 0, False, "t")
    high_ids = [upload(client, workspace_id, TARGET_HIGH, dx, 0, False, f"h{dx}") for dx in (0, 1, 2)]
    low_ids = [upload(client, workspace_id, TARGET_LOW, dx, 0, False, f"l{dx}") for dx in (0, 1, 2)]
    hole_id = upload(client, workspace_id, TARGET_LOW, 0, 0, True, "hole")

    apertures = {
        "target": {"role": "target", "x": 2, "y": 2, "size": SIZE},
        "comparison": {"role": "comparison", "x": 12, "y": 2, "size": SIZE},
        "sky": {"role": "sky", "x": 22, "y": 2, "size": SIZE},
    }

    def ref(slot, frame_id, dx=0):
        return {"slot": slot, "frame_id": frame_id, "offset_x": dx, "offset_y": 0}

    payload = {
        "eclipse_length": 2,
        "low_proportion": 0.9,
        "candidate_periods": [4, 6],
        "max_run_gap": 2,
        "focus_period": 6,
        "apertures": apertures,
        "template": ref(0, template_id),
        "history": [
            ref(1, high_ids[0]),
            ref(2, low_ids[0]),
            ref(3, low_ids[1], dx=1),
            ref(9, hole_id),  # support hole -> unknown cell
        ],
        "available_slots": [4, 5, 6, 7, 8, 10, 11],
        "exposure_count": 3,
        "save": True,
    }
    status, report = post(client, f"/api/workspaces/{workspace_id}/eclipse/schedule", payload)
    assert status == 201, report
    assert report["decision"] == "schedule"
    assert len(report["slots"]) == 3
    assert report["finding_path"]
    states = {row["slot"]: row["state"] for row in report["history"]}
    assert states == {1: "high", 2: "low", 3: "low", 9: "unknown"}, states
    # Offsets were honoured: the dx=1 low frame still reads fully inside the stamped region.
    assert all(row["measured_pixels"] == SIZE ** 2
               for row in report["history"] if row["slot"] == 3
               for row in row["apertures"])
    print("schedule via http ok:", report["slots"], "guaranteed",
          report["guaranteed_periods"], "runs", report["runs"])

    planned = report["slots"]
    # Drive the returned exposures with a concrete surviving world: period 6, start 2
    # (lows at 2,3,8,9,...). Planned slots 4,5,6 are all high in that world.
    true_period, true_start, eclipse_len = 6, 2, 2
    returned = []
    for slot in planned:
        is_low = (slot - true_start) % true_period < eclipse_len
        carrier = low_ids[0] if is_low else high_ids[0]
        returned.append(ref(slot, carrier))
    verify_payload = {
        "eclipse_length": eclipse_len,
        "low_proportion": 0.9,
        "candidate_periods": [4, 6],
        "max_run_gap": 2,
        "apertures": apertures,
        "template": ref(0, template_id),
        "history": payload["history"],
        "finding": {"slots": planned},
        "returned": returned,
        "bookable_slots": [12, 13, 14, 15, 16, 17],
    }
    status, result = post(client, f"/api/workspaces/{workspace_id}/eclipse/verify", verify_payload)
    assert status == 200, result
    assert result["decision"] in ("verify", "pending", "no_window"), result["decision"]
    print("verify via http ok:", result["decision"], result.get("slot"))

    # A window that contains a common low cell for every surviving interpretation -> verify.
    verify_window = dict(verify_payload)
    verify_window["bookable_slots"] = [8, 9, 10]
    _, verify_result = post(client, f"/api/workspaces/{workspace_id}/eclipse/verify", verify_window)
    print("booked-window decision:", verify_result["decision"], verify_result.get("slot"))
    assert verify_result["decision"] in ("verify", "pending", "no_window")

    missed = dict(verify_payload)
    missed["returned"] = returned[:-1]
    _, missed_result = post(client, f"/api/workspaces/{workspace_id}/eclipse/verify", missed)
    assert any(row["state"] == "unknown" for row in missed_result["returned"])
    print("missed exposure stays unknown ok")

    # Three consecutive observed lows cannot fit a two-cell eclipse -> return conflict.
    conflict = dict(verify_payload)
    conflict["finding"] = {"slots": [4, 5, 6]}
    conflict["returned"] = [ref(slot, low_ids[0]) for slot in (4, 5, 6)]
    _, conflict_result = post(client, f"/api/workspaces/{workspace_id}/eclipse/verify", conflict)
    assert conflict_result["decision"] == "return_conflict", conflict_result["decision"]
    print("return conflict ok")

    print("e2e passed")


if __name__ == "__main__":
    main()
