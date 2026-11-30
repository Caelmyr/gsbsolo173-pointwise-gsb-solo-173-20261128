"""Decision-table coverage for the next-booking verification logic."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nightwitness.eclipse.periods import Hypothesis  # noqa: E402
from nightwitness.eclipse.verify import (  # noqa: E402
    NO_WINDOW,
    PENDING,
    VERIFY,
    decide_verification,
)

LENGTH = 2


def h(period, start):
    return Hypothesis(period, start, LENGTH)


def test_verify_when_all_share_a_low():
    # period 4 start 2 -> lows 2,3,6,7 ; period 6 start 2 -> lows 2,3,8,9
    models = {4: [h(4, 2)], 6: [h(6, 2)]}
    result = decide_verification(models, [3, 5, 11])
    assert result["decision"] == VERIFY
    assert result["slot"] == 3
    print("verify branch ok ->", result["slot"], result["common_low_slots"])


def test_pending_when_no_common_low_but_each_has_some():
    # Window 4..7: period-4 start 2 has lows 6,7; period-6 start 4 has lows 4,5.
    # Each interpretation reaches a low in the window, but none is shared.
    models = {4: [h(4, 2)], 6: [h(6, 4)]}
    result = decide_verification(models, [4, 5, 6, 7])
    assert result["decision"] == PENDING, result
    assert result["common_low_slots"] == []
    print("pending branch ok")


def test_no_window_when_an_interpretation_never_dips():
    # Window 10..12: period-4 start 2 lows are 10,11 (present), but period-6
    # start 4 lows at 10? 6-> lows 4,5,10,11 -> present too. Build a window
    # where one hypothesis is high at every bookable cell.
    # period 6 start 0: lows 0,1,6,7,12,13 ; window 8..11 -> all high.
    models = {4: [h(4, 2)], 6: [h(6, 0)]}
    result = decide_verification(models, [8, 9, 10, 11])
    assert result["decision"] == NO_WINDOW, result
    print("no_window branch ok")


def test_multi_hypothesis_common_low():
    # Several surviving starts in one period still share a guaranteed low.
    models = {6: [h(6, 2), h(6, 3)], 4: [h(4, 2)]}
    # slot 2: all three low (p6s2 low at 2; p6s3 low at 2? start3 -> lows3,4 so no)
    # pick slot 3: p6s2 low (2,3), p6s3 low (3,4), p4s2 low (2,3) -> all low
    result = decide_verification(models, [3, 20, 21])
    assert result["decision"] == VERIFY and result["slot"] == 3
    print("multi-hypothesis common low ok")


if __name__ == "__main__":
    test_verify_when_all_share_a_low()
    test_pending_when_no_common_low_but_each_has_some()
    test_no_window_when_an_interpretation_never_dips()
    test_multi_hypothesis_common_low()
    print("verify decision tests passed")
