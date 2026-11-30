"""NightWitness eclipsing-star make-up scheduling and exposure verification."""

from .campaign import make_schedule, save_finding, verify_campaign
from .periods import (
    Hypothesis,
    build_models,
    guaranteed_periods,
    surviving_hypotheses,
)
from .photometry import (
    HIGH,
    LOW,
    UNKNOWN,
    Aperture,
    apertures_from_payload,
    classify_frame,
    reduce_template,
    template_threshold,
)
from .schedule import count_runs, plan_schedule, run_groups
from .verify import (
    NO_WINDOW,
    PENDING,
    RETURN_CONFLICT,
    VERIFY,
    decide_verification,
    fold_measurements,
)

__all__ = [
    "make_schedule",
    "save_finding",
    "verify_campaign",
    "Hypothesis",
    "build_models",
    "guaranteed_periods",
    "surviving_hypotheses",
    "HIGH",
    "LOW",
    "UNKNOWN",
    "Aperture",
    "apertures_from_payload",
    "classify_frame",
    "reduce_template",
    "template_threshold",
    "count_runs",
    "plan_schedule",
    "run_groups",
    "NO_WINDOW",
    "PENDING",
    "RETURN_CONFLICT",
    "VERIFY",
    "decide_verification",
    "fold_measurements",
]
