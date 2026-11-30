"""Square-aperture photometry for the eclipse scheduling campaign.

Three apertures travel together on every exposure: the target, one
in-field comparison star and an empty-sky patch.  Each exposure carries a
known whole-pixel column/row offset; the same offset moves every aperture.
Brightness is the mean *linear* luminance over the pixels actually covered
inside the square, matching the Sky mark ledger convention.  Every frame is
sky-subtracted per aperture and the target is divided by the comparison.

A cell stays unknown when an aperture contains an unmeasured detector sample
or when the sky-subtracted comparison value is not positive.
"""

from dataclasses import dataclass, field

import numpy as np

from ..values import InputError, integer, mapping, sequence, value_range

LOW = "low"
HIGH = "high"
UNKNOWN = "unknown"
REDUCED = "reduced"

TARGET = "target"
COMPARISON = "comparison"
SKY = "sky"
ROLES = (TARGET, COMPARISON, SKY)


@dataclass(frozen=True)
class Aperture:
    """A square aperture anchored on its top-left detector pixel."""

    role: str
    x: int
    y: int
    size: int

    def moved(self, dx, dy):
        return Aperture(self.role, self.x + dx, self.y + dy, self.size)

    def bounds(self):
        return self.x, self.y, self.x + self.size, self.y + self.size


@dataclass
class ApertureReading:
    role: str
    x: int
    y: int
    size: int
    expected_pixels: int
    measured_pixels: int
    mean_linear: float | None
    complete: bool

    def public(self):
        return {
            "role": self.role,
            "x": self.x,
            "y": self.y,
            "size": self.size,
            "expected_pixels": self.expected_pixels,
            "measured_pixels": self.measured_pixels,
            "coverage": (self.measured_pixels / self.size ** 2) if self.size else None,
            "mean_linear": None if self.mean_linear is None else round(float(self.mean_linear), 8),
            "complete": self.complete,
        }


@dataclass
class FrameMeasurement:
    """The reduced reading for one calendar cell (one exposure)."""

    slot: int
    offset_x: int
    offset_y: int
    readings: dict
    sky: dict
    net_target: float | None
    net_comparison: float | None
    ratio: float | None
    state: str
    reason: str | None = None

    def public(self):
        return {
            "slot": self.slot,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "apertures": [self.readings[role].public() for role in ROLES],
            "sky": {role: (None if value is None else round(float(value), 8))
                    for role, value in self.sky.items()},
            "net_target": None if self.net_target is None else round(float(self.net_target), 8),
            "net_comparison": None if self.net_comparison is None else round(float(self.net_comparison), 8),
            "ratio": None if self.ratio is None else round(float(self.ratio), 8),
            "state": self.state,
            "reason": self.reason,
        }


def _coerce_aperture(record, role, grid_shape):
    row = mapping(record, f"{role} aperture")
    if row.get("role") not in (None, role):
        raise InputError(f"The {role} aperture record has the wrong role.")
    height, width = grid_shape if grid_shape is not None else (None, None)
    size = integer(row.get("size", 3), f"{role} aperture size", 1, 256)
    x = integer(row.get("x", 0), f"{role} aperture column", -10000, 10000)
    y = integer(row.get("y", 0), f"{role} aperture row", -10000, 10000)
    aperture = Aperture(role, x, y, size)
    if grid_shape is not None:
        x0, y0, x1, y1 = aperture.bounds()
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            raise InputError(f"The {role} aperture must stay inside the detector grid.")
    return aperture


def apertures_from_payload(payload, grid_shape=None):
    """Read the three template apertures (target, comparison, sky)."""
    if isinstance(payload, dict) and all(role in payload for role in ROLES):
        records = payload
    else:
        items = sequence(payload, "Aperture records", 3, 3)
        records = {}
        for item in items:
            row = mapping(item, "Aperture record")
            role = row.get("role")
            if role not in ROLES:
                raise InputError("Aperture roles must be target, comparison and sky.")
            if role in records:
                raise InputError(f"Two apertures claim the {role} role.")
            records[role] = row
    return {role: _coerce_aperture(records[role], role, grid_shape) for role in ROLES}


def _square_pixels(aperture, light=None, valid=None, numeric=None):
    x0, y0, x1, y1 = aperture.bounds()
    if numeric is not None:
        block = np.asarray(numeric, dtype=float)
        if block.shape != (aperture.size, aperture.size):
            raise InputError(f"The numeric {aperture.role} patch must match the aperture size.")
        flat = block.reshape(-1)
        support = np.ones(flat.shape, dtype=bool)
        support &= np.isfinite(flat)
        return flat, support, aperture.size ** 2
    if light is None:
        raise InputError("Provide either detector frames or explicit numeric patches.")
    height, width = light.shape
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        return None, None, aperture.size ** 2
    block_light = light[y0:y1, x0:x1]
    block_valid = valid[y0:y1, x0:x1]
    keep = np.isfinite(block_light) & block_valid
    return block_light, keep, aperture.size ** 2


def read_aperture(aperture, light=None, valid=None, numeric=None):
    values, support, expected = _square_pixels(aperture, light, valid, numeric)
    if values is None:
        return ApertureReading(aperture.role, aperture.x, aperture.y, aperture.size,
                               expected, 0, None, False)
    measured = int(support.sum())
    complete = measured == expected and expected > 0
    mean = float(values[support].mean()) if complete else None
    return ApertureReading(aperture.role, aperture.x, aperture.y, aperture.size,
                           expected, measured, mean, complete)


def _numeric_patches(frame_payload):
    patches = frame_payload.get("patches")
    if patches is None:
        return None
    if not isinstance(patches, dict):
        raise InputError("Numeric patches must be an object keyed by aperture role.")
    missing = [role for role in ROLES if role not in patches]
    if missing:
        raise InputError("Numeric patches must include target, comparison and sky.")
    return patches


def reduce_frame(slot, apertures, *, frame_payload=None, light=None, valid=None, dx=0, dy=0):
    """Reduce one exposure to sky-subtracted ratio without applying a threshold."""

    frame_payload = mapping(frame_payload or {}, "Frame record")
    dx = integer(frame_payload.get("offset_x", dx), "Whole-column offset", -100000, 100000)
    dy = integer(frame_payload.get("offset_y", dy), "Whole-row offset", -100000, 100000)
    moved = {role: apertures[role].moved(dx, dy) for role in ROLES}
    numeric = _numeric_patches(frame_payload)

    readings = {}
    for role in ROLES:
        patch = numeric.get(role) if numeric is not None else None
        readings[role] = read_aperture(moved[role], light, valid, patch)

    incomplete = [role for role in ROLES if not readings[role].complete]
    sky = {role: readings[role].mean_linear for role in ROLES}
    if incomplete:
        return FrameMeasurement(slot, dx, dy, readings, sky, None, None, None,
                                UNKNOWN, "missing sample in " + ", ".join(incomplete))

    net_sky = sky[SKY]
    net_target = readings[TARGET].mean_linear - net_sky
    net_comparison = readings[COMPARISON].mean_linear - net_sky
    if not net_comparison > 0:
        return FrameMeasurement(slot, dx, dy, readings, sky, net_target, net_comparison,
                                None, UNKNOWN, "comparison after sky subtraction is not positive")

    ratio = net_target / net_comparison
    return FrameMeasurement(slot, dx, dy, readings, sky, net_target, net_comparison, ratio, REDUCED)


def classify_frame(slot, apertures, threshold_ratio, *, frame_payload=None,
                   light=None, valid=None, dx=0, dy=0):
    """Reduce one exposure to a low/high/unknown measurement.

    ``threshold_ratio`` is the template ratio times the user proportion.
    Frames with explicit numeric ``patches`` skip the detector planes.
    """

    measurement = reduce_frame(slot, apertures, frame_payload=frame_payload,
                               light=light, valid=valid, dx=dx, dy=dy)
    if measurement.state == UNKNOWN:
        return measurement
    limit = value_range(threshold_ratio, "Low-state ratio limit", 0.0, None)
    measurement.state = LOW if measurement.ratio <= limit else HIGH
    measurement.reason = None
    return measurement


def template_threshold(template, low_proportion):
    """Validate the confirmed out-of-eclipse template and derive the limit."""

    proportion = value_range(low_proportion, "Low-state proportion", 0.000001, 10.0)
    if not all(reading.complete for reading in template.readings.values()):
        raise InputError("The out-of-eclipse template must be fully readable in all three apertures.")
    net_sky = template.sky[SKY]
    net_target = template.readings[TARGET].mean_linear - net_sky
    net_comparison = template.readings[COMPARISON].mean_linear - net_sky
    if not net_comparison > 0:
        raise InputError("The template comparison star after sky subtraction must be positive.")
    template_ratio = net_target / net_comparison
    return template_ratio, template_ratio * proportion


def reduce_template(apertures, *, frame_payload=None, light=None, valid=None, numeric=None):
    frame_payload = dict(mapping(frame_payload or {}, "Template record"))
    if numeric is not None and "patches" not in frame_payload:
        frame_payload["patches"] = numeric
    template = reduce_frame(
        integer(frame_payload.get("slot", 0), "Template slot", -10**9, 10**9),
        apertures, frame_payload=frame_payload, light=light, valid=valid,
    )
    if template.state == UNKNOWN:
        raise InputError("The out-of-eclipse template must be fully readable.")
    return template
