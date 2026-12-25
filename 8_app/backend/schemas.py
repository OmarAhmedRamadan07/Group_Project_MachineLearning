"""
Pydantic schemas for the TCM Cold-Rolling Fault Diagnosis JSON API.

CoilInput  -> the 51 raw sensor / product readings of one steel coil (strictly validated).
Response models -> the JSON shapes returned by /health, /samples and /predict.
"""
from typing import Annotated, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

# ---------------------------------------------------------------------------
# Reusable constrained number types
# ---------------------------------------------------------------------------
Positive = Annotated[float, Field(gt=0)]                 # value > 0
NonNegative = Annotated[float, Field(ge=0)]              # value >= 0
Ratio = Annotated[float, Field(gt=0, lt=1)]              # 0 < value < 1


# Real healthy coil (samples.json -> healthy_unseen_high_capacity), used as the Swagger example
HEALTHY_EXAMPLE = {
    "thickness_entry": 4.0,
    "thickness_exit": 1.68,
    "width": 1147.0,
    "ys_entry": 370.0,
    "ys_exit": 565.0,
    "work_roll_diam_1": 557.0,
    "work_roll_diam_2": 536.0,
    "work_roll_diam_3": 552.0,
    "work_roll_diam_4": 588.0,
    "work_roll_diam_5": 575.0,
    "work_roll_mileage_1": 68.84,
    "work_roll_mileage_2": 115.23,
    "work_roll_mileage_3": 15.87,
    "work_roll_mileage_4": 75.85,
    "work_roll_mileage_5": 29.66,
    "reduction_1": 0.2942,
    "reduction_2": 0.2135,
    "reduction_3": 0.1404,
    "reduction_4": 0.0778,
    "reduction_5": 0.0456,
    "tension_0": 108990.0,
    "tension_1": 211009.0,
    "tension_2": 250556.0,
    "tension_3": 285051.0,
    "tension_4": 322277.0,
    "tension_5": 105057.0,
    "roll_speed_1": 9.184,
    "roll_speed_2": 11.676,
    "roll_speed_3": 13.584,
    "roll_speed_4": 14.73,
    "roll_speed_5": 15.433,
    "force_1": 10353016.0,
    "force_2": 8273234.0,
    "force_3": 6741375.0,
    "force_4": 4960913.0,
    "force_5": 3768550.0,
    "torque_1": 125235.0,
    "torque_2": 84198.0,
    "torque_3": 86555.0,
    "torque_4": 64634.0,
    "torque_5": 56845.0,
    "gap_1": 2.586,
    "gap_2": 1.995,
    "gap_3": 1.725,
    "gap_4": 1.669,
    "gap_5": 1.581,
    "motor_power_1": 4445.188494,
    "motor_power_2": 3887.237285,
    "motor_power_3": 4482.252086,
    "motor_power_4": 3412.361041,
    "motor_power_5": 3209.743454,
}


class CoilInput(BaseModel):
    """The 51 raw inputs of one coil, with the exact names used in training."""

    model_config = ConfigDict(
        extra="forbid",        # any unknown field -> 422
        strict=True,           # "12" (text) or true/false -> 422, numbers only
        allow_inf_nan=False,   # NaN / Infinity -> 422
        json_schema_extra={
            "description": "One steel coil: 5 product specs + 46 mill measurements.",
            # Real healthy coil from 7_models/samples.json -> "Try it out" in /docs returns 200 OK
            "example": HEALTHY_EXAMPLE,
        },
    )

    # 1) Product specs (5)
    thickness_entry: Positive = Field(..., description="Strip thickness before the mill [mm]")
    thickness_exit: Positive = Field(..., description="Strip thickness after Stand 5 [mm]")
    width: Positive = Field(..., description="Strip width [mm]")
    ys_entry: Positive = Field(..., description="Yield strength at entry [MPa]")
    ys_exit: Positive = Field(..., description="Yield strength at exit [MPa]")

    # 2) Work rolls (10)
    work_roll_diam_1: Positive
    work_roll_diam_2: Positive
    work_roll_diam_3: Positive
    work_roll_diam_4: Positive
    work_roll_diam_5: Positive
    work_roll_mileage_1: NonNegative
    work_roll_mileage_2: NonNegative
    work_roll_mileage_3: NonNegative
    work_roll_mileage_4: NonNegative
    work_roll_mileage_5: NonNegative

    # 3) Reduction ratios per stand (5)
    reduction_1: Ratio
    reduction_2: Ratio
    reduction_3: Ratio
    reduction_4: Ratio
    reduction_5: Ratio

    # 4) Inter-stand tensions (6)
    tension_0: NonNegative
    tension_1: NonNegative
    tension_2: NonNegative
    tension_3: NonNegative
    tension_4: NonNegative
    tension_5: NonNegative

    # 5) Stand measurements (25)
    roll_speed_1: Positive
    roll_speed_2: Positive
    roll_speed_3: Positive
    roll_speed_4: Positive
    roll_speed_5: Positive
    force_1: Positive
    force_2: Positive
    force_3: Positive
    force_4: Positive
    force_5: Positive
    torque_1: Positive
    torque_2: Positive
    torque_3: Positive
    torque_4: Positive
    torque_5: Positive
    gap_1: Positive
    gap_2: Positive
    gap_3: Positive
    gap_4: Positive
    gap_5: Positive
    motor_power_1: Positive
    motor_power_2: Positive
    motor_power_3: Positive
    motor_power_4: Positive
    motor_power_5: Positive

    # ----- cross-field physics rules (error is attached to the field itself) -----
    @field_validator("thickness_exit")
    @classmethod
    def exit_thinner_than_entry(cls, v: float, info: ValidationInfo) -> float:
        entry = info.data.get("thickness_entry")
        if entry is not None and v >= entry:
            raise ValueError(
                f"thickness_exit ({v}) must be smaller than thickness_entry ({entry}) - cold rolling only reduces thickness"
            )
        return v

    @field_validator("ys_exit")
    @classmethod
    def exit_harder_than_entry(cls, v: float, info: ValidationInfo) -> float:
        entry = info.data.get("ys_entry")
        if entry is not None and v <= entry:
            raise ValueError(
                f"ys_exit ({v}) must be greater than ys_entry ({entry}) - cold rolling work-hardens the steel"
            )
        return v


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------
class FaultProbability(BaseModel):
    label: str
    fault_type: str                 # Reduction | Electric | Bearing | WorkRoll
    stand: Optional[int]            # 1..5, or None for the line-wide Reduction fault
    probability: float
    threshold: float
    detected: bool


class RangeWarning(BaseModel):
    field: str
    value: float
    train_min: float
    train_max: float


class PredictionResponse(BaseModel):
    status: str                     # "HEALTHY" | "FAULT_DETECTED"
    is_faulty: bool
    n_faults: int
    confidence: float               # confidence of the final decision (0..1)
    detected_faults: List[FaultProbability]
    affected_stands: List[int]
    line_wide_fault: bool
    probabilities: List[FaultProbability]
    out_of_range_warnings: List[RangeWarning]
    latency_ms: float
    model_name: str
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str]
    model_version: Optional[str]
    n_features: Optional[int]
    n_labels: Optional[int]
    uptime_seconds: float


class Sample(BaseModel):
    id: str
    title: str
    description: str
    true_labels: List[str]
    expected_is_faulty: bool
    features: Dict[str, float]


class SamplesResponse(BaseModel):
    count: int
    samples: List[Sample]
