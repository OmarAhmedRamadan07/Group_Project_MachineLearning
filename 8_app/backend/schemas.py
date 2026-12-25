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


class CoilInput(BaseModel):
    """The 51 raw inputs of one coil, with the exact names used in training."""

    model_config = ConfigDict(
        extra="forbid",        # any unknown field -> 422
        strict=True,           # "12" (text) or true/false -> 422, numbers only
        allow_inf_nan=False,   # NaN / Infinity -> 422
        json_schema_extra={"description": "One steel coil: 5 product specs + 46 mill measurements."},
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
