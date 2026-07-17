"""
Pydantic request/response schemas for the Hotel Booking Cancellation API.

Two input contracts are supported:

1. `/predict` — BookingFeatures: the 33 PCA components (PC_1...PC_33) the
   model was directly trained on.
2. `/predict/raw` — RawBookingInput: raw booking fields (LeadTime, Country,
   ADR, etc.), transformed internally via app/raw_pipeline.py using the
   fitted OneHotEncoder/TargetEncoder/StandardScaler/PCA objects serialized
   by notebooks 03c and 03e. Numerically verified to match the notebook
   pipeline exactly (see tests/test_raw_pipeline.py).
"""

from pydantic import BaseModel, Field, ConfigDict
from typing import Literal

N_COMPONENTS = 33


def _build_pc_fields() -> dict:
    """Dynamically build PC_1..PC_33 float fields for the request model."""
    return {f"PC_{i}": (float, Field(..., description=f"Principal component {i}")) for i in range(1, N_COMPONENTS + 1)}


# Built with pydantic's create_model to avoid hand-typing 33 fields and to
# guarantee this always matches N_COMPONENTS if the pipeline changes.
from pydantic import create_model  # noqa: E402

BookingFeatures = create_model(
    "BookingFeatures",
    __base__=BaseModel,
    **_build_pc_fields(),
)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    is_canceled_prediction: int = Field(..., description="1 = predicted cancellation, 0 = predicted stay")
    cancellation_probability: float = Field(..., description="Predicted probability of cancellation (0-1)")
    model_version: str = Field(..., description="Identifier/hash of the deployed model artifact")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_type: str
    n_features_expected: int
    hyperparameters: dict
    trained_metrics: dict


class RawBookingInput(BaseModel):
    """
    Raw booking fields, as they'd come from a reservation system — no PCA,
    no encoding, no scaling required from the caller. The API applies the
    exact fitted 03c/03e transformers internally (see app/raw_pipeline.py)
    before running inference.

    Field set matches H1.csv/H2.csv minus the target (IsCanceled) and the
    two leakage columns dropped in 03c (ReservationStatus,
    ReservationStatusDate), plus HotelType (Resort Hotel vs City Hotel),
    which 03a derives from which raw source file a row came from.
    """

    model_config = ConfigDict(protected_namespaces=())

    HotelType: Literal["Resort Hotel", "City Hotel"]
    LeadTime: int = Field(..., ge=0)
    ArrivalDateYear: int
    ArrivalDateMonth: str
    ArrivalDateWeekNumber: int = Field(..., ge=1, le=53)
    ArrivalDateDayOfMonth: int = Field(..., ge=1, le=31)
    StaysInWeekendNights: int = Field(..., ge=0)
    StaysInWeekNights: int = Field(..., ge=0)
    Adults: int = Field(..., ge=0)
    Children: float = Field(0, ge=0)
    Babies: int = Field(0, ge=0)
    Meal: str
    Country: str = "Unknown"
    MarketSegment: str
    DistributionChannel: str
    IsRepeatedGuest: int = Field(..., ge=0, le=1)
    PreviousCancellations: int = Field(..., ge=0)
    PreviousBookingsNotCanceled: int = Field(..., ge=0)
    ReservedRoomType: str
    AssignedRoomType: str
    BookingChanges: int = Field(..., ge=0)
    DepositType: str
    Agent: float = 0
    Company: float = 0
    DaysInWaitingList: int = Field(..., ge=0)
    CustomerType: str
    ADR: float
    RequiredCarParkingSpaces: int = Field(..., ge=0)
    TotalOfSpecialRequests: int = Field(..., ge=0)
