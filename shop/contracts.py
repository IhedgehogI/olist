"""Validated public payloads shared by HTTP, gRPC and the Kafka consumer."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from .common import group

UID_PATTERN = r"^[a-zA-Z0-9_-]{1,64}$"
UID = Annotated[str, Field(pattern=UID_PATTERN)]


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: uuid.UUID
    uid: UID
    event_time: AwareDatetime
    kind: Literal["view", "cart", "purchase", "exposure", "unsubscribe"]
    product_id: UID | None = None
    amount: float = Field(default=0, ge=0, allow_inf_nan=False)
    version: str = Field(default="1", min_length=1, max_length=64)

    @model_validator(mode="after")
    def validate_event(self) -> Self:
        if self.event_time > datetime.now(UTC) + timedelta(minutes=5):
            raise ValueError("future event")
        if self.kind == "purchase" and (not self.product_id or self.amount <= 0):
            raise ValueError("missing purchase fields")
        return self

    def payload(self) -> dict:
        """Only the server assigns arms. Historical purchases have no treatment."""
        return self.model_dump(mode="json") | {
            "arm": None if self.version == "olist" else group(self.uid)
        }


class Offer(BaseModel):
    uid: str
    risk: float | None
    cate: float | None
    arm: int | None
    stock_verified: bool
    eligible: bool
    communicate: bool
    products: list[str]
    net_brl: float | None
    version: str


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    recency: int = Field(ge=0, le=89)
    frequency: int = Field(ge=1)
    monetary: float = Field(gt=0)
    units: int = Field(ge=1)
    span: int = Field(ge=0, le=89)
    sp: Literal[0, 1]
    weekend: Literal[0, 1]


# Order is part of the trained model input contract.
FEATURES = list(Features.model_fields)


class Score(BaseModel):
    risk: float = Field(ge=0, le=1)
    version: str


class Receipt(BaseModel):
    inserted: bool


class BulkReceipt(BaseModel):
    inserted: int = Field(ge=0)
