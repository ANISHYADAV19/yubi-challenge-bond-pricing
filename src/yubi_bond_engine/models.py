"""Strict Pydantic v2 domain schemas for bond term sheets, market curves, and elasticity."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

from .conventions import (
    BusinessDayConvention,
    Compounding,
    DayCountConvention,
    Frequency,
    StubType,
)


class CouponStep(BaseModel):
    effective_date: date
    annual_rate: Decimal = Field(..., ge=Decimal("-0.20"), le=Decimal("1.00"))


class AmortizationEvent(BaseModel):
    payment_date: date
    principal_fraction: Decimal = Field(..., gt=Decimal("0"), le=Decimal("1"))


class OptionEvent(BaseModel):
    exercise_date: date
    price_pct: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))


class FloatingRateSpec(BaseModel):
    index_rate: Decimal = Field(..., description="Current benchmark rate (decimal, e.g. 0.065)")
    spread_bps: Decimal = Field(default=Decimal("0"))
    multiplier: Decimal = Field(default=Decimal("1"), gt=Decimal("0"))
    floor_rate: Optional[Decimal] = None
    cap_rate: Optional[Decimal] = None
    forward_rates: dict[date, Decimal] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "FloatingRateSpec":
        if self.floor_rate is not None and self.cap_rate is not None and self.floor_rate > self.cap_rate:
            raise ValueError("floor_rate cannot exceed cap_rate")
        return self


class BondSpec(BaseModel):
    bond_id: str = Field(default="BOND-001", min_length=1)
    face_value: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))
    coupon_rate: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), le=Decimal("1"))
    issue_date: date
    dated_date: Optional[date] = None
    maturity_date: date
    first_coupon_date: Optional[date] = None
    penultimate_coupon_date: Optional[date] = None

    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: str = "WEEKEND"
    holidays: list[date] = Field(default_factory=list)
    accrual_adjusted: bool = False
    end_of_month: bool = False
    stub_type: StubType = StubType.AUTO
    ex_dividend_days: int = Field(default=0, ge=0, le=60)
    redemption_pct: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))

    coupon_schedule: list[CouponStep] = Field(default_factory=list)
    amortization_schedule: list[AmortizationEvent] = Field(default_factory=list)
    floating_spec: Optional[FloatingRateSpec] = None
    call_schedule: list[OptionEvent] = Field(default_factory=list)
    put_schedule: list[OptionEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_dates_and_amortization(self) -> "BondSpec":
        effective_start = self.dated_date or self.issue_date
        if self.maturity_date <= effective_start:
            raise ValueError("maturity_date must be strictly after dated_date/issue_date")
        if self.first_coupon_date is not None:
            if not (effective_start < self.first_coupon_date <= self.maturity_date):
                raise ValueError("first_coupon_date must lie in (dated_date, maturity_date]")
        if self.penultimate_coupon_date is not None:
            if not (effective_start <= self.penultimate_coupon_date < self.maturity_date):
                raise ValueError("penultimate_coupon_date must lie in [dated_date, maturity_date)")
        if self.amortization_schedule:
            total_amort = sum(ev.principal_fraction for ev in self.amortization_schedule)
            if total_amort > Decimal("1.0000000001"):
                raise ValueError("Total amortization principal_fraction cannot exceed 1.0")
        return self


class CashFlow(BaseModel):
    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    year_fraction: Decimal
    coupon_rate: Decimal
    notional_start: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    is_stub: bool = False
    is_ex_dividend: bool = False


class CurveInterpolation(str, Enum):
    LINEAR_ZERO = "LINEAR_ZERO"
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    CUBIC_SPLINE = "CUBIC_SPLINE"
    NELSON_SIEGEL = "NELSON_SIEGEL"


class CurvePoint(BaseModel):
    tenor_years: float = Field(..., gt=0.0)
    rate: float = Field(..., ge=-0.20, le=1.00)


class NelsonSiegelParams(BaseModel):
    beta0: float
    beta1: float
    beta2: float
    tau: float = Field(..., gt=0.0)


class MarketCurve(BaseModel):
    curve_id: str = "SOFR_GOV_BENCHMARK"
    interpolation: CurveInterpolation = CurveInterpolation.LOG_LINEAR_DF
    compounding: Compounding = Compounding.CONTINUOUS
    points: list[CurvePoint] = Field(default_factory=list)
    nelson_siegel: Optional[NelsonSiegelParams] = None

    @model_validator(mode="after")
    def _validate_curve(self) -> "MarketCurve":
        if self.interpolation == CurveInterpolation.NELSON_SIEGEL:
            if self.nelson_siegel is None:
                raise ValueError("nelson_siegel parameters required for NELSON_SIEGEL interpolation")
        else:
            if len(self.points) < 2:
                raise ValueError("At least 2 curve points are required for curve interpolation")
            tenors = [p.tenor_years for p in self.points]
            if len(set(tenors)) != len(tenors):
                raise ValueError("Curve tenor_years must be unique")
        return self


class ValuationResult(BaseModel):
    bond_id: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    clean_price_pct: Decimal
    dirty_price_pct: Decimal
    ytm: Decimal
    ytc: Optional[Decimal] = None
    ytp: Optional[Decimal] = None
    ytw: Optional[Decimal] = None
    macaulay_duration: Decimal
    modified_duration: Decimal
    dv01: Decimal
    convexity: Decimal
    z_spread_bps: Optional[Decimal] = None
    g_spread_bps: Optional[Decimal] = None
    remaining_cash_flows: int


class DemandModelType(str, Enum):
    ISOELASTIC = "ISOELASTIC"
    LINEAR = "LINEAR"
    LOGISTIC = "LOGISTIC"
    EMPIRICAL_BOOK = "EMPIRICAL_BOOK"


class OrderBookBid(BaseModel):
    bidder_id: str = "INST"
    limit_yield: Optional[float] = Field(default=None, ge=-0.20, le=1.00)
    limit_price: Optional[float] = Field(default=None, gt=0.0)
    quantity: float = Field(..., gt=0.0)

    @model_validator(mode="after")
    def _check_quote(self) -> "OrderBookBid":
        if self.limit_yield is None and self.limit_price is None:
            raise ValueError("Each OrderBookBid must specify limit_yield or limit_price")
        return self


class DemandSpec(BaseModel):
    model_type: DemandModelType
    reference_price: float = Field(default=100.0, gt=0.0)
    target_supply: float = Field(..., gt=0.0)
    # Isoelastic: Q = scale * P ** elasticity
    scale: Optional[float] = Field(default=None, gt=0.0)
    elasticity: Optional[float] = Field(default=None, lt=0.0)
    # Linear: Q = max(0, intercept - slope * P)
    intercept: Optional[float] = Field(default=None, gt=0.0)
    slope: Optional[float] = Field(default=None, gt=0.0)
    # Logistic: Q = max_demand / (1 + exp(alpha + beta * (P - reference_price)))
    max_demand: Optional[float] = Field(default=None, gt=0.0)
    alpha: float = 0.0
    beta: Optional[float] = Field(default=None, gt=0.0)
    # Empirical order book
    bids: list[OrderBookBid] = Field(default_factory=list)


class ElasticityResult(BaseModel):
    bond_id: str
    eval_clean_price: float
    eval_dirty_price: float
    eval_ytm: float
    modified_duration: float
    demand_at_eval: float
    price_elasticity: float
    yield_elasticity: float
    demand_dv01: float
    clearing_clean_price: float
    clearing_ytm: float
    clearing_demand: float
    allocated_quantity: float
    bid_to_cover: float
    proceeds_optimal_price: float
    proceeds_optimal_ytm: float
    max_issuer_proceeds: float
    regime: Literal["ELASTIC", "UNIT_ELASTIC", "INELASTIC", "ZERO_DEMAND"]
