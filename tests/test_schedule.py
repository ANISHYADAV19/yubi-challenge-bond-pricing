"""Unit and edge-case tests for cash-flow schedule generation."""

from datetime import date
from decimal import Decimal

from yubi_bond_engine.conventions import BusinessDayConvention, DayCountConvention, Frequency, StubType
from yubi_bond_engine.models import AmortizationEvent, BondSpec, CouponStep, FloatingRateSpec
from yubi_bond_engine.schedule import generate_cash_flows


def test_short_and_long_front_stubs():
    # Issue 2025-02-01, Maturity 2027-06-15, semi-annual -> regular dates 2025-06-15, 2025-12-15, ...
    short_bond = BondSpec(
        bond_id="STUB-SHORT",
        coupon_rate=Decimal("0.08"),
        issue_date=date(2025, 2, 1),
        maturity_date=date(2027, 6, 15),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        stub_type=StubType.SHORT_FRONT,
    )
    flows_short = generate_cash_flows(short_bond)
    assert len(flows_short) == 5
    assert flows_short[0].accrual_start == date(2025, 2, 1)
    assert flows_short[0].accrual_end == date(2025, 6, 15)
    assert flows_short[0].is_stub is True

    long_bond = short_bond.model_copy(update={"bond_id": "STUB-LONG", "stub_type": StubType.LONG_FRONT})
    flows_long = generate_cash_flows(long_bond)
    assert len(flows_long) == 4
    assert flows_long[0].accrual_start == date(2025, 2, 1)
    assert flows_long[0].accrual_end == date(2025, 12, 15)
    assert flows_long[0].is_stub is True


def test_step_up_and_amortizing_schedule():
    bond = BondSpec(
        bond_id="STEP-AMORT",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        issue_date=date(2025, 1, 15),
        maturity_date=date(2029, 1, 15),
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        coupon_schedule=[
            CouponStep(effective_date=date(2025, 1, 15), annual_rate=Decimal("0.06")),
            CouponStep(effective_date=date(2027, 1, 15), annual_rate=Decimal("0.08")),
        ],
        amortization_schedule=[
            AmortizationEvent(payment_date=date(2027, 1, 15), principal_fraction=Decimal("0.40")),
            AmortizationEvent(payment_date=date(2028, 1, 15), principal_fraction=Decimal("0.30")),
        ],
    )
    flows = generate_cash_flows(bond)
    assert len(flows) == 4
    assert [f.notional_start for f in flows] == [
        Decimal("1000"),
        Decimal("1000"),
        Decimal("600"),
        Decimal("300"),
    ]
    assert [f.principal_amount for f in flows] == [
        Decimal("0"),
        Decimal("400"),
        Decimal("300"),
        Decimal("300"),
    ]
    assert flows[0].coupon_amount == Decimal("60")
    assert flows[2].coupon_amount == Decimal("48")  # 600 * 0.08
    assert flows[3].coupon_amount == Decimal("24")  # 300 * 0.08


def test_floating_rate_cap_floor_and_ex_dividend():
    bond = BondSpec(
        bond_id="FRN-EXDIV",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0"),
        issue_date=date(2025, 1, 15),
        maturity_date=date(2026, 7, 15),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_360,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        ex_dividend_days=10,
        floating_spec=FloatingRateSpec(
            index_rate=Decimal("0.05"),
            spread_bps=Decimal("100"),
            floor_rate=Decimal("0.065"),
            cap_rate=Decimal("0.085"),
            forward_rates={
                date(2025, 1, 15): Decimal("0.04"),   # 4% + 1% = 5% -> floored to 6.5%
                date(2025, 7, 15): Decimal("0.065"),  # 6.5% + 1% = 7.5%
                date(2026, 1, 15): Decimal("0.09"),   # 9% + 1% = 10% -> capped at 8.5%
            },
        ),
    )
    # Settlement 2026-07-10 is 5 days before 2026-07-15 payment (< 10 ex-dividend days)
    flows = generate_cash_flows(bond, settlement_date=date(2026, 7, 10))
    assert flows[0].coupon_rate == Decimal("0.065")
    assert flows[1].coupon_rate == Decimal("0.075")
    assert flows[2].coupon_rate == Decimal("0.085")
    assert flows[2].is_ex_dividend is True
