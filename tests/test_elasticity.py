"""Unit and edge-case tests for price elasticity of demand and institutional clearing."""

from datetime import date
from decimal import Decimal

from yubi_bond_engine.conventions import BusinessDayConvention, DayCountConvention, Frequency
from yubi_bond_engine.elasticity import DemandCurveEvaluator, analyze_price_elasticity
from yubi_bond_engine.models import BondSpec, DemandModelType, DemandSpec, OrderBookBid


def _sample_bond() -> BondSpec:
    return BondSpec(
        bond_id="ELAST-BOND",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.075"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2031, 1, 15),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )


def test_isoelastic_exact_elasticity():
    bond = _sample_bond()
    spec = DemandSpec(
        model_type=DemandModelType.ISOELASTIC,
        reference_price=100.0,
        target_supply=500.0,
        scale=1e7,
        elasticity=-2.25,
    )
    res = analyze_price_elasticity(bond, date(2026, 7, 15), spec, eval_ytm=0.075)
    assert abs(res.price_elasticity - (-2.25)) < 1e-5
    assert res.regime == "ELASTIC"
    assert res.yield_elasticity > 0.0
    assert res.allocated_quantity <= 500.0


def test_linear_and_logistic_clearing():
    bond = _sample_bond()
    lin_spec = DemandSpec(
        model_type=DemandModelType.LINEAR,
        reference_price=100.0,
        target_supply=400.0,
        intercept=1400.0,
        slope=10.0,
    )
    # Q(P) = 1400 - 10P -> clearing at Q=400 is exact P = 100.0
    res = analyze_price_elasticity(bond, date(2026, 7, 15), lin_spec, eval_clean_price_pct=100.0)
    assert abs(res.clearing_clean_price - 100.0) < 1e-5
    assert abs(res.price_elasticity - (-2.5)) < 1e-5

    log_spec = DemandSpec(
        model_type=DemandModelType.LOGISTIC,
        reference_price=100.0,
        target_supply=500.0,
        max_demand=1000.0,
        alpha=0.0,
        beta=0.5,
    )
    ev = DemandCurveEvaluator(log_spec)
    assert abs(ev.demand(100.0) - 500.0) < 1e-9
    assert abs(ev.find_clearing_price(500.0) - 100.0) < 1e-5


def test_empirical_order_book_conversion_and_clearing():
    bond = _sample_bond()
    spec = DemandSpec(
        model_type=DemandModelType.EMPIRICAL_BOOK,
        reference_price=100.0,
        target_supply=250.0,
        bids=[
            OrderBookBid(bidder_id="A", limit_yield=0.072, quantity=100.0),
            OrderBookBid(bidder_id="B", limit_yield=0.075, quantity=150.0),
            OrderBookBid(bidder_id="C", limit_yield=0.078, quantity=200.0),
        ],
    )
    res = analyze_price_elasticity(bond, date(2026, 7, 15), spec, eval_ytm=0.075)
    # Cumulative demand hits 250 at 7.50% YTM -> clearing yield ~0.075
    assert abs(res.clearing_ytm - 0.075) < 1e-5
    assert abs(res.allocated_quantity - 250.0) < 1e-4
