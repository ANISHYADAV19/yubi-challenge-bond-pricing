"""Unit and edge-case tests for day-count conventions, EOM rules, and holiday calendars."""

from datetime import date
from decimal import Decimal

from yubi_bond_engine.conventions import (
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    HolidayCalendar,
    add_months,
    year_fraction,
)


from yubi_bond_engine.decimal_math import high_precision


def test_act_365_and_act_360_exact():
    d1, d2 = date(2025, 1, 15), date(2025, 7, 15)
    # 181 days in non-leap 2025
    with high_precision():
        assert year_fraction(d1, d2, DayCountConvention.ACT_365_FIXED) == Decimal(181) / Decimal(365)
        assert year_fraction(d1, d2, DayCountConvention.ACT_360) == Decimal(181) / Decimal(360)


def test_act_act_isda_leap_boundary():
    # Spans 2024 (leap, 366) and 2025 (non-leap, 365)
    d1, d2 = date(2024, 7, 1), date(2025, 7, 1)
    # 2024-07-01 to 2025-01-01 = 184 days / 366; 2025-01-01 to 2025-07-01 = 181 days / 365
    with high_precision():
        expected = Decimal(184) / Decimal(366) + Decimal(181) / Decimal(365)
    got = year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA)
    assert abs(got - expected) < Decimal("1e-45")


def test_act_act_icma_regular_and_stub():
    # Regular semi-annual period 2025-01-15 to 2025-07-15 -> exactly 0.5
    p_start, p_end = date(2025, 1, 15), date(2025, 7, 15)
    alpha = year_fraction(
        p_start,
        p_end,
        DayCountConvention.ACT_ACT_ICMA,
        frequency=Frequency.SEMI_ANNUAL,
        ref_start=p_start,
        ref_end=p_end,
    )
    assert alpha == Decimal("0.5")

    # Short front stub: 2025-03-15 to 2025-07-15 (122 days) inside notional period 2025-01-15..2025-07-15 (181 days)
    stub_alpha = year_fraction(
        date(2025, 3, 15),
        date(2025, 7, 15),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=Frequency.SEMI_ANNUAL,
        ref_start=date(2025, 3, 15),
        ref_end=date(2025, 7, 15),
        is_front_stub=True,
    )
    with high_precision():
        expected = Decimal(122) / (Decimal(2) * Decimal(181))
    assert abs(stub_alpha - expected) < Decimal("1e-45")


def test_thirty_360_variants_feb_eom_and_31st():
    # 30/360 US: Feb 28 (non-leap) to Feb 29 (leap)
    f1 = year_fraction(date(2023, 2, 28), date(2024, 2, 29), DayCountConvention.THIRTY_360_US)
    assert f1 == Decimal("1")

    # 30/360 US: 2025-01-31 to 2025-03-31 -> D1=30, D2=30 -> 60/360
    f2 = year_fraction(date(2025, 1, 31), date(2025, 3, 31), DayCountConvention.THIRTY_360_US)
    with high_precision():
        assert f2 == Decimal(60) / Decimal(360)

    # 30E/360: 2025-01-31 to 2025-02-28 -> D1=30, D2=28 -> 28/360
    f3 = year_fraction(date(2025, 1, 31), date(2025, 2, 28), DayCountConvention.THIRTY_E_360)
    with high_precision():
        assert f3 == Decimal(28) / Decimal(360)

    # 30E/360 ISDA: 2025-02-28 is EOM and NOT maturity -> D2 becomes 30 -> 30/360
    f4 = year_fraction(
        date(2025, 1, 31),
        date(2025, 2, 28),
        DayCountConvention.THIRTY_E_360_ISDA,
        maturity_date=date(2030, 1, 31),
    )
    with high_precision():
        assert f4 == Decimal(30) / Decimal(360)


def test_business_day_conventions_and_eom():
    cal = HolidayCalendar.preset("IN_FIMMDA")
    # 2026-08-15 is Saturday AND Independence Day; 2026-08-16 is Sunday -> Monday 2026-08-17
    assert cal.adjust(date(2026, 8, 15), BusinessDayConvention.FOLLOWING) == date(2026, 8, 17)
    assert cal.adjust(date(2026, 8, 15), BusinessDayConvention.PRECEDING) == date(2026, 8, 14)

    # 2026-01-31 is Saturday; FOLLOWING is Feb 2 (month crossed), so MODIFIED_FOLLOWING rolls back to Jan 30
    assert cal.adjust(date(2026, 1, 31), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 1, 30)

    # EOM preservation across leap Feb -> Aug -> Feb
    assert add_months(date(2024, 2, 29), 6, preserve_eom=True) == date(2024, 8, 31)
    assert add_months(date(2024, 8, 31), 6, preserve_eom=True) == date(2025, 2, 28)
