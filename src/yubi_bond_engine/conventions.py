"""Day-count conventions, business-day adjustments, and holiday calendars."""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from decimal import Decimal
from enum import Enum
from typing import Iterable, Optional

from .decimal_math import ZERO, high_precision


class DayCountConvention(str, Enum):
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_365_FIXED = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class Frequency(str, Enum):
    ANNUAL = "ANNUAL"
    SEMI_ANNUAL = "SEMI_ANNUAL"
    QUARTERLY = "QUARTERLY"
    MONTHLY = "MONTHLY"
    ZERO = "ZERO"

    @property
    def periods_per_year(self) -> int:
        return {
            Frequency.ANNUAL: 1,
            Frequency.SEMI_ANNUAL: 2,
            Frequency.QUARTERLY: 4,
            Frequency.MONTHLY: 12,
            Frequency.ZERO: 0,
        }[self]

    @property
    def months_per_period(self) -> int:
        return {
            Frequency.ANNUAL: 12,
            Frequency.SEMI_ANNUAL: 6,
            Frequency.QUARTERLY: 3,
            Frequency.MONTHLY: 1,
            Frequency.ZERO: 0,
        }[self]


class Compounding(str, Enum):
    PERIODIC = "PERIODIC"
    ANNUAL = "ANNUAL"
    SEMI_ANNUAL = "SEMI_ANNUAL"
    QUARTERLY = "QUARTERLY"
    MONTHLY = "MONTHLY"
    CONTINUOUS = "CONTINUOUS"


class StubType(str, Enum):
    AUTO = "AUTO"
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class HolidayCalendar:
    """Deterministic business calendar supporting weekends and explicit holiday sets."""

    def __init__(self, name: str = "WEEKEND", holidays: Optional[Iterable[date]] = None) -> None:
        self.name = name
        self.holidays: frozenset[date] = frozenset(holidays or ())

    @classmethod
    def preset(cls, name: str, extra_holidays: Optional[Iterable[date]] = None) -> "HolidayCalendar":
        key = name.upper()
        base: set[date] = set(extra_holidays or ())
        if key in {"IN_FIMMDA", "INDIA", "NSE"}:
            # Recurring fixed-date Indian national/financial market holidays across common pricing years
            for year in range(2020, 2041):
                base.update(
                    {
                        date(year, 1, 26),   # Republic Day
                        date(year, 5, 1),    # Maharashtra Day
                        date(year, 8, 15),   # Independence Day
                        date(year, 10, 2),   # Gandhi Jayanti
                        date(year, 12, 25),  # Christmas
                    }
                )
        elif key in {"US_SIFMA", "US"}:
            for year in range(2020, 2041):
                base.update(
                    {
                        date(year, 1, 1),
                        date(year, 7, 4),
                        date(year, 11, 11),
                        date(year, 12, 25),
                    }
                )
        return cls(name=key, holidays=base)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        if convention == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if convention in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if convention == BusinessDayConvention.MODIFIED_FOLLOWING and cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        if convention in (BusinessDayConvention.PRECEDING, BusinessDayConvention.MODIFIED_PRECEDING):
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            if convention == BusinessDayConvention.MODIFIED_PRECEDING and cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur += timedelta(days=1)
            return cur

        raise ValueError(f"Unsupported business day convention: {convention}")

    def add_business_days(self, d: date, n: int) -> date:
        if n == 0:
            return d
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = d
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur


def is_end_of_month(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, preserve_eom: bool = False) -> date:
    """Add signed months to a date with exact calendar clamping and optional EOM preservation."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    last_day = calendar.monthrange(target_year, target_month)[1]
    if preserve_eom and is_end_of_month(d):
        return date(target_year, target_month, last_day)
    return date(target_year, target_month, min(d.day, last_day))


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and is_end_of_month(d)


def _act_act_isda(start: date, end: date) -> Decimal:
    with high_precision():
        if start.year == end.year:
            denom = Decimal(366 if calendar.isleap(start.year) else 365)
            return Decimal((end - start).days) / denom

        total = ZERO
        year_end = date(start.year + 1, 1, 1)
        denom_first = Decimal(366 if calendar.isleap(start.year) else 365)
        total += Decimal((year_end - start).days) / denom_first

        for y in range(start.year + 1, end.year):
            total += Decimal(1)

        year_start = date(end.year, 1, 1)
        denom_last = Decimal(366 if calendar.isleap(end.year) else 365)
        total += Decimal((end - year_start).days) / denom_last
        return total


def _act_act_icma(
    start: date,
    end: date,
    frequency: Frequency,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    is_front_stub: bool = False,
    preserve_eom: bool = False,
) -> Decimal:
    """ICMA Rule 251 day-count fraction with quasi-coupon period support for odd stubs."""
    freq_per_year = frequency.periods_per_year or 1
    months_step = frequency.months_per_period or 12

    with high_precision():
        if ref_start is not None and ref_end is not None and ref_end > ref_start:
            # Exact regular period or sub-interval inside a single reference period
            approx_months = (ref_end.year - ref_start.year) * 12 + (ref_end.month - ref_start.month)
            if start >= ref_start and end <= ref_end and abs(approx_months - months_step) <= 0 and abs((ref_end - ref_start).days - round(365 * months_step / 12)) <= 5:
                return Decimal((end - start).days) / (Decimal(freq_per_year) * Decimal((ref_end - ref_start).days))

        # Construct notional regular quasi-coupon boundaries covering [start, end]
        boundaries: list[date] = []
        if is_front_stub:
            anchor = ref_end if ref_end is not None else end
            cur = anchor
            boundaries.append(cur)
            k = 1
            while cur > start:
                cur = add_months(anchor, -k * months_step, preserve_eom=preserve_eom)
                boundaries.append(cur)
                k += 1
            boundaries.reverse()
        else:
            anchor = ref_start if ref_start is not None else start
            cur = anchor
            boundaries.append(cur)
            k = 1
            while cur < end:
                cur = add_months(anchor, k * months_step, preserve_eom=preserve_eom)
                boundaries.append(cur)
                k += 1

        total = ZERO
        for q_start, q_end in zip(boundaries[:-1], boundaries[1:]):
            seg_start = max(start, q_start)
            seg_end = min(end, q_end)
            if seg_end > seg_start:
                q_days = (q_end - q_start).days
                total += Decimal((seg_end - seg_start).days) / (Decimal(freq_per_year) * Decimal(q_days))
        return total


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    maturity_date: Optional[date] = None,
    is_front_stub: bool = False,
    preserve_eom: bool = False,
) -> Decimal:
    """Compute exact year fraction alpha(start, end) under the specified day-count convention."""
    if end == start:
        return ZERO
    if end < start:
        return -year_fraction(
            end,
            start,
            convention,
            frequency=frequency,
            ref_start=ref_start,
            ref_end=ref_end,
            maturity_date=maturity_date,
            is_front_stub=is_front_stub,
            preserve_eom=preserve_eom,
        )

    with high_precision():
        if convention == DayCountConvention.ACT_365_FIXED:
            return Decimal((end - start).days) / Decimal(365)

        if convention == DayCountConvention.ACT_360:
            return Decimal((end - start).days) / Decimal(360)

        if convention == DayCountConvention.ACT_ACT_ISDA:
            return _act_act_isda(start, end)

        if convention == DayCountConvention.ACT_ACT_ICMA:
            return _act_act_icma(
                start,
                end,
                frequency=frequency,
                ref_start=ref_start,
                ref_end=ref_end,
                is_front_stub=is_front_stub,
                preserve_eom=preserve_eom,
            )

        y1, m1, d1 = start.year, start.month, start.day
        y2, m2, d2 = end.year, end.month, end.day

        if convention == DayCountConvention.THIRTY_360_US:
            if _is_last_day_of_feb(start) and _is_last_day_of_feb(end):
                d2 = 30
            if _is_last_day_of_feb(start):
                d1 = 30
            if d2 == 31 and d1 in (30, 31):
                d2 = 30
            if d1 == 31:
                d1 = 30
            days_360 = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
            return Decimal(days_360) / Decimal(360)

        if convention == DayCountConvention.THIRTY_E_360:
            if d1 == 31:
                d1 = 30
            if d2 == 31:
                d2 = 30
            days_360 = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
            return Decimal(days_360) / Decimal(360)

        if convention == DayCountConvention.THIRTY_E_360_ISDA:
            if is_end_of_month(start):
                d1 = 30
            if is_end_of_month(end) and not (maturity_date is not None and end == maturity_date and m2 == 2):
                d2 = 30
            days_360 = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
            return Decimal(days_360) / Decimal(360)

        raise ValueError(f"Unsupported day-count convention: {convention}")
