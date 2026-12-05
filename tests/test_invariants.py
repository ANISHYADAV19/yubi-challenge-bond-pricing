"""Rigorous system invariant and property-based verification tests."""

from datetime import date, timedelta
from decimal import Decimal
import random

import numpy as np

from yubi_bond_engine.batch_engine import compile_batch, price_batch_from_yields, solve_batch_ytm
from yubi_bond_engine.conventions import BusinessDayConvention, DayCountConvention, Frequency
from yubi_bond_engine.elasticity import analyze_price_elasticity
from yubi_bond_engine.models import BondSpec, DemandModelType, DemandSpec
from yubi_bond_engine.pricer import price_bond


def _generate_random_bonds(seed: int = 42, count: int = 40) -> list[BondSpec]:
    rng = random.Random(seed)
    dcs = [
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.ACT_365_FIXED,
        DayCountConvention.ACT_360,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
    ]
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]
    bonds: list[BondSpec] = []
    for i in range(count):
        issue = date(2022, 1, 1) + timedelta(days=rng.randint(0, 700))
        mat_years = rng.randint(6, 20)
        maturity = date(issue.year + mat_years, issue.month, min(issue.day, 28))
        coupon = Decimal(str(round(rng.uniform(0.03, 0.12), 4)))
        face = Decimal(rng.choice(["100", "1000", "10000"]))
        bonds.append(
            BondSpec(
                bond_id=f"INV-{i:03d}",
                face_value=face,
                coupon_rate=coupon,
                issue_date=issue,
                maturity_date=maturity,
                frequency=rng.choice(freqs),
                day_count=rng.choice(dcs),
                business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
                ex_dividend_days=rng.choice([0, 0, 10]),
            )
        )
    return bonds


def test_invariant_clean_plus_accrued_equals_dirty_and_roundtrip():
    settle = date(2026, 7, 15)
    rng = random.Random(99)
    for bond in _generate_random_bonds(seed=7, count=30):
        y = Decimal(str(round(rng.uniform(0.02, 0.14), 5)))
        val = price_bond(bond, settle, ytm=y)
        # Invariant 1: Clean + Accrued == Dirty
        assert abs((val.clean_price + val.accrued_interest) - val.dirty_price) < Decimal("1e-7")

        # Invariant 2: Price -> YTM -> Price round-trip parity
        rt = price_bond(bond, settle, clean_price_pct=val.clean_price_pct)
        assert abs(rt.ytm - val.ytm) < Decimal("1e-8")


def test_invariant_decimal50_vs_numpy_simd_parity():
    settle = date(2026, 7, 15)
    bonds = _generate_random_bonds(seed=101, count=40)
    yields = [0.05 + 0.002 * (i % 15) for i in range(len(bonds))]

    batch = compile_batch(bonds, settle)
    vec = price_batch_from_yields(batch, yields)
    solved = solve_batch_ytm(batch, dirty_prices=vec.dirty_prices)

    for i, bond in enumerate(bonds):
        dec = price_bond(bond, settle, ytm=yields[i])
        rel_dirty = abs(float(dec.dirty_price) - float(vec.dirty_prices[i])) / float(dec.dirty_price)
        rel_clean = abs(float(dec.clean_price) - float(vec.clean_prices[i])) / max(1.0, abs(float(dec.clean_price)))
        assert rel_dirty < 1e-9
        assert rel_clean < 1e-9
        assert abs(float(solved.ytms[i]) - yields[i]) < 1e-10


def test_invariant_permutation_determinism():
    settle = date(2026, 7, 15)
    bonds = _generate_random_bonds(seed=202, count=25)
    yields = [0.065 + 0.001 * i for i in range(len(bonds))]

    batch1 = compile_batch(bonds, settle)
    res1 = price_batch_from_yields(batch1, yields)
    map1 = {bid: float(res1.dirty_prices[i]) for i, bid in enumerate(res1.bond_ids)}

    perm = list(range(len(bonds)))
    random.Random(303).shuffle(perm)
    shuffled_bonds = [bonds[idx] for idx in perm]
    shuffled_yields = [yields[idx] for idx in perm]

    batch2 = compile_batch(shuffled_bonds, settle)
    res2 = price_batch_from_yields(batch2, shuffled_yields)
    map2 = {bid: float(res2.dirty_prices[i]) for i, bid in enumerate(res2.bond_ids)}

    for bid in map1:
        assert abs(map1[bid] - map2[bid]) < 1e-13


def test_invariant_monotonicity_convexity_and_dv01_identity():
    settle = date(2026, 7, 15)
    for bond in _generate_random_bonds(seed=404, count=20):
        y1 = Decimal("0.05")
        y2 = Decimal("0.09")
        y_mid = (y1 + y2) / Decimal("2")

        v1 = price_bond(bond, settle, ytm=y1)
        v2 = price_bond(bond, settle, ytm=y2)
        vm = price_bond(bond, settle, ytm=y_mid)

        # Monotonicity: higher yield => strictly lower dirty price
        assert v1.dirty_price > vm.dirty_price > v2.dirty_price
        # Strict convexity (Jensen's inequality)
        assert vm.dirty_price < (v1.dirty_price + v2.dirty_price) / Decimal("2")
        assert vm.convexity > Decimal("0")

        # Analytical DV01 vs central finite-difference DV01
        eps = Decimal("0.0001")
        vp = price_bond(bond, settle, ytm=y_mid + eps).dirty_price
        vn = price_bond(bond, settle, ytm=y_mid - eps).dirty_price
        fd_dv01 = (vn - vp) / Decimal("2")
        assert abs(vm.dv01 - fd_dv01) / max(Decimal("1"), vm.dirty_price) < Decimal("1e-7")


def test_invariant_elasticity_sign_and_allocation_conservation():
    settle = date(2026, 7, 15)
    bond = _generate_random_bonds(seed=505, count=1)[0]
    for model_type in (DemandModelType.ISOELASTIC, DemandModelType.LINEAR, DemandModelType.LOGISTIC):
        spec = DemandSpec(
            model_type=model_type,
            reference_price=100.0,
            target_supply=350.0,
            scale=5e5,
            elasticity=-1.6,
            intercept=1200.0,
            slope=8.0,
            max_demand=900.0,
            alpha=0.0,
            beta=0.4,
        )
        res = analyze_price_elasticity(bond, settle, spec, eval_ytm=0.07)
        assert res.price_elasticity <= 0.0
        assert res.yield_elasticity >= 0.0
        assert 0.0 <= res.allocated_quantity <= spec.target_supply + 1e-6
        assert np.isfinite(res.clearing_clean_price)
