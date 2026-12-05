# Yubi Engineering Campus Challenge Submission

**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Anish  
**Institution & Roll Identifier:** VIT | 23BAI10887  
**GitHub Repository Link:** https://github.com/ANISHYADAV19/yubi-challenge-bond-pricing  
**Target Commit Hash:** 33b89b0a4839a667a0a61f5ae255a253e9e4d734  

---

## 1. Problem Definition
Institutional debt platforms require a deterministic pricing engine that translates heterogeneous bond term sheets into exact cash-flow schedules, dirty/clean prices, risk sensitivities, and clearing analytics. Standard floating-point calculators suffer from IEEE-754 drift, broken stub-period conventions, and non-convergent yield solvers, while naive high-precision loops fail batch throughput targets. Additionally, primary issuance requires coupling bond math with price elasticity of demand to determine clearing yields and optimal issue proceeds.

## 2. Solution Approach with Use Case
**User Flow (Issuance & Secondary Desk):**
1. **Term-Sheet Ingestion:** Submit structured `BondSpec` payloads (fixed, zero-coupon, step-up, amortizing, floating cap/floor, callable/puttable) validated via Pydantic v2.
2. **Schedule & Curve Construction:** Generate calendar-adjusted cash flows and bootstrap/interpolate zero curves.
3. **Dual-Tier Valuation:** Compute audit-grade single-bond metrics in 50-digit `Decimal` or batch-price 10,000+ instruments in vectorized `float64`.
4. **Elasticity & Bookbuilding:** Supply an empirical order book or parametric demand curve against target issue size to obtain price/yield elasticity, clearing yield, and proceeds-optimal price.

**Key Trade-Off:** Pairing a 50-digit `Decimal` reference pricer with a compiled NumPy SIMD batch engine delivers both zero financial rounding drift and >1M bonds/sec throughput, avoiding Cython/Rust build complexity.

## 3. User Interface Design
FastAPI serves both OpenAPI endpoints (`/docs`, `/v1/price`, `/v1/price/batch`, `/v1/elasticity/analyze`, `/v1/curve/bootstrap`) and an embedded HTML/JS **Pricing & Elasticity Workbench** at `/`, allowing users to tweak coupon, YTM, day-count, frequency, and target supply live.

## 4. System Architecture & Technical Approach
- **Financial & Day-Count Formulation:** Supports 7 conventions (`ACT/ACT_ICMA` with Rule-251 quasi-coupon stub splitting, `ACT/ACT_ISDA`, `ACT/365F`, `ACT/360`, `30/360_US`, `30E/360`, `30E/360_ISDA`), 5 business-day roll rules, EOM preservation, and ex-dividend shut periods.
- **Deterministic Math & Solvers:** Uses thread-safe `localcontext(prec=50, ROUND_HALF_EVEN)` for exact discounting and analytical derivatives ($D_{\text{mac}}, D_{\text{mod}}, \text{DV01}, \text{Convexity}$). YTM, YTC/YTP/YTW, and Z-spread use safeguarded Newton-Raphson with bracketed bisection fallback.
- **Curve & Batch Engine:** `market_data.py` implements log-linear discount factor interpolation, natural cubic splines (Thomas algorithm), Nelson-Siegel, and self-consistent par bootstrapping. `batch_engine.py` compiles schedules into contiguous `(N, M)` C-ordered NumPy matrices (`np.sum` along `axis=1`).
- **Demand Elasticity:** Couples bond duration to microeconomic elasticity via $E_y = -E_P \cdot y \cdot D_{\text{mod}} \cdot \frac{P_{\text{dirty}}}{P_{\text{clean}}}$ across isoelastic, linear, logistic, and empirical bid-book curves.

## 5. Invariants, Concurrency & Edge Conditions
- **Guaranteed Invariants (verified in `tests/test_invariants.py`):**
  1. `clean_price + accrued_interest == dirty_price` (`< 1e-7`).
  2. Price–YTM round-trip parity (`< 1e-8` Decimal, `< 1e-10` batch).
  3. Decimal50 vs. NumPy SIMD parity (`< 1e-9` relative error).
  4. Permutation-invariant batch determinism (`< 1e-13`).
  5. Strict yield monotonicity and convexity ($\Delta P/\Delta y < 0$, Jensen midpoint inequality) plus analytical vs. central-difference DV01 parity.
  6. Non-positive price elasticity ($E_P \le 0$) and clearing allocation conservation ($Q_{\text{alloc}} \le Q_{\text{supply}}$).
- **Edge Cases Tested:** Leap-year spans, negative yields, ex-dividend negative accrued interest, off-coupon call dates on weekend rolls, odd front/back stubs, and amortizing schedules.
- **Concurrency:** Stateless functions with thread-local Decimal contexts avoid shared mutable state.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11 (Python 3.11.4, NumPy 2.4.6, pinned single-process CLI over `N=10,000` heterogeneous bonds from `data/sample_portfolio.json`):
- **Schedule Compilation (10,000 bonds):** `2,869.86 ms`
- **Vectorized Price + Risk Latency (p50 / p95 / p99):** `9.93 ms / 10.27 ms / 10.33 ms` (**1,007,440 bonds/sec**)
- **Vectorized YTM Solve (10,000 bonds):** `59.17 ms` (**168,999 solves/sec**), max round-trip error `7.91e-16`
- **Decimal50 vs. SIMD Max Relative Error:** `1.639e-10`
- **Test Suite:** 23/23 tests passing in `1.64s`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Dense `(N, M)` padding sacrifices memory when mixing 1-flow zero-coupons with 360-flow monthly 30Y bonds, trading ~3x memory overhead for contiguous SIMD cache locality.
- **10× Scale Bottlenecks & Remediation:** At 100,000+ bonds, Python-loop schedule compilation (`~28.7s`) and dense `(N, M)` memory dominate. Remediation: cache compiled schedules keyed by `(term_sheet_hash, settlement_date)`, replace dense padding with CSR segmented reductions (`numba`/C++ extension), and shard across multiprocessing workers.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Google Antigravity (Gemini 4 Hydrogen) for architectural scaffolding, code generation, and test authoring.
- **Diagnosed Flaw & Fix:** Initial AI-generated code computed `ACT/ACT_ICMA` discounting time-to-cashflow via `ACT/ACT_ISDA` calendar day fractions, causing a `0.00366` par-price drift on coupon dates (e.g., `100.00366` instead of `100.00000`), and omitted accrued interest on off-coupon call dates when weekend Modified-Following rolled payment dates past a Saturday call date (`YTW` dropped erroneously from `0.0730` to `0.0597`). Diagnosed via unit/invariant tests; fixed by accumulating schedule-consistent ICMA/30-360 period fractions in `_cashflow_times_years` and adding `call_accrued` for off-coupon exercise dates.
