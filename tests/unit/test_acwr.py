"""ACWR math, including the baseline backfill phase-out."""

import pytest

from runsafe.domain.acwr import CHRONIC_WINDOW_DAYS, compute_acwr


def test_steady_state_acwr_is_one() -> None:
    result = compute_acwr([4.0] * 28, baseline_weekly_load=28.0)
    assert result.acwr == pytest.approx(1.0)
    assert result.backfill_active is False


def test_acute_spike_raises_acwr() -> None:
    loads = [2.0] * 21 + [10.0] * 7
    result = compute_acwr(loads, baseline_weekly_load=14.0)
    assert result.acwr == pytest.approx(2.5)


def test_no_data_returns_zero_acwr_with_baseline_chronic() -> None:
    result = compute_acwr([], baseline_weekly_load=20.0)
    assert result.acwr == 0.0
    # with no history the chronic load is the stated baseline, fully blended
    assert result.chronic_daily_load == pytest.approx(20.0 / 7.0)
    assert result.baseline_blend_weight == 1.0


def test_zero_chronic_load_does_not_divide_by_zero() -> None:
    result = compute_acwr([0.0] * 28, baseline_weekly_load=0.0)
    assert result.acwr == 0.0


def test_backfill_blends_baseline_for_new_users() -> None:
    # 3 days of 12 km against a 21 km/week baseline
    result = compute_acwr([12.0, 12.0, 12.0], baseline_weekly_load=21.0)
    assert result.backfill_active is True
    assert result.baseline_blend_weight == pytest.approx(25 / 28)
    # acute: 36/7; chronic: 3*(25/28) + 12*(3/28)
    assert result.acwr == pytest.approx((36 / 7) / (3 * 25 / 28 + 12 * 3 / 28))


def test_backfill_phases_out_at_window() -> None:
    result = compute_acwr([3.0] * CHRONIC_WINDOW_DAYS, baseline_weekly_load=21.0)
    assert result.baseline_blend_weight == 0.0


def test_days_of_history_overrides_padded_series_length() -> None:
    """A zero-filled 28-day window must not disable the backfill."""
    padded = [0.0] * 25 + [12.0, 12.0, 12.0]
    unpadded = compute_acwr([12.0, 12.0, 12.0], baseline_weekly_load=21.0)
    result = compute_acwr(padded, baseline_weekly_load=21.0, days_of_history=3)
    assert result.backfill_active is True
    assert result.acwr == pytest.approx(unpadded.acwr)


def test_days_of_history_capped_at_window() -> None:
    result = compute_acwr([4.0] * 28, baseline_weekly_load=28.0, days_of_history=400)
    assert result.acwr == pytest.approx(1.0)
