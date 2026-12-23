import numpy as np
import pandas as pd
import pytest

from market_regimes import classify_regimes


def sample():
    rng = np.random.default_rng(42)
    return rng.normal(0, .01, 500)


def test_output_length():
    result = classify_regimes(sample())
    assert len(result) == 500


def test_warmup():
    result = classify_regimes(sample())
    assert (
        result.iloc[:146]["Regime"]
        == "Unavailable"
    ).all()
    assert result.iloc[146]["Regime"] != "Unavailable"


def test_no_lookahead():
    original = sample()
    modified = original.copy()
    modified[300:] *= 10

    first = classify_regimes(original)
    second = classify_regimes(modified)

    pd.testing.assert_frame_equal(
        first.iloc[:301],
        second.iloc[:301],
    )


def test_annualized_volatility():
    values = sample()
    result = classify_regimes(values)

    expected = (
        np.std(values[280:300], ddof=1)
        * np.sqrt(252)
    )

    assert np.isclose(
        result.iloc[300]["Annualized Volatility"],
        expected,
    )


def test_constant_returns():
    result = classify_regimes(np.zeros(500))

    assert (
        result.iloc[146:]["Regime"] == "Normal"
    ).all()


def test_volatility_shock():
    values = sample()
    values[300:320] *= 20

    result = classify_regimes(values)

    assert result.iloc[320]["Regime"] == "High"


def test_invalid_returns():
    values = sample()
    values[100] = np.nan

    with pytest.raises(ValueError):
        classify_regimes(values)


def test_insufficient_history():
    with pytest.raises(ValueError):
        classify_regimes(np.zeros(50))


@pytest.mark.parametrize("window", [0, 1, -5, 2.5])
def test_invalid_window(window):
    with pytest.raises(ValueError):
        classify_regimes(
            sample(),
            volatility_window=window,
        )
