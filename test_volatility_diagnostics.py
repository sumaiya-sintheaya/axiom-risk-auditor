import numpy as np
import pandas as pd
import pytest

from volatility_diagnostics import diagnose_volatility


def sample():
    return np.random.default_rng(42).normal(
        0, .01, 1000
    )


def test_output_dimensions():
    summary, correlations = diagnose_volatility(
        sample()
    )

    assert len(summary) == 9
    assert len(correlations) == 60


def test_valid_pvalues():
    summary, _ = diagnose_volatility(sample())

    assert summary["P-value"].between(0, 1).all()
    assert summary["Holm P-value"].between(0, 1).all()


def test_holm_adjustment():
    summary, _ = diagnose_volatility(sample())

    assert (
        summary["Holm P-value"]
        >= summary["P-value"]
    ).all()


def test_valid_autocorrelations():
    _, correlations = diagnose_volatility(sample())

    assert correlations[
        "Autocorrelation"
    ].between(-1, 1).all()


def test_volatility_clustering():
    rng = np.random.default_rng(42)

    scale = np.tile(
        np.repeat([.005, .05], 100),
        10,
    )

    values = rng.normal(size=len(scale)) * scale

    summary, _ = diagnose_volatility(values)

    squared = summary[
        summary["Series"] == "Squared Returns"
    ]

    assert (squared["Holm P-value"] < .05).all()


def test_scale_invariance():
    first, _ = diagnose_volatility(sample())
    second, _ = diagnose_volatility(sample() * 100)

    assert np.allclose(
        first["P-value"],
        second["P-value"],
    )


def test_reproducibility():
    first, _ = diagnose_volatility(sample())
    second, _ = diagnose_volatility(sample())

    pd.testing.assert_frame_equal(first, second)


def test_constant_returns():
    with pytest.raises(ValueError):
        diagnose_volatility(np.zeros(1000))


def test_insufficient_history():
    with pytest.raises(ValueError):
        diagnose_volatility(np.zeros(50))


def test_nonfinite_returns():
    values = sample()
    values[100] = np.nan

    with pytest.raises(ValueError):
        diagnose_volatility(values)


@pytest.mark.parametrize(
    "lags",
    [(), (0,), (-1,), (5, 5), (2.5,)],
)
def test_invalid_lags(lags):
    with pytest.raises(ValueError):
        diagnose_volatility(sample(), lags=lags)


def test_invalid_significance():
    with pytest.raises(ValueError):
        diagnose_volatility(
            sample(), significance=1.5
        )
