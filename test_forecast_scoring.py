import numpy as np
import pytest

from forecast_scoring import quantile_score, fz0_score


def test_quantile_score():
    result = quantile_score(
        [.03, .01, .02],
        [.02, .02, .02],
        95,
    )
    np.testing.assert_allclose(
        result, [.0095, .0005, 0]
    )


def test_fz0_formula():
    base = .02 / .04 + np.log(.04) - 1

    result = fz0_score(
        [.01, .03],
        [.02, .02],
        [.04, .04],
        95,
    )

    np.testing.assert_allclose(
        result, [base, base + 5]
    )


def test_fz0_scale_consistency():
    losses = np.array([.01, .03])
    var = np.array([.02, .02])
    es = np.array([.04, .04])

    original = fz0_score(losses, var, es)
    scaled = fz0_score(
        losses * 100, var * 100, es * 100
    )

    np.testing.assert_allclose(
        scaled - original, np.log(100)
    )


def test_true_forecast_better():
    losses = (np.arange(10000) + .5) / 10000

    correct = fz0_score(
        losses,
        np.full(10000, .95),
        np.full(10000, .975),
    ).mean()

    incorrect = fz0_score(
        losses,
        np.full(10000, .90),
        np.full(10000, .95),
    ).mean()

    assert correct < incorrect


@pytest.mark.parametrize(
    "var, es",
    [(0, .04), (.03, .02), (-.01, .02)]
)
def test_invalid_tail_forecasts(var, es):
    with pytest.raises(ValueError):
        fz0_score([.01], [var], [es])


def test_misaligned_forecasts():
    with pytest.raises(ValueError):
        quantile_score([.01, .02], [.03])


def test_invalid_confidence():
    with pytest.raises(ValueError):
        quantile_score([.01], [.02], 100)


def test_nonfinite_input():
    with pytest.raises(ValueError):
        fz0_score([np.nan], [.02], [.03])
