import hashlib
import json
import pytest

from research_manifest import (
    sha256_file,
    build_manifest,
    write_manifest,
)


@pytest.fixture
def inputs(tmp_path):
    historical = tmp_path / "historical.csv"
    forecasts = tmp_path / "forecasts.csv"

    historical.write_text("return\n0.01\n")
    forecasts.write_text("var\n0.02\n")

    return historical, forecasts


def test_sha256(inputs):
    historical, _ = inputs

    expected = hashlib.sha256(
        historical.read_bytes()
    ).hexdigest()

    assert sha256_file(historical) == expected


def test_fingerprint_changes(inputs):
    historical, _ = inputs

    original = sha256_file(historical)
    historical.write_text("return\n0.02\n")

    assert sha256_file(historical) != original


def test_manifest_parameters(inputs):
    manifest = build_manifest(*inputs, 962)

    parameters = manifest["parameters"]

    assert parameters["common_sample_size"] == 962
    assert parameters["volatility_windows"] == [10, 20, 40]
    assert parameters["calibration_windows"] == [63, 126, 252]
    assert parameters["forecast_refitting"] is False


def test_portfolio_weights(inputs):
    manifest = build_manifest(*inputs, 962)

    assert manifest["portfolio"] == {
        "SPY": 0.5,
        "QQQ": 0.5,
    }


def test_software_versions(inputs):
    manifest = build_manifest(*inputs, 962)

    for package in [
        "python", "numpy", "pandas", "scipy",
        "statsmodels", "arch", "streamlit",
    ]:
        assert manifest["software"][package]


def test_reproducibility(inputs):
    first = build_manifest(*inputs, 962)
    second = build_manifest(*inputs, 962)

    assert first == second


def test_json_roundtrip(inputs, tmp_path):
    manifest = build_manifest(*inputs, 962)

    destination = tmp_path / "manifest.json"

    write_manifest(manifest, destination)

    assert json.loads(
        destination.read_text()
    ) == manifest


def test_invalid_sample_size(inputs):
    with pytest.raises(ValueError):
        build_manifest(*inputs, 0)


def test_missing_input(inputs, tmp_path):
    _, forecasts = inputs

    with pytest.raises(FileNotFoundError):
        build_manifest(
            tmp_path / "missing.csv",
            forecasts,
            962,
        )


def test_private_data_not_embedded(inputs):
    manifest = build_manifest(*inputs, 962)

    serialized = json.dumps(manifest)

    for path in inputs:
        assert str(path) not in serialized
        assert path.read_text() not in serialized
