from streamlit.testing.v1 import AppTest


def test_performance_dashboard():
    app = AppTest.from_string("""
from test_forecast_comparison import sample
from forecast_performance_dashboard import render_forecast_performance
render_forecast_performance(sample())
""").run()

    assert not app.exception
    assert len(app.dataframe) == 2
    assert "VaR Rank" in app.dataframe[0].value.columns

    app.selectbox(
        key="forecast_performance_metric"
    ).set_value("FZ0 Score")

    app.selectbox(
        key="forecast_performance_level"
    ).set_value(99)

    app.run()

    assert not app.exception
    assert "FZ0 Rank" in app.dataframe[0].value.columns
    assert len(app.dataframe[1].value) == 1


def test_missing_forecasts():
    app = AppTest.from_string("""
from forecast_performance_dashboard import render_forecast_performance
render_forecast_performance(None)
""").run()

    assert not app.exception
    assert len(app.info) == 1
