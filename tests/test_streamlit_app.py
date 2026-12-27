from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_starts_without_runtime_exceptions():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    result = AppTest.from_file(str(app_path), default_timeout=20).run()
    assert not result.exception, [str(item) for item in result.exception]


def test_metric_passport_page_renders_without_runtime_exceptions():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    result = AppTest.from_file(str(app_path), default_timeout=20).run()
    result.radio[0].set_value("Паспорта метрик").run()
    assert not result.exception, [str(item) for item in result.exception]


def test_synthetic_validation_page_renders_without_runtime_exceptions():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    result = AppTest.from_file(str(app_path), default_timeout=20).run()
    result.radio[0].set_value("Контрольные образцы").run()
    assert not result.exception, [str(item) for item in result.exception]


def test_sensitivity_analysis_page_renders_and_switches_reference_patterns():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    result = AppTest.from_file(str(app_path), default_timeout=60).run()
    result.radio[0].set_value("Анализ чувствительности").run()
    assert not result.exception, [str(item) for item in result.exception]
    result.selectbox[0].set_value("high_frequency_texture").run()
    assert not result.exception, [str(item) for item in result.exception]
