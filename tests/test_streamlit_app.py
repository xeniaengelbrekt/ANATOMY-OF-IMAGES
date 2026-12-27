from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_starts_without_runtime_exceptions():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    result = AppTest.from_file(str(app_path), default_timeout=20).run()
    assert not result.exception, [str(item) for item in result.exception]
