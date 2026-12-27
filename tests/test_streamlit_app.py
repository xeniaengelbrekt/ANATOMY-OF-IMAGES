from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def run_page(page: str, **state):
    result = AppTest.from_file(str(APP_PATH), default_timeout=60)
    for key, value in state.items():
        result.session_state[key] = value
    result.session_state["page_nav"] = page
    return result.run()


def test_homepage_starts_without_runtime_exceptions_or_sidebar_navigation():
    result = run_page("Главная")
    assert not result.exception, [str(item) for item in result.exception]
    assert not result.radio
    assert any("Что вы хотите исследовать?" in item.value for item in result.subheader)


def test_analysis_workspace_renders_for_selected_preset():
    result = run_page("Рабочее пространство", active_preset="Цвет и тон")
    assert not result.exception, [str(item) for item in result.exception]
    assert any("Цвет и тон" in item.value for item in result.title)
    assert any("Добавить изображения" in item.label for item in result.file_uploader)


def test_method_library_renders_without_runtime_exceptions():
    result = run_page("Библиотека методов")
    assert not result.exception, [str(item) for item in result.exception]
    assert any("Справочник методов" in item.value for item in result.title)


def test_education_is_not_a_separate_navigation_widget():
    result = run_page("Главная")
    assert not result.exception
    assert not result.radio
    assert not any("Обучение" in str(item.value) for item in result.subheader)
