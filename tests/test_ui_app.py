"""Streamlit UI smoke and navigation tests using AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.app_context import NAV_ITEMS

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")


def test_all_navigation_pages_render_without_exceptions(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "data" / "test_ui.db"))
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "data" / "chroma"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "data" / "uploads"))

    at = AppTest.from_file(APP_FILE, default_timeout=15)
    at.run()
    assert not at.exception

    for nav_name in NAV_ITEMS:
        at.sidebar.radio[0].set_value(nav_name).run()
        assert not at.exception, f"Page '{nav_name}' raised exception: {at.exception}"


def test_programmatic_navigation_buttons_work_without_widget_error(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "data" / "test_ui_nav.db"))
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "data" / "chroma"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "data" / "uploads"))

    at = AppTest.from_file(APP_FILE, default_timeout=15)
    at.run()
    assert not at.exception

    # Click Dashboard quick-action button "Generate Summary"
    summary_btn = next(b for b in at.button if b.key == "qa_summary")
    summary_btn.click().run()
    assert not at.exception
    assert at.sidebar.radio[0].value == "Smart Summaries"
