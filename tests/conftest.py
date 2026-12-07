"""Общие настройки тестов."""
from __future__ import annotations

import dataclasses

import pytest

import src.assistant


@pytest.fixture(autouse=True)
def isolated_log_dir(tmp_path, monkeypatch):
    """answer() пишет лог во временный каталог теста, а не в реальный logs/."""
    patched = dataclasses.replace(src.assistant.settings, log_dir=tmp_path / "logs")
    monkeypatch.setattr(src.assistant, "settings", patched)
    return patched.log_dir
