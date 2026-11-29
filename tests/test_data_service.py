"""Tests for DataService caching and ID validation."""

import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.main import app
from backend.app.services.data import DataService, DataUnavailableError


@pytest.fixture
def tmp_data(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    processed.mkdir()
    monkeypatch.setattr(settings, "data_path", tmp_path)
    DataService.clear_cache()
    yield processed
    DataService.clear_cache()


def test_csv_read_once_while_unchanged(tmp_data, monkeypatch):
    (tmp_data / "player_stats.csv").write_text("player_id\nA\n")
    calls = []
    real_read = pd.read_csv

    def counting_read(*a, **kw):
        calls.append(a)
        return real_read(*a, **kw)

    monkeypatch.setattr("backend.app.services.data.pd.read_csv", counting_read)
    for _ in range(3):
        assert DataService.player_exists("A")
    assert len(calls) == 1


def test_cache_reloads_when_file_changes(tmp_data):
    path = tmp_data / "player_stats.csv"
    path.write_text("player_id\nA\n")
    assert not DataService.player_exists("B")

    path.write_text("player_id\nA\nB\n")
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert DataService.player_exists("B")


def test_exists_raises_when_data_missing(tmp_data):
    with pytest.raises(DataUnavailableError):
        DataService.player_exists("anyone")
    with pytest.raises(DataUnavailableError):
        DataService.course_exists("anywhere")


def test_predict_returns_503_when_data_missing(tmp_data):
    response = TestClient(app).post(
        "/api/predictions/player-outcome",
        json={"player_id": "anyone", "course_id": "anywhere"},
    )
    assert response.status_code == 503
