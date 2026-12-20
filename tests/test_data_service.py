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
    (tmp_data / "players.csv").write_text("player_id\nA\n")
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
    path = tmp_data / "players.csv"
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


def test_numeric_player_ids_match_string_requests(tmp_data):
    # player_id is the Kaggle player key: pandas would read it as an int.
    (tmp_data / "players.csv").write_text("player_id,player_name\n9478,S. Scheffler\n")
    assert DataService.player_exists("9478")
    assert DataService.get_players_list() == [{"id": "9478", "name": "S. Scheffler"}]


@pytest.mark.parametrize("path, body", [
    ("/api/rankings/tournament", {"tournament_name": "t", "courses": ["anywhere"]}),
    ("/api/explanations/local", {"player_id": "anyone", "course_id": "anywhere"}),
])
def test_endpoints_return_503_when_data_missing(tmp_data, path, body):
    assert TestClient(app).post(path, json=body).status_code == 503


def test_course_difficulty_returns_503_when_scores_missing(tmp_data):
    (tmp_data / "courses.csv").write_text("course_id,course_name\nC,Course\n")
    assert TestClient(app).get("/api/rankings/course/C/difficulty").status_code == 503


def test_lookups_raise_when_scores_missing(tmp_data):
    (tmp_data / "players.csv").write_text("player_id,player_name\n1,A. Player\n")
    (tmp_data / "courses.csv").write_text("course_id,course_name\nC,Course\n")
    with pytest.raises(DataUnavailableError):
        DataService.get_score("1", "C")
    response = TestClient(app).post("/api/predictions/player-outcome", json={"player_id": "1", "course_id": "C"})
    assert response.status_code == 503
