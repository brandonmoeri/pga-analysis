"""The CLI's explain and features commands load the course fit model themselves."""

from argparse import Namespace

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

import cli
from backend.app.config import settings
from backend.app.services.data import DataService
from backend.app.utils.model_loader import ModelCache, save_model
from pipeline.features import ALL_FEATURES


@pytest.fixture(autouse=True)
def fresh_caches():
    DataService.clear_cache()
    ModelCache.clear()
    yield
    DataService.clear_cache()
    ModelCache.clear()


@pytest.fixture
def model_path(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, len(ALL_FEATURES))), columns=ALL_FEATURES)
    model = xgb.XGBRegressor(n_estimators=10, max_depth=2).fit(X, X["sg_total_last_10"] + rng.normal(size=200))
    path = tmp_path / "course_fit.pkl"
    save_model(model, path, ALL_FEATURES, "test")
    monkeypatch.setattr(settings, "course_fit_model_path", path)
    return path


def test_features_prints_the_models_importances(model_path, capsys):
    cli.feature_importance_command(Namespace(top_n=3))
    rows = [line for line in capsys.readouterr().out.splitlines() if line[:1].isdigit()]
    assert len(rows) == 3
    assert {row.split()[1] for row in rows} <= set(ALL_FEATURES)


def test_explain_prints_shap_contributions(model_path, capsys):
    cli.explain_command(Namespace(player="9478", course="Augusta National", top_n=4))
    out = capsys.readouterr().out
    assert "Prediction:" in out
    assert sum(line.split()[0] in ALL_FEATURES for line in out.splitlines() if line.strip()) == 4


def test_explain_unknown_player_exits_with_a_message(model_path):
    with pytest.raises(SystemExit, match="no prediction"):
        cli.explain_command(Namespace(player="nobody", course="Augusta National", top_n=4))


def test_commands_exit_when_the_model_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "course_fit_model_path", tmp_path / "missing.pkl")
    with pytest.raises(SystemExit, match="did not load"):
        cli.feature_importance_command(Namespace(top_n=3))
    with pytest.raises(SystemExit, match="did not load"):
        cli.explain_command(Namespace(player="9478", course="Augusta National", top_n=4))
