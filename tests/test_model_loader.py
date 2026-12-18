"""Tests for ModelCache loading, manifests and thread safety."""

import pickle
import threading

import joblib
import pytest

from backend.app.utils.model_loader import (
    ModelCache,
    manifest_path_for,
    save_model,
    write_manifest,
)


class FakeModel:
    def __init__(self, features):
        self.feature_names_in_ = list(features)


FEATURES = ["a", "b", "c"]


@pytest.fixture(autouse=True)
def clean_cache():
    ModelCache.clear()
    yield
    ModelCache.clear()


def test_save_and_load_with_manifest(tmp_path):
    path = tmp_path / "m.pkl"
    save_model(FakeModel(FEATURES), path, FEATURES, "v1")

    assert ModelCache.load_models({"m": path}) == {"m": True}
    assert ModelCache.get_metadata("m").model_version == "v1"
    assert ModelCache.get_feature_names("m") == FEATURES
    status = ModelCache.get_status()
    assert status["load_error"] is None
    assert status["details"]["m"]["metadata"]["n_features"] == 3


def test_loads_joblib_dict_bundle(tmp_path):
    # The outcome models are joblib dumps of a dict, which plain pickle.load cannot read.
    path = tmp_path / "bundle.pkl"
    joblib.dump({"calibrated_model": FakeModel(FEATURES), "feature_names": FEATURES}, path)

    assert ModelCache.load_models({"bundle": path}) == {"bundle": True}
    assert ModelCache.get_feature_names("bundle") == FEATURES


def test_legacy_pickle_without_manifest_still_loads(tmp_path):
    path = tmp_path / "legacy.pkl"
    path.write_bytes(pickle.dumps(FakeModel(FEATURES)))

    assert ModelCache.load_models({"legacy": path}) == {"legacy": True}
    assert ModelCache.get_metadata("legacy") is None
    assert ModelCache.get_status()["details"]["legacy"]["metadata"] is None


def test_rejects_file_replaced_after_manifest(tmp_path):
    path = tmp_path / "m.pkl"
    save_model(FakeModel(FEATURES), path, FEATURES, "v1")
    joblib.dump(FakeModel(FEATURES + ["d"]), path)

    assert ModelCache.load_models({"m": path}) == {"m": False}
    assert ModelCache.get_status()["details"]["m"]["error"] == "failed validation"


def test_rejects_feature_mismatch(tmp_path):
    path = tmp_path / "m.pkl"
    joblib.dump(FakeModel(FEATURES), path)
    write_manifest(path, ["a", "c", "b"], "v1")

    assert ModelCache.load_models({"m": path}) == {"m": False}


def test_one_bad_model_does_not_block_others(tmp_path):
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(b"not a pickle")
    good = tmp_path / "good.pkl"
    save_model(FakeModel(FEATURES), good, FEATURES, "v1")

    result = ModelCache.load_models({"bad": bad, "missing": tmp_path / "x.pkl", "good": good})
    assert result == {"bad": False, "missing": False, "good": True}
    status = ModelCache.get_status()
    assert status["load_error"] == "Error loading models"
    assert status["details"]["missing"]["error"] == "not found"


def test_warns_on_library_version_drift(tmp_path, caplog):
    path = tmp_path / "m.pkl"
    joblib.dump(FakeModel(FEATURES), path)
    write_manifest(path, FEATURES, "v1", library_versions={"scikit-learn": "0.1.0"})

    assert ModelCache.load_models({"m": path}) == {"m": True}
    assert "trained with scikit-learn 0.1.0" in caplog.text


class ExplodesOnLoad:
    def __reduce__(self):
        return (_explode, ())


def _explode():
    raise AssertionError("model was unpickled")


@pytest.mark.parametrize("lib", ["scikit-learn", "xgboost", "numpy"])
def test_rejects_model_from_newer_pickled_library_before_unpickling(tmp_path, lib):
    path = tmp_path / "m.pkl"
    joblib.dump(ExplodesOnLoad(), path)
    write_manifest(path, FEATURES, "v1", library_versions={lib: "999.0.0"})

    assert ModelCache.load_models({"m": path}) == {"m": False}
    assert ModelCache.get_status()["details"]["m"]["error"] == "failed validation"


def test_newer_joblib_only_warns(tmp_path, caplog):
    path = tmp_path / "m.pkl"
    joblib.dump(FakeModel(FEATURES), path)
    write_manifest(path, FEATURES, "v1", library_versions={"joblib": "999.0.0"})

    assert ModelCache.load_models({"m": path}) == {"m": True}
    assert "trained with joblib 999.0.0" in caplog.text


def test_xgboost_cpu_distribution_counts_as_xgboost(tmp_path, monkeypatch):
    # On Linux the deploy installs xgboost-cpu, which provides the same xgboost module.
    from backend.app.utils import model_loader

    real_version = model_loader.importlib_metadata.version

    def version(dist):
        if dist == "xgboost":
            raise model_loader.importlib_metadata.PackageNotFoundError(dist)
        if dist == "xgboost-cpu":
            return "2.1.3"
        return real_version(dist)

    monkeypatch.setattr(model_loader.importlib_metadata, "version", version)
    assert model_loader.current_library_versions()["xgboost"] == "2.1.3"

    # So the newer-version guard still applies to it.
    path = tmp_path / "m.pkl"
    joblib.dump(ExplodesOnLoad(), path)
    write_manifest(path, FEATURES, "v1", library_versions={"xgboost": "99.0.0"})
    assert ModelCache.load_models({"m": path}) == {"m": False}


def test_minor_versions_compare_numerically():
    from backend.app.utils.model_loader import _minor

    assert _minor("1.10.0") > _minor("1.9.2")
    assert _minor("1.5.2") == _minor("1.5.0rc1")
    assert _minor(None) is None


def test_reload_is_atomic_for_readers(tmp_path):
    paths = {}
    for i in range(20):
        p = tmp_path / f"m{i}.pkl"
        save_model(FakeModel(FEATURES), p, FEATURES, "v1")
        paths[f"m{i}"] = p
    ModelCache.load_models(paths)

    stop = threading.Event()
    seen = []

    def reader():
        while not stop.is_set():
            seen.append(ModelCache.get_status()["models_loaded"])

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for _ in range(5):
        ModelCache.load_models(paths)
    stop.set()
    for t in threads:
        t.join()

    # Readers never observe a partially populated cache.
    assert set(seen) == {20}


def test_manifest_path():
    from pathlib import Path
    assert manifest_path_for(Path("models/outcome_win.pkl")).name == "outcome_win.meta.json"
