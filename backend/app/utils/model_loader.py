"""
Model loading and caching utilities.
Manages lifecycle of ML models in memory.

Every model file ``<name>.pkl`` may have a sidecar manifest ``<name>.meta.json``
recording what the model expects and how it was built:

    {
      "manifest_version": 1,
      "model_version": "2026.01-xgb",
      "feature_names": ["driving_distance_norm", ...],
      "sha256": "<hex digest of the .pkl>",
      "created_at": "2026-01-19T12:00:00",
      "library_versions": {"python": "3.11.9", "scikit-learn": "1.8.0", ...}
    }

When a manifest is present the loader refuses a model whose file hash or
feature list disagrees with it, or which was trained with a newer minor version
of scikit-learn, XGBoost or NumPy than is installed (unpickling into an older
version is unsupported). Other version differences are logged as warnings.
Use ``save_model`` to write both files together; models without a manifest
still load, with a warning.
"""

import hashlib
import json
import logging
import platform
import threading
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
TRACKED_LIBRARIES = ("scikit-learn", "xgboost", "numpy", "joblib")
# Other distributions that install the same module, such as xgboost's CPU-only wheel on Linux.
ALTERNATE_DISTRIBUTIONS = {"xgboost": ("xgboost-cpu",)}
# Libraries whose objects live inside the pickle: a model from a newer version is refused.
PICKLED_LIBRARIES = ("scikit-learn", "xgboost", "numpy")


class ModelValidationError(Exception):
    """A model file does not match its manifest."""


@dataclass(frozen=True)
class ModelMetadata:
    model_version: str
    feature_names: List[str]
    sha256: str
    created_at: Optional[str]
    library_versions: Dict[str, Optional[str]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_version": self.model_version,
            "n_features": len(self.feature_names),
            "sha256": self.sha256,
            "created_at": self.created_at,
            "library_versions": self.library_versions,
        }


# ----------------------------------------------------------------------------
# Manifest helpers
# ----------------------------------------------------------------------------

def manifest_path_for(model_path: Path) -> Path:
    return model_path.with_suffix(".meta.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_library_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {"python": platform.python_version()}
    for lib in TRACKED_LIBRARIES:
        versions[lib] = None
        for dist in (lib, *ALTERNATE_DISTRIBUTIONS.get(lib, ())):
            try:
                versions[lib] = importlib_metadata.version(dist)
                break
            except importlib_metadata.PackageNotFoundError:
                continue
    return versions


def _model_feature_names(model: Any) -> Optional[List[str]]:
    """Feature names the model object itself carries, if any."""
    if isinstance(model, dict) and "feature_names" in model:
        return [str(f) for f in model["feature_names"]]
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return [str(f) for f in names]
    return None


def write_manifest(
    model_path: Path,
    feature_names: List[str],
    model_version: str,
    library_versions: Optional[Dict[str, Optional[str]]] = None,
    created_at: Optional[str] = None,
) -> Path:
    """Write the sidecar manifest for an existing model file."""
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "model_version": model_version,
        "feature_names": list(feature_names),
        "sha256": _sha256(model_path),
        "created_at": created_at or datetime.now().isoformat(timespec="seconds"),
        "library_versions": library_versions if library_versions is not None else current_library_versions(),
    }
    out = manifest_path_for(model_path)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(out)
    return out


def save_model(model: Any, model_path: Path, feature_names: List[str], model_version: str) -> Path:
    """Persist a model and its manifest. Training code should use this instead of pickle.dump."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = model_path.with_suffix(model_path.suffix + ".tmp")
    joblib.dump(model, tmp)
    tmp.replace(model_path)
    return write_manifest(model_path, feature_names, model_version)


def _read_manifest(model_path: Path) -> Optional[ModelMetadata]:
    path = manifest_path_for(model_path)
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("manifest_version") != MANIFEST_VERSION:
        raise ModelValidationError(f"unsupported manifest_version {raw.get('manifest_version')!r} in {path.name}")
    return ModelMetadata(
        model_version=str(raw["model_version"]),
        feature_names=[str(f) for f in raw["feature_names"]],
        sha256=str(raw["sha256"]),
        created_at=raw.get("created_at"),
        library_versions=dict(raw.get("library_versions") or {}),
    )


def _minor(version: Optional[str]) -> Optional[tuple[int, ...]]:
    """(major, minor) as integers, so 1.10 sorts after 1.9. None if unparseable."""
    if not version:
        return None
    try:
        return tuple(int("".join(ch for ch in part if ch.isdigit()) or 0) for part in version.split(".")[:2])
    except ValueError:
        return None


def _check_library_versions(name: str, meta: ModelMetadata) -> None:
    """
    Refuse a model whose pickled objects come from a newer minor version of their
    library than the one installed: unpickling into an older scikit-learn,
    XGBoost or NumPy is unsupported and can fail or silently misbehave.
    Any other difference is logged as a warning.
    """
    installed = current_library_versions()
    for lib, trained in meta.library_versions.items():
        running = installed.get(lib)
        t, r = _minor(trained), _minor(running)
        if t is None or r is None or t == r:
            continue
        if lib in PICKLED_LIBRARIES and r < t:
            raise ModelValidationError(
                f"{name}: trained with {lib} {trained}, but {running} is installed; "
                f"retrain with `python -m pipeline.train` or install {lib} {trained}"
            )
        logger.warning(f"{name}: trained with {lib} {trained}, running {running}")


def _load_one(name: str, model_path: Path) -> tuple[Any, Optional[ModelMetadata]]:
    meta = _read_manifest(model_path)

    if meta is not None:
        actual = _sha256(model_path)
        if actual != meta.sha256:
            raise ModelValidationError(f"{name}: file hash does not match manifest (file replaced without updating manifest?)")
        # Before unpickling: loading the file is itself the unsafe step.
        _check_library_versions(name, meta)
    else:
        logger.warning(f"{name}: no manifest at {manifest_path_for(model_path).name}; feature list and versions are unverified")

    # joblib.load reads both plain pickles and joblib dumps.
    model = joblib.load(model_path)

    if meta is not None:
        own = _model_feature_names(model)
        if own is not None and own != meta.feature_names:
            raise ModelValidationError(f"{name}: model's feature names do not match manifest")

    return model, meta


# ----------------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------------

class ModelCache:
    """
    Thread-safe cache for loaded ML models.

    Loading builds a fresh set of models and swaps it in under the lock, so
    readers see either the old set or the new one, never a half-loaded mix.
    """

    _instance = None
    _lock = threading.RLock()
    _models: Dict[str, Any] = {}
    _metadata: Dict[str, Optional[ModelMetadata]] = {}
    _errors: Dict[str, str] = {}
    _loaded_at: Optional[datetime] = None
    _load_error: Optional[str] = None

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def load_models(cls, model_paths: Dict[str, Path]) -> Dict[str, bool]:
        """
        Load all models from disk. A failure in one model does not stop the others.

        Returns:
            Dict indicating which models loaded successfully
        """
        logger.info("Starting model loading...")
        models: Dict[str, Any] = {}
        metadata: Dict[str, Optional[ModelMetadata]] = {}
        errors: Dict[str, str] = {}

        for name, path in model_paths.items():
            path = Path(path)
            if not path.exists():
                logger.warning(f"Model not found: {path}")
                errors[name] = "not found"
                continue
            try:
                models[name], metadata[name] = _load_one(name, path)
                version = metadata[name].model_version if metadata[name] else "unversioned"
                logger.info(f"{name} ({version}) loaded from {path}")
            except ModelValidationError as e:
                logger.error(f"Rejected {name}: {e}")
                errors[name] = "failed validation"
            except Exception as e:
                logger.error(f"Error loading {name}: {e}", exc_info=True)
                # Exposed via /api/health endpoints, so keep exception details server-side only
                errors[name] = "failed to load"

        with cls._lock:
            cls._models = models
            cls._metadata = metadata
            cls._errors = errors
            cls._loaded_at = datetime.now()
            cls._load_error = "Error loading models" if errors else None

        logger.info(f"Model loading completed: {len(models)}/{len(model_paths)} loaded.")
        return {name: name in models for name in model_paths}

    @classmethod
    def get_model(cls, model_name: str) -> Optional[Any]:
        """Get a loaded model by name."""
        with cls._lock:
            return cls._models.get(model_name)

    @classmethod
    def get_metadata(cls, model_name: str) -> Optional[ModelMetadata]:
        """Manifest for a loaded model, or None if it was loaded without one."""
        with cls._lock:
            return cls._metadata.get(model_name)

    @classmethod
    def get_feature_names(cls, model_name: str) -> Optional[List[str]]:
        """Ordered feature list the model expects, from its manifest or the model itself."""
        with cls._lock:
            meta = cls._metadata.get(model_name)
            model = cls._models.get(model_name)
        if meta is not None:
            return list(meta.feature_names)
        return _model_feature_names(model) if model is not None else None

    @classmethod
    def get_all_models(cls) -> Dict[str, Any]:
        """Get all loaded models."""
        with cls._lock:
            return dict(cls._models)

    @classmethod
    def is_model_loaded(cls, model_name: str) -> bool:
        """Check if a model is loaded."""
        with cls._lock:
            return cls._models.get(model_name) is not None

    @classmethod
    def get_status(cls) -> Dict[str, Any]:
        """Get status of all models."""
        with cls._lock:
            models = dict(cls._models)
            metadata = dict(cls._metadata)
            errors = dict(cls._errors)
            loaded_at = cls._loaded_at
            load_error = cls._load_error

        details: Dict[str, Any] = {
            name: {
                "loaded": True,
                "type": type(model).__name__,
                "metadata": metadata[name].to_dict() if metadata.get(name) else None,
            }
            for name, model in models.items()
        }
        for name, err in errors.items():
            details[name] = {"loaded": False, "type": None, "metadata": None, "error": err}

        return {
            "models_loaded": len(models),
            "model_names": list(models.keys()),
            "loaded_at": loaded_at.isoformat() if loaded_at else None,
            "load_error": load_error,
            "details": details,
        }

    @classmethod
    def clear(cls):
        """Clear all models from cache."""
        with cls._lock:
            cls._models = {}
            cls._metadata = {}
            cls._errors = {}
            cls._loaded_at = None
            cls._load_error = None
        logger.info("Model cache cleared")


def get_model_cache() -> ModelCache:
    """Dependency injection for ModelCache singleton."""
    return ModelCache()
