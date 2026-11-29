"""
Shared pytest configuration.

Points the app's data directory at the small committed fixtures in
tests/fixtures/ so the suite doesn't depend on the (gitignored) processed
CSVs under data/processed/.
"""

from pathlib import Path

import pytest

from backend.app.config import settings

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def use_fixture_data(monkeypatch):
    """DataService reads settings.data_path / "processed" / <file>.csv."""
    monkeypatch.setattr(settings, "data_path", FIXTURES_DIR)
