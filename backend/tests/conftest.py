import os
from pathlib import Path

import pytest

TEST_ROOT = Path("/tmp/neurotrace-tests")


@pytest.fixture(autouse=True)
def isolated_data_dir(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{data_dir / 'test.db'}")
    # Settings are imported by the app; point the live objects at the temp dir.
    from app import config
    from app import db

    config.settings.data_dir = data_dir
    config.settings.database_url = f"sqlite:///{data_dir / 'test.db'}"
    config.settings.graphsage_epochs = 8
    config.settings.llm_api_key = ""
    config.settings.llm_provider = "gemini"
    config.settings.llm_base_url = "https://generativelanguage.googleapis.com"
    config.settings.llm_model = "gemini-2.5-flash"
    from app.services import llm

    llm._status_cache["checked_at"] = 0.0
    llm._status_cache["payload"] = None
    db.settings.data_dir = data_dir
    db.engine.dispose()
    db.engine = db.create_engine(
        config.settings.database_url,
        connect_args={"check_same_thread": False},
    )
    db.SessionLocal.configure(bind=db.engine)
    db.Base.metadata.drop_all(bind=db.engine)
    db.init_db()
    yield data_dir
