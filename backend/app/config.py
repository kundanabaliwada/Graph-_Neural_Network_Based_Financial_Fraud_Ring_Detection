from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]


def env_file_candidates() -> tuple[Path, ...]:
    """Absolute .env locations, independent of the process working directory."""
    candidates = (
        ROOT / ".env",
        HERE.parents[1] / ".env",
        Path.cwd() / ".env",
        Path.cwd().parent / ".env",
    )
    found: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        found.append(resolved)
    return tuple(found)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=env_file_candidates(),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "NeuroTrace"
    database_url: str = f"sqlite:///{ROOT / 'data' / 'neurotrace.db'}"
    data_dir: Path = ROOT / "data"
    cors_origins: str = "http://127.0.0.1:43127,http://localhost:43127"
    max_upload_bytes: int = 5 * 1024 * 1024
    max_upload_rows: int = 50_000
    default_seed: int = 42
    graphsage_epochs: int = 60
    graphsage_hidden: int = 32
    model_version: str = "graphsage-v2"
    baseline_version: str = "random-forest-v2"
    hold_threshold: float = 0.40
    auth_required: bool = False
    auth_secret: str = ""
    admin_password: str = ""
    investigator_password: str = ""
    viewer_password: str = ""
    llm_provider: str = "gemini"
    llm_api_key: str = ""
    llm_base_url: str = "https://generativelanguage.googleapis.com"
    llm_model: str = "gemini-2.5-flash"
    llm_timeout_seconds: float = 20

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def llm_key_configured(self) -> bool:
        return bool(self.llm_api_key.strip())


settings = Settings()
