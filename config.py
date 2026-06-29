"""Environment-driven application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    app_name: str = "AutoML Data Science Copilot"
    max_upload_mb: int = int(os.getenv("AUTOML_MAX_UPLOAD_MB", "100"))
    random_state: int = int(os.getenv("AUTOML_RANDOM_STATE", "42"))
    model_artifact_dir: str = os.getenv("AUTOML_ARTIFACT_DIR", "artifacts")
    log_level: str = os.getenv("AUTOML_LOG_LEVEL", "INFO")


def get_config() -> AppConfig:
    return AppConfig()
