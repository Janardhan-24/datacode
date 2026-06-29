"""Central logging helper."""

from __future__ import annotations

import logging

from config import get_config


def get_logger(name: str) -> logging.Logger:
    config = get_config()
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    return logging.getLogger(name)
