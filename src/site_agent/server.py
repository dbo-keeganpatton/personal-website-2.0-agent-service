"""Process entry point: `uvicorn --factory site_agent.server:create_app_from_env`.

A factory (not a module-level `app`) so importing this module has no side effects: nothing is built, opened or validated
until the server actually starts, and a missing secret stops startup with a clear message.
"""

import json
import logging
import sys
import time

from fastapi import FastAPI

from site_agent.api import create_app, validate_for_serving
from site_agent.chat import build_service
from site_agent.config import get_settings


class JsonFormatter(logging.Formatter):
    """One JSON object per line: easy to read in `heroku logs` and to grep. Message text is never added to records."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)  # Heroku collects stdout
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)


def create_app_from_env() -> FastAPI:
    configure_logging()
    settings = get_settings()
    validate_for_serving(settings)
    return create_app(build_service(settings), settings, validate=False)
