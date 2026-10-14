"""Logging for the service processes (run.py and the subprocesses it starts).

The scripts narrate one line per step; the `epf` library only warns, so its
progress detail costs nothing unless EPF_LOG_LEVEL=DEBUG. Records go to stdout:
Railway files every stderr line as an error. On Railway each record is one JSON
line, which it parses into a level an alert can filter on.
"""

from __future__ import annotations

import json
import logging
import os
import sys

FORMAT, DATEFMT = "%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"
RAILWAY_LEVELS = {"WARNING": "warn", "CRITICAL": "error"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        msg = f"{record.name}: {record.getMessage()}"
        if record.exc_info:
            msg += "\n" + self.formatException(record.exc_info)
        level = RAILWAY_LEVELS.get(record.levelname, record.levelname.lower())
        return json.dumps({"level": level, "message": msg})


def setup_logging(level: str | None = None) -> None:
    level = (level or os.environ.get("EPF_LOG_LEVEL") or "INFO").upper()
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)   # a page that turns `epf` up for its own live view must not echo here
    handler.setFormatter(JsonFormatter() if os.environ.get("RAILWAY_ENVIRONMENT_ID")
                         else logging.Formatter(FORMAT, DATEFMT))
    logging.basicConfig(level=level, handlers=[handler], force=True)
    logging.captureWarnings(True)
    logging.getLogger("epf").setLevel(level if level == "DEBUG" else "WARNING")
