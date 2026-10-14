"""Service logging: stdout, one JSON line per record on Railway, the library only warns."""

import json
import logging

from epf.logs import setup_logging


def test_railway_gets_json_on_stdout_and_the_library_only_warns(capsys, monkeypatch):
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_ID", "x")
    monkeypatch.delenv("EPF_LOG_LEVEL", raising=False)
    setup_logging()
    try:
        logging.getLogger("imbalance_update").info("Quarter ok")
        logging.getLogger("epf.data.energinet").debug("progress")
        logging.getLogger("epf.data.energinet").info("detail")
        logging.getLogger("epf.data.energinet").warning("chunk failed")
        out, err = capsys.readouterr()
    finally:
        logging.getLogger("epf").setLevel(logging.NOTSET)
        logging.basicConfig(force=True)
    assert err == ""
    assert [json.loads(line) for line in out.splitlines()] == [
        {"level": "info", "message": "imbalance_update: Quarter ok"},
        {"level": "warn", "message": "epf.data.energinet: chunk failed"},
    ]
