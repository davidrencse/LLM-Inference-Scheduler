from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from scheduler.api.app import create_app
from scheduler.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(prog="scheduler")
    p.add_argument("config", type=Path)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--tls-cert")
    p.add_argument("--tls-key")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    uvicorn.run(
        create_app(load_config(a.config)),
        host=a.host,
        port=a.port,
        workers=1,
        ssl_certfile=a.tls_cert,
        ssl_keyfile=a.tls_key,
        access_log=False,
    )


if __name__ == "__main__":
    main()
