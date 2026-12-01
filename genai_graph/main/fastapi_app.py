"""
Entry point for the REST API

"""

import sys
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from loguru import logger
from rich import print  # noqa: F401

for _path in [Path.cwd(), Path.cwd().parent, Path.cwd().parent / "python"]:
    if str(_path) not in sys.path:
        sys.path.append(str(_path))

load_dotenv(verbose=True)
app = FastAPI()

@app.get("/echo/{message}")
def read_root(message:str):
    logger.info("received /echo/{}", message)
    return {"msg": message}
