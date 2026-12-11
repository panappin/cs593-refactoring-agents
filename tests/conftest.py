import os
import tempfile
from pathlib import Path

import pytest


os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ.pop("OPENAI_API_KEY", None)
os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(Path(tempfile.gettempdir()) / "cs593-offline-tests-mini")


def pytest_addoption(parser):
    parser.addoption("--run-docker", action="store_true", help="Run Docker integration tests.")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-docker"):
        for item in items:
            if "docker" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="Pass --run-docker to enable."))
