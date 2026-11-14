import json
from pathlib import Path

import osmnx as ox
import pytest

ROOT = Path(__file__).resolve().parents[1]
ROAD = ROOT / "data" / "road"


@pytest.fixture(scope="session")
def original():
    # Missing real artifacts must fail; tests never substitute a synthetic graph.
    return ox.load_graphml(ROAD / "manhattan.graphml")


@pytest.fixture(scope="session")
def working():
    return ox.load_graphml(ROAD / "manhattan_working.graphml")


@pytest.fixture(scope="session")
def metadata():
    return json.loads((ROAD / "metadata.json").read_text(encoding="utf-8"))
