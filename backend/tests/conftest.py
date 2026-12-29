import os

import pytest

from claimgraph.db import fetch_one


@pytest.fixture(scope="session", autouse=True)
def require_seeded_db() -> None:
    os.environ.setdefault(
        "CLAIMGRAPH_DATABASE_URL",
        "postgresql://claimgraph:claimgraph@127.0.0.1:5432/claimgraph",
    )
    row = fetch_one("SELECT COUNT(*) AS n FROM disputes")
    if not row or row["n"] == 0:
        pytest.fail("Database is empty. Run: PYTHONPATH=backend python -m claimgraph.bootstrap")
