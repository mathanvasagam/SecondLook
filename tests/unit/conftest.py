"""T221: `create_live_app` sets a short GIL switch interval for the whole process; a test must not leave it behind (it made the timing of
unrelated tests, e.g. test_memory's batching, differ from a run on its own)."""
import sys

import pytest


@pytest.fixture(autouse=True)
def _keep_the_switch_interval():
    old = sys.getswitchinterval()
    yield
    sys.setswitchinterval(old)
