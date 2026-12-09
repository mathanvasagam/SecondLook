"""T55: LlamaServer.stop() returns only when no process of the group is left."""
import os
import subprocess
import time

import pytest

from secondlook.config import VlmCfg
from secondlook.vlm.launcher import LlamaServer

# A shell that spawns a child which needs about a second to die after SIGTERM, while the shell itself dies at once.
SCRIPT = "(trap 'sleep 1; exit 0' TERM; while :; do sleep 0.1; done) & echo $!; wait"


def test_stop_waits_for_the_whole_group():
    srv = LlamaServer(VlmCfg(), log_path=None)
    srv.proc = subprocess.Popen(["sh", "-c", SCRIPT], stdout=subprocess.PIPE, start_new_session=True)
    pgid = srv.proc.pid
    child = int(srv.proc.stdout.readline())
    time.sleep(0.3)
    os.kill(child, 0)                          # the child is running
    t0 = time.monotonic()
    srv.stop()
    took = time.monotonic() - t0
    srv.proc.stdout.close() if srv.proc else None
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)                     # nobody is left in the group
    assert took >= 0.5                         # it did wait for the slow child
    assert srv.proc is None
    srv.stop()                                 # a second stop is harmless
