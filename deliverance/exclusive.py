"""Stop only our benchmark if a foreign CUDA process appears during a run."""

import os
import signal
import subprocess
import sys
import time


def check(group):
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    for pid in pids.split():
        try:
            # torchrun can create a session per worker. Follow ancestry to the launcher.
            parent = int(pid)
            while parent > 1 and parent != group:
                with open(f"/proc/{parent}/stat") as f:
                    parent = int(f.read().rsplit(")", 1)[1].split()[1])
        except FileNotFoundError:
            continue
        if parent != group:
            raise RuntimeError(f"GPU already in use by PID {pid}. Discard this run.")


if __name__ == "__main__":
    check(None)
    proc = subprocess.Popen(sys.argv[1:], start_new_session=True)
    try:
        while proc.poll() is None:
            check(proc.pid)
            time.sleep(2)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait()
    sys.exit(proc.returncode)
