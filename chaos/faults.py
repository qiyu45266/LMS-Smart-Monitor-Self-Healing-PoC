"""
Seeded fault injection for the LMS PoC.

Implementation rule: no external binaries required inside the target
containers. We use shell primitives (dd, /dev/urandom, Python one-liners)
that ship with Debian-slim / Bitnami images. This keeps the harness
reproducible.

Each injector writes a manifest line to results/raw/fault_log.jsonl so
the labeller has exact ground truth.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import subprocess
import time

FAULT_LOG = pathlib.Path(__file__).resolve().parents[1] / "results" / "raw" / "fault_log.jsonl"
FAULT_LOG.parent.mkdir(parents=True, exist_ok=True)


def _now_iso() -> str:
    return dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"


def _record(event: dict) -> None:
    with FAULT_LOG.open("a") as f:
        f.write(json.dumps(event) + "\n")


def _docker_exec_detached(container: str, cmd: str) -> None:
    subprocess.run(
        ["docker", "exec", "-d", container, "bash", "-lc", cmd],
        check=True,
    )


def _kill_in_container(container: str, pattern: str) -> None:
    subprocess.run(
        ["docker", "exec", container, "bash", "-lc", f"pkill -f '{pattern}' || true"],
        check=False,
    )


# ---------------------------------------------------------------------------
# Fault injectors
# ---------------------------------------------------------------------------


def cpu_spike(duration: int = 120, container: str = "lms_moodle") -> None:
    """Saturate CPU by forking N busy-loops in Python (no apt deps)."""
    start = _now_iso()
    cmd = (
        "for i in 1 2 3 4; do "
        "  python3 -c 'while True: pass' & "
        "done; "
        f"sleep {duration}; "
        "pkill -f 'while True: pass' || true"
    )
    _docker_exec_detached(container, cmd)
    _record({"fault": "cpu", "container": container, "start": start, "duration": duration})
    print(f"[fault] cpu_spike on {container} for {duration}s (start={start})")
    time.sleep(duration + 2)
    _kill_in_container(container, "while True: pass")
    _record({"fault": "cpu", "container": container, "end": _now_iso()})


def mem_pressure(duration: int = 120, container: str = "lms_moodle", mb: int = 800) -> None:
    """Allocate `mb` MB of RAM inside the target container."""
    start = _now_iso()
    cmd = (
        f"python3 -c \"import time; "
        f"buf = bytearray({mb} * 1024 * 1024); "
        f"time.sleep({duration})\" &"
    )
    _docker_exec_detached(container, cmd)
    _record({"fault": "mem", "container": container, "start": start, "duration": duration, "mb": mb})
    print(f"[fault] mem_pressure {mb} MB on {container} for {duration}s (start={start})")
    time.sleep(duration + 2)
    _kill_in_container(container, "bytearray")
    _record({"fault": "mem", "container": container, "end": _now_iso()})


def disk_io(duration: int = 120, container: str = "lms_moodle") -> None:
    """Saturate disk I/O via dd loops."""
    start = _now_iso()
    cmd = (
        "( while true; do "
        "    dd if=/dev/urandom of=/tmp/lms_chaos bs=1M count=64 conv=fdatasync; "
        "    rm -f /tmp/lms_chaos; "
        f"  done ) & echo $! > /tmp/lms_chaos.pid; sleep {duration}; "
        "kill $(cat /tmp/lms_chaos.pid) 2>/dev/null || true; "
        "rm -f /tmp/lms_chaos /tmp/lms_chaos.pid"
    )
    _docker_exec_detached(container, cmd)
    _record({"fault": "io", "container": container, "start": start, "duration": duration})
    print(f"[fault] disk_io on {container} for {duration}s (start={start})")
    time.sleep(duration + 2)
    _record({"fault": "io", "container": container, "end": _now_iso()})


FAULTS = {"cpu": cpu_spike, "mem": mem_pressure, "io": disk_io}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="LMS fault injector")
    ap.add_argument("name", choices=list(FAULTS.keys()), help="fault class")
    ap.add_argument("--duration", type=int, default=120, help="seconds")
    ap.add_argument("--container", default="lms_moodle")
    args = ap.parse_args()
    FAULTS[args.name](duration=args.duration, container=args.container)


if __name__ == "__main__":
    main()
