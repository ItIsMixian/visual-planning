#!/usr/bin/env python3
"""Resumable process queue with logs, markers and resource sampling."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from paths import LOG_ROOT, ensure_dir, sha256, write_json


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_queue(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resource_snapshot() -> dict:
    mem = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        key, value = line.split(":", 1)
        mem[key] = int(value.strip().split()[0])
    load = Path("/proc/loadavg").read_text(encoding="utf-8").strip().split()
    disk = os.statvfs(str(LOG_ROOT))
    return {
        "timestamp_utc": utc_now(),
        "load_1m": float(load[0]),
        "load_5m": float(load[1]),
        "load_15m": float(load[2]),
        "mem_available_kib": mem.get("MemAvailable"),
        "swap_free_kib": mem.get("SwapFree"),
        "disk_free_bytes": disk.f_bavail * disk.f_frsize,
    }


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", required=True)
    args = parser.parse_args()
    queue_path = Path(args.queue).resolve()
    queue = read_queue(queue_path)
    run_id = queue["run_id"]
    state_dir = ensure_dir(LOG_ROOT / run_id)
    resources_path = state_dir / "resources.jsonl"
    status_path = state_dir / "queue_status.json"
    write_json(
        state_dir / "queue_receipt.json",
        {
            "queue": str(queue_path),
            "queue_sha256": sha256(queue_path),
            "started_utc": utc_now(),
            "pid": os.getpid(),
        },
    )
    status = {"status": "running", "started_utc": utc_now(), "stages": {}}
    write_json(status_path, status)
    resource_stop = False
    for stage in queue["stages"]:
        name = stage["name"]
        marker = Path(stage["completion_marker"])
        if marker.exists():
            status["stages"][name] = {
                "status": "skipped_completed",
                "marker": str(marker),
            }
            write_json(status_path, status)
            continue
        stdout_path = state_dir / f"{name}.stdout.log"
        stderr_path = state_dir / f"{name}.stderr.log"
        command = stage["command"]
        started = time.time()
        status["stages"][name] = {
            "status": "running",
            "command": command,
            "started_utc": utc_now(),
        }
        write_json(status_path, status)
        append_jsonl(
            resources_path,
            {"stage": name, "event": "start", **resource_snapshot()},
        )
        with stdout_path.open("a", encoding="utf-8") as stdout, stderr_path.open(
            "a", encoding="utf-8"
        ) as stderr:
            process = subprocess.Popen(
                command,
                shell=True,
                executable="/bin/bash",
                cwd=queue["workdir"],
                stdout=stdout,
                stderr=stderr,
                env={**os.environ, **stage.get("env", {})},
            )
            while process.poll() is None:
                append_jsonl(
                    resources_path,
                    {
                        "stage": name,
                        "event": "sample",
                        "pid": process.pid,
                        **resource_snapshot(),
                    },
                )
                time.sleep(float(queue.get("resource_interval_s", 10)))
        returncode = int(process.returncode)
        append_jsonl(
            resources_path,
            {
                "stage": name,
                "event": "end",
                "returncode": returncode,
                **resource_snapshot(),
            },
        )
        if returncode != 0:
            status["status"] = "failed"
            status["stages"][name] = {
                "status": "failed",
                "returncode": returncode,
                "elapsed_s": time.time() - started,
                "stdout": str(stdout_path),
                "stderr": str(stderr_path),
            }
            status["ended_utc"] = utc_now()
            write_json(status_path, status)
            return returncode
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps(
                {
                    "stage": name,
                    "completed_utc": utc_now(),
                    "elapsed_s": time.time() - started,
                    "stdout": str(stdout_path),
                    "stderr": str(stderr_path),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        status["stages"][name] = {
            "status": "completed",
            "returncode": 0,
            "elapsed_s": time.time() - started,
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
            "marker": str(marker),
        }
        write_json(status_path, status)
    status["status"] = "completed"
    status["ended_utc"] = utc_now()
    write_json(status_path, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
