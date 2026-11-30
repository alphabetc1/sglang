"""Process-to-readiness measurements for bench_engine_steps.py startup."""

import argparse
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen


def _request(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    with urlopen(
        Request(url, data=data, headers={"Content-Type": "application/json"}),
        timeout=120 if payload is not None else 2,
    ) as response:
        return response.read()


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--command-json", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--server-log", required=True)
    parser.add_argument("--base-url")
    parser.add_argument("--ready-file", action="append", default=[])
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--keep-running", action="store_true")
    parser.add_argument("--validation-json")
    args = parser.parse_args(argv)
    if bool(args.base_url) == bool(args.ready_file):
        parser.error("supply either --base-url or --ready-file")
    command = json.loads(Path(args.command_json).read_text())
    if not isinstance(command, list) or not all(isinstance(x, str) for x in command):
        parser.error("command JSON must contain an argv list")
    if args.base_url:
        try:
            _request(args.base_url + "/health")
        except Exception:
            pass
        else:
            parser.error("endpoint is already healthy before launch")
    if any(Path(path).exists() for path in args.ready_file):
        parser.error("readiness file already exists before launch")
    record = {
        "mode": "startup",
        "harness_base_revision": "543a2804d5c8f3167c8fd8bb5c3a3ef862c3774f",
        "harness_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path(__file__).with_name("bench_engine_steps.py"),
            )
        },
        "command": command,
        "argv": sys.argv,
        "server_log": args.server_log,
        "cwd": os.getcwd(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "ready_condition": args.ready_file or args.base_url + "/health",
        "clock": "time.monotonic",
        "started_at_unix": time.time(),
    }
    success = False

    def interrupted(signum, frame):
        raise InterruptedError(f"measurement interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with open(args.server_log, "w") as log:
        start = time.monotonic()
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        record["pid"] = process.pid
        try:
            while time.monotonic() - start < args.timeout:
                if process.poll() is not None:
                    raise RuntimeError(f"process exited with {process.returncode}")
                if args.ready_file:
                    ready = all(Path(path).exists() for path in args.ready_file)
                else:
                    try:
                        _request(args.base_url + "/health")
                        ready = True
                    except Exception:
                        ready = False
                if ready:
                    record["ready_seconds"] = time.monotonic() - start
                    break
                time.sleep(0.2)
            else:
                raise TimeoutError("startup readiness deadline exceeded")
            if args.validation_json:
                payloads = json.loads(Path(args.validation_json).read_text())
                record["validation_requests"] = payloads
                record["validation"] = [
                    json.loads(_request(args.base_url + "/generate", payload))
                    for payload in payloads
                ]
            success = True
        except Exception as error:
            record["error"] = str(error)
            raise
        finally:
            record["success"] = success
            Path(args.out).write_text(json.dumps(record, indent=2))
            if not (success and args.keep_running):
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=30)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
    print(json.dumps(record, indent=2))


def compare(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", nargs="+", required=True)
    parser.add_argument("--client", nargs="+", required=True)
    parser.add_argument("--daemon")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    def read(path):
        result = json.loads(Path(path).read_text())
        if not result["success"]:
            raise ValueError(f"Unsuccessful startup: {path}")
        log = Path(result.get("server_log", str(Path(path).with_suffix(".log"))))
        log_text = log.read_text(errors="replace")
        result["ipc_loads"] = log_text.count("Loaded model via IPC")
        phases = re.findall(
            r"Load weight end\. elapsed=([\d.]+) s, type=(\w+)",
            log_text,
        )
        result["weight_load_seconds"] = {}
        for seconds, model_type in phases:
            result["weight_load_seconds"].setdefault(model_type, []).append(
                float(seconds)
            )
        return result

    baseline = [read(path) for path in args.baseline]
    clients = [read(path) for path in args.client]
    if any(r["ipc_loads"] for r in baseline) or any(
        not r["ipc_loads"] for r in clients
    ):
        raise ValueError("Expected disk baselines and confirmed IPC client loads")
    baseline_median = statistics.median(r["ready_seconds"] for r in baseline)
    client_median = statistics.median(r["ready_seconds"] for r in clients)
    requests = baseline[-1]["validation_requests"]
    if any(r["validation_requests"] != requests for r in baseline + clients):
        raise ValueError("Validation workloads differ")
    reference = baseline[-1]["validation"]
    validation = []
    for run in clients:
        responses = run["validation"]
        if len(responses) != len(reference):
            raise ValueError("Validation response count differs")
        for expected, actual in zip(reference, responses):
            ref_probs = expected["meta_info"]["output_token_logprobs"]
            act_probs = actual["meta_info"]["output_token_logprobs"]
            same_tokens = [p[1] for p in ref_probs] == [p[1] for p in act_probs]
            validation.append(
                {
                    "text_equal": expected["text"] == actual["text"],
                    "token_ids_equal": same_tokens,
                    "max_logprob_abs_diff": (
                        max(
                            (abs(a[0] - b[0]) for a, b in zip(ref_probs, act_probs)),
                            default=0,
                        )
                        if same_tokens
                        else None
                    ),
                }
            )
    report = {
        "baseline_seconds": [r["ready_seconds"] for r in baseline],
        "client_seconds": [r["ready_seconds"] for r in clients],
        "speedup": baseline_median / client_median,
        "reduction_percent": 100 * (1 - client_median / baseline_median),
        "baseline_weight_load_seconds": [r["weight_load_seconds"] for r in baseline],
        "client_weight_load_seconds": [r["weight_load_seconds"] for r in clients],
        "validation": validation,
        "input_files": vars(args),
        "comparison_argv": sys.argv,
        "comparison_script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    }
    report["weight_load_by_model"] = {}
    for model_type in baseline[-1]["weight_load_seconds"]:
        disk = statistics.median(
            max(r["weight_load_seconds"][model_type]) for r in baseline
        )
        ipc = statistics.median(
            max(r["weight_load_seconds"][model_type]) for r in clients
        )
        report["weight_load_by_model"][model_type] = {
            "baseline_median_max_rank_seconds": disk,
            "client_median_max_rank_seconds": ipc,
            "speedup": disk / ipc,
        }
    if args.daemon:
        daemon = json.loads(Path(args.daemon).read_text())
        if not daemon["success"]:
            raise ValueError("Daemon startup failed")
        report["daemon_ready_seconds"] = daemon["ready_seconds"]
        first_launch = daemon["ready_seconds"] + client_median
        report["first_launch_phase_sum_estimate"] = {
            "seconds": first_launch,
            "speedup_vs_baseline": baseline_median / first_launch,
            "note": (
                "Sum of separately measured daemon and client phases; "
                "not a contiguous cold-boot measurement."
            ),
        }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
