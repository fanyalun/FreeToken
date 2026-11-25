"""Run and resume a fixed Pre-Verify policy matrix against one workload."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POLICY_OPTIONS = {
    "fixed_topk": {"top_h": "--top-h"},
    "modes": {"modes_calibration": "--modes-calibration"},
    "moe_spec": {"moe_spec_budget": "--moe-spec-budget"},
    "cache_prior": {
        "cache_prior_strength": "--cache-prior-strength",
        "cache_prior_protected": "--cache-prior-protected",
        "cache_prior_calibration": "--cache-prior-calibration",
    },
}
ASSETS = ("modes_calibration", "cache_prior_calibration")


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def prepare_cases(plan):
    cases = load(plan)["cases"]
    if not cases:
        raise ValueError("The matrix plan must contain at least one case")
    resolved = {}
    for record in cases:
        name = record["id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or name in resolved:
            raise ValueError(f"Invalid or duplicate matrix case ID: {name!r}")
        policy = record["policy"]
        options = POLICY_OPTIONS.get(policy)
        extra = set(record) - {"id", "policy", *(options or {})}
        valid_extra = not extra or (policy == "moe_spec" and extra == {"moe_spec_keep_hits"}
                                   and type(record["moe_spec_keep_hits"]) is bool)
        if options is None or not valid_extra or not options.keys() <= record.keys():
            raise ValueError(f"Invalid options for matrix case {name!r}: {record}")
        kwargs = {key: record[key] for key in options}
        if extra:
            kwargs["moe_spec_keep_hits"] = record["moe_spec_keep_hits"]
        for key in kwargs.keys() & ASSETS:
            kwargs[key] = str((plan.parent / kwargs[key]).resolve())
        resolved[name] = dict(policy=policy, **kwargs)
    return resolved


def select_gpu(selector):
    identity = subprocess.check_output(
        ["nvidia-smi", "-i", selector, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
        timeout=15,
    ).split()
    if len(identity) != 1 or not identity[0].startswith("GPU-"):
        raise ValueError(f"Select a single GPU, got {identity!r}")
    return identity[0]


def running_gpu_pids(uuid):
    return subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
        timeout=15,
    ).split()


def gpu_process_conflicts(pid, lease):
    process = Path("/proc") / pid
    try:
        variables = (process / "environ").read_bytes().split(b"\0")
        if f"FREETOKEN_PREVERIFY_MATRIX_LEASE={lease}".encode() in variables:
            return False
        # NVML can still list a departing CUDA process after Linux clears its environment.
        state = (process / "stat").read_text().rpartition(") ")[2].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    except OSError:
        return True
    return state not in ("X", "Z")


def run_case(command, env, log, gpu, lease):
    with log.open("w") as stream, subprocess.Popen(
        command, stdout=stream, stderr=subprocess.STDOUT, env=env,
    ) as process:
        try:
            while True:
                try:
                    return process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    foreign = [pid for pid in running_gpu_pids(gpu) if gpu_process_conflicts(pid, lease)]
                    if foreign:
                        raise RuntimeError(f"Other compute processes appeared on {gpu}: {', '.join(foreign)}")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=90)


def run_cases(args, gpu, cases, identity):
    status_path = args.out / "status.json"
    if status_path.exists():
        status = load(status_path)
        if status["identity"] != identity:
            raise ValueError("Cannot resume a matrix with different parameters or inputs")
    else:
        status = dict(identity=identity, cases={})
    completed = status["cases"]
    common = [
        sys.executable, "-u", str(HERE / "run_case.py"), "--model", str(args.model),
        "--workload", str(args.workload), "--prefetch-profile", str(args.prefetch_profile),
    ]
    if args.output_limit is not None:
        common += ["--output-limit", str(args.output_limit)]
    if args.request_limit is not None:
        common += ["--request-limit", str(args.request_limit)]
    lease = uuid.uuid4().hex
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(ROOT / "python"),
               FREETOKEN_PREVERIFY_MATRIX_LEASE=lease)

    for name, case in cases.items():
        old = completed.get(name, {})
        if old.get("status") == "complete" and Path(old["summary"]).is_file():
            continue
        deadline = time.monotonic() + 30
        while pids := running_gpu_pids(gpu):
            if time.monotonic() >= deadline:
                raise RuntimeError(f"GPU {gpu} has active compute processes: {', '.join(pids)}")
            time.sleep(1)
        attempt = old.get("attempt", 0) + 1
        directory = args.out / f"{name}_attempt{attempt}"
        options = POLICY_OPTIONS[case["policy"]]
        command = [*common, "--out", str(directory), "--policy", case["policy"]]
        for key, flag in options.items():
            command += [flag, str(case[key])]
        if case.get("moe_spec_keep_hits", False):
            command.append("--moe-spec-keep-hits")
        if args.cpu_affinity:
            command = ["taskset", "-c", args.cpu_affinity, *command]
        log = directory.with_suffix(".log")
        entry = dict(status="running", attempt=attempt, case=case, log=str(log), command=command)
        completed[name] = entry
        save(status_path, status)
        print(f"{name}: started attempt {attempt}", flush=True)
        try:
            returncode = run_case(command, env, log, gpu, lease)
        except BaseException:
            entry["status"] = "interrupted"
            save(status_path, status)
            raise
        summary = directory / "summary.json"
        if returncode or not summary.is_file():
            entry.update(status="failed", returncode=returncode)
            save(status_path, status)
            raise RuntimeError(f"{name} did not complete, see {log}")
        entry.update(status="complete", summary=str(summary))
        save(status_path, status)
        print(f"{name}: complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "workload", "prefetch-profile", "plan", "out"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).expanduser().resolve(), required=True)
    parser.add_argument("--gpu", default="0", help="nvidia-smi GPU index or UUID")
    parser.add_argument("--output-limit", type=int, help="Override the manifest output cap for a pilot")
    parser.add_argument("--request-limit", type=int, help="Run the first N requests for a pilot")
    parser.add_argument("--cpu-affinity", help="CPU list passed to taskset")
    args = parser.parse_args()
    cases = prepare_cases(args.plan)
    gpu = select_gpu(args.gpu)
    assets = {case[key] for case in cases.values() for key in case.keys() & ASSETS}
    identities = (args.workload, args.prefetch_profile, args.plan, args.model / "config.json",
                  args.model / "model.safetensors.index.json", *sorted(map(Path, assets)))
    identity = dict(gpu=gpu, model=str(args.model), output_limit=args.output_limit,
                    request_limit=args.request_limit, cpu_affinity=args.cpu_affinity,
                    file_sha256={str(path): digest(path) for path in identities})
    args.out.mkdir(parents=True, exist_ok=True)
    lock = Path("/tmp") / f"freetoken-preverify-{gpu}.lock"
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_cases(args, gpu, cases, identity)


if __name__ == "__main__":
    main()
