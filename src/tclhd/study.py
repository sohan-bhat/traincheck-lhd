"""Runs the whole study. Resumable, finished tasks are skipped.

    python -m tclhd.study            every task
    python -m tclhd.study --dry      list tasks and their state

Tasks
  ref    calibration run under traincheck-collect, full collection
  infer  traincheck-infer on every ref trace
  check  target run under traincheck-collect with the invariants,
         then traincheck-check offline
  plain  the same run with no TrainCheck, for timing and identity

Every task runs as its own subprocess with 1 thread, at most
SETTINGS["workers"] at once.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from tclhd.plan import ROOT, SETTINGS, WORK, all_runs

VENV_BIN = Path(sys.executable).parent
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                               "POLARS_MAX_THREADS", "NUMBA_NUM_THREADS")}
INVARIANTS = WORK / "invariants.json"


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def env() -> dict:
    e = dict(os.environ)
    e.update(THREAD_ENV)
    e["PATH"] = f"{VENV_BIN}:{e.get('PATH', '')}"
    return e


def run_dir(run: dict, mode: str) -> Path:
    return WORK / "runs" / run["run_id"] / mode


def done(path: Path) -> bool:
    return (path / "done.json").exists()


def finish(path: Path, info: dict) -> None:
    tmp = path / "done.tmp"
    tmp.write_text(json.dumps(info, indent=1))
    tmp.replace(path / "done.json")


def fresh_dir(path: Path) -> None:
    """Start a task from nothing, so a half finished attempt never mixes in."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def write_spec(run: dict, path: Path) -> Path:
    spec = dict(run, out=str(path / "out"))
    spec_path = path / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=1))
    return spec_path


def call(cmd: list[str], path: Path, name: str, extra_env: dict | None = None) -> float:
    e = env()
    if extra_env:
        e.update(extra_env)
    start = time.perf_counter()
    with open(path / f"{name}.log", "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=e, cwd=path)
    seconds = time.perf_counter() - start
    if proc.returncode != 0:
        raise RuntimeError(f"{name} exit {proc.returncode}, see {path / (name + '.log')}")
    return seconds


def task_plain(run: dict) -> None:
    path = run_dir(run, "plain")
    fresh_dir(path)
    spec = write_spec(run, path)
    seconds = call([sys.executable, str(ROOT / "train.py")], path, "train", {"TCLHD_SPEC": str(spec)})
    finish(path, {"train_wall_seconds": seconds})


def _collect(run: dict, path: Path, invariants: Path | None) -> float:
    """traincheck-collect on a private copy of train.py, since the tool writes
    its instrumented copy beside the script it is given."""
    shutil.copy(ROOT / "train.py", path / "train.py")
    spec = write_spec(run, path)
    cmd = [str(VENV_BIN / "traincheck-collect"), "--pyscript", str(path / "train.py"),
           "--models-to-track", "model", "--model-tracker-style", SETTINGS["tc_model_tracker"],
           "--output-dir", str(path / "trace")]
    if invariants is None:
        cmd += ["--sampling-interval", str(SETTINGS["tc_ref_sampling_interval"]),
                "--warm-up-steps", str(SETTINGS["tc_ref_warm_up_steps"])]
    else:
        cmd += ["--invariants", str(invariants),
                "--sampling-interval", str(SETTINGS["tc_check_sampling_interval"]),
                "--warm-up-steps", str(SETTINGS["tc_check_warm_up_steps"])]
    return call(cmd, path, "collect", {"TCLHD_SPEC": str(path / "spec.json")})


def task_ref(run: dict) -> None:
    path = run_dir(run, "tc")
    fresh_dir(path)
    seconds = _collect(run, path, None)
    finish(path, {"collect_wall_seconds": seconds})


def task_infer(ref_runs: list[dict]) -> None:
    path = WORK / "infer"
    fresh_dir(path)
    folders = [str(run_dir(r, "tc") / "trace") for r in ref_runs]
    out = path / "invariants.json"
    seconds = call([str(VENV_BIN / "traincheck-infer"), "-f", *folders, "-o", str(out)], path, "infer")
    shutil.copy(out, INVARIANTS)
    finish(path, {"infer_wall_seconds": seconds, "traces": folders})


def task_check(run: dict) -> None:
    path = run_dir(run, "tc")
    fresh_dir(path)
    collect_seconds = _collect(run, path, INVARIANTS)
    check_seconds = call([str(VENV_BIN / "traincheck-check"), "-f", str(path / "trace"),
                          "-i", str(INVARIANTS), "-o", str(path / "check"), "--no-html-report"],
                         path, "check")
    finish(path, {"collect_wall_seconds": collect_seconds, "check_wall_seconds": check_seconds})


def tasks() -> list[tuple[str, str, object]]:
    """(name, kind, argument) in the order they should start."""
    runs = all_runs()
    refs = [r for r in runs if r["role"] == "cal"][:SETTINGS["tc_ref_runs"]]
    targets = [r for r in runs if r["role"] != "cal"]
    out = [(f"ref {r['run_id']}", "ref", r) for r in refs]
    out.append(("infer", "infer", refs))
    out += [(f"check {r['run_id']}", "check", r) for r in targets]
    out += [(f"plain {r['run_id']}", "plain", r) for r in runs]
    return out


def is_done(kind: str, arg) -> bool:
    if kind == "infer":
        return done(WORK / "infer")
    return done(run_dir(arg, "plain" if kind == "plain" else "tc"))


def ready(kind: str, arg) -> bool:
    if kind == "check":
        return done(WORK / "infer")
    if kind == "infer":
        refs = arg
        return all(done(run_dir(r, "tc")) for r in refs)
    return True


RUNNERS = {"ref": task_ref, "infer": task_infer, "check": task_check, "plain": task_plain}


def write_env() -> None:
    import platform

    import numpy
    import pandas
    import torch

    def git_head(path: Path) -> str:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip()

    def lhd_commit() -> str:
        import importlib.metadata as md
        url = json.loads(md.distribution("lhd").read_text("direct_url.json"))
        return url["url"] + "@" + url["vcs_info"]["commit_id"]

    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    info = {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__,
            "pandas": pandas.__version__, "traincheck_commit": git_head(ROOT / "third_party" / "TrainCheck"),
            "lhd_commit": lhd_commit(), "cpu": cpu,
            "os": "macOS " + subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip()}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "env.json").write_text(json.dumps(info, indent=1) + "\n")


def current_workers(default: int) -> int:
    """work/workers, if present, sets how many tasks may run at once, read every 30 s."""
    path = WORK / "workers"
    try:
        return int(path.read_text().strip())
    except (FileNotFoundError, ValueError):
        return default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--workers", type=int, default=SETTINGS["workers"])
    parser.add_argument("--only", default=None, help="run only tasks whose name contains this")
    args = parser.parse_args()

    pending = [t for t in tasks() if not is_done(t[1], t[2])]
    if args.only:
        pending = [t for t in pending if args.only in t[0]]
    if args.dry:
        for name, kind, arg in tasks():
            print(name, "done" if is_done(kind, arg) else "pending")
        return

    write_env()
    log(f"start, {len(pending)} tasks pending, {args.workers} workers")
    failed = set()
    running = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        while pending or running:
            workers = current_workers(args.workers)
            for t in list(pending):
                if len(running) >= workers:
                    break
                name, kind, arg = t
                if kind == "check" and not ready(kind, arg):
                    continue
                if kind == "infer" and not ready(kind, arg):
                    continue
                pending.remove(t)
                log(f"begin {name}")
                running[pool.submit(RUNNERS[kind], arg)] = (name, time.perf_counter())
            if not running:
                if pending and workers == 0:
                    time.sleep(30)
                    continue
                log("nothing can start, stopping")
                break
            finished, _ = wait(list(running), timeout=30, return_when=FIRST_COMPLETED)
            for fut in finished:
                name, start = running.pop(fut)
                try:
                    fut.result()
                    log(f"end {name} {time.perf_counter() - start:.0f}s")
                except Exception:
                    failed.add(name)
                    log(f"FAIL {name}\n{traceback.format_exc()}")
                    if name == "infer" or name.startswith("ref"):
                        pending = [t for t in pending if t[1] not in ("infer", "check")]
    log(f"stop, {len(failed)} failed {sorted(failed)}")


if __name__ == "__main__":
    main()
