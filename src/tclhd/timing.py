"""Paired timing of TrainCheck and LHD.

The plain run and the TrainCheck run of one seed start at the same moment,
so both see the same load on a shared machine. Two pairs run at once,
four processes of 1 thread. Needs work/invariants.json from tclhd.study.

    python -m tclhd.timing
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tclhd.plan import FRESH_SEEDS, RESULTS, ROOT, WORK, run_spec
from tclhd.score import write
from tclhd.study import INVARIANTS, VENV_BIN, _collect, call, finish, fresh_dir, log, write_spec

SEEDS = FRESH_SEEDS[:4]
TIMING = WORK / "timing"


def pair(seed: int) -> dict:
    run = run_spec("fresh", "none", seed)
    base = TIMING / run["run_id"]
    if (base / "done.json").exists():
        return json.loads((base / "done.json").read_text())
    fresh_dir(base)
    plain, tc = base / "plain", base / "tc"
    plain.mkdir()
    tc.mkdir()
    spec = write_spec(run, plain)
    log(f"begin pair {run['run_id']}")
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_plain = ex.submit(call, [sys.executable, str(ROOT / "train.py")], plain, "train",
                            {"TCLHD_SPEC": str(spec)})
        f_tc = ex.submit(_collect, run, tc, INVARIANTS)
        plain_s, collect_s = f_plain.result(), f_tc.result()
    check_s = call([str(VENV_BIN / "traincheck-check"), "-f", str(tc / "trace"), "-i", str(INVARIANTS),
                    "-o", str(tc / "check"), "--no-html-report"], tc, "check")
    meta_p = json.loads((plain / "out" / "history.json").read_text())["metadata"]
    meta_t = json.loads((tc / "out" / "history.json").read_text())["metadata"]
    failed = (tc / "check" / "trace" / "failed.log")
    info = {"run_id": run["run_id"], "seed": seed,
            "plain_wall_seconds": plain_s, "tc_collect_wall_seconds": collect_s,
            "tc_check_wall_seconds": check_s,
            "collect_overhead_seconds": collect_s - plain_s,
            "plain_train_seconds": meta_p["total_seconds"], "tc_train_seconds": meta_t["total_seconds"],
            "lhd_seconds_plain": meta_p["lhd_seconds"], "lhd_seconds_tc": meta_t["lhd_seconds"],
            "tc_failed_invariants": sum(1 for line in failed.read_text().splitlines() if line.startswith("{"))
            if failed.exists() else 0}
    finish(base, info)
    log(f"end pair {run['run_id']}")
    return info


def main() -> None:
    if not INVARIANTS.exists():
        raise SystemExit("work/invariants.json missing, run tclhd.study first")
    with ThreadPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(pair, SEEDS))
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float):
                r[k] = round(v, 2)
    write(Path(RESULTS) / "timing.csv", rows)


if __name__ == "__main__":
    main()
