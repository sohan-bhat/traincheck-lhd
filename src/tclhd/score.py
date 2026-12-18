"""Scores LHD and TrainCheck on the finished runs and writes results/*.csv.

    python -m tclhd.score

LHD follows lhd/results/METHODS.md sections 5 and 10. The healthy band
comes from the calibration runs only, margin 0.5, floor 0.05, patience 3,
replayed with lhd.replay. Caught means the alarm came at or after the bug.

TrainCheck alarms are the invariants in failed.log of traincheck-check.
The alarm step of one invariant is the training step of the latest trace
record in its violation, the record whose time is the detection time.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from lhd.baseline import SIGNALS, SIGNALS_V2, healthy_band
from lhd.detector import band_position, signal_margin
from lhd.replay import replay

from tclhd.plan import BUGS, RESULTS, SETTINGS, WORK, all_runs

ORDER_RELATIONS = ("FunctionLeadRelation", "FunctionCoverRelation")
DETECTORS = ("lhd", "lhd5", "traincheck", "traincheck_no_order")
SPE = SETTINGS["steps_per_epoch"]


def run_dir(run: dict, mode: str) -> Path:
    return WORK / "runs" / run["run_id"] / mode


def load_out(run: dict, mode: str) -> tuple[dict, list[dict]]:
    out = run_dir(run, mode) / "out"
    data = json.loads((out / "history.json").read_text())
    with open(out / "steps.csv") as f:
        steps = [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(f)]
    return data, steps


def done_info(run: dict, mode: str) -> dict:
    return json.loads((run_dir(run, mode) / "done.json").read_text())


def _num(v: str):
    if v == "":
        return None
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() and "." not in v and "e" not in v else f


def step_of_tc(steps: list[dict]):
    """Map a TrainCheck meta_vars.step to this script's step.

    TrainCheck counts its own steps, one per batch and one per epoch loop
    pass. A record carries the TrainCheck step current when it was made,
    so it belongs to the latest batch whose TrainCheck step is at or below it.
    """
    pairs = sorted((int(r["tc_step"]), int(r["step"])) for r in steps)

    def f(tc: int) -> int:
        best = 0
        for t, s in pairs:
            if t <= tc:
                best = s
            else:
                break
        return best
    return f


def epoch_of_step(step: int) -> int:
    """Epoch of a step, 0 for records made before the first batch."""
    return math.ceil(step / SPE)


def last_step_of_epoch(epoch: int, total: int) -> int:
    return min(epoch * SPE, total)


def canon(obj, key: str | None = None):
    """Same invariant, same text, whatever order its value sets were written in.

    Only lists under the key "values" are sets in TrainCheck's invariant
    format, so only those are sorted.
    """
    if isinstance(obj, dict):
        return {k: canon(v, k) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        items = [canon(v) for v in obj]
        if key == "values":
            return sorted(items, key=lambda v: json.dumps(v, sort_keys=True))
        return items
    return obj


def inv_key(inv: dict) -> str:
    return hashlib.sha1(json.dumps(canon(inv), sort_keys=True).encode()).hexdigest()[:12]


def read_results(path: Path) -> list[dict]:
    """traincheck.checker.parse_checker_results, one JSON object per result."""
    if not path.exists() or path.stat().st_size == 0:
        return []
    results, current = [], ""
    for line in path.read_text().splitlines(keepends=True):
        if line.startswith("{") and current:
            results.append(json.loads(current))
            current = ""
        current += line
    if current.strip():
        results.append(json.loads(current))
    return results


def invariant_table() -> dict[str, dict]:
    table = {}
    with open(WORK / "invariants.json") as f:
        for i, line in enumerate(f):
            inv = json.loads(line)
            key = inv_key(inv)
            if key in table:
                raise ValueError(f"two invariants share one key, lines {table[key]['inv']} and {i}")
            table[key] = {"inv": i, "relation": inv["relation"],
                                   "text": inv.get("text_description", "")}
    return table


def check_dir(run: dict) -> Path:
    """traincheck-check writes its logs under the name of the trace folder."""
    return run_dir(run, "tc") / "check" / "trace"


def calls_by_function(run: dict) -> dict[str, list[tuple[int, int]]]:
    """(time, TrainCheck step) of every traced call, per function, in time order."""
    calls: dict[str, list[tuple[int, int]]] = {}
    for path in sorted((run_dir(run, "tc") / "trace").glob("trace_API_*.log")):
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("type") != "function_call (pre)":
                    continue
                calls.setdefault(rec["function"], []).append((rec["time"], rec["meta_vars"]["step"]))
    for v in calls.values():
        v.sort()
    return calls


def evidence_tc_step(res: dict, last: dict, reported: int, calls, run: dict) -> int:
    """The TrainCheck step at which the checker had the evidence for a violation.

    For every relation but one, the record TrainCheck reports is the call
    that broke the rule, so its step is the evidence step. FunctionLeadRelation
    reports the earlier call of A that was not followed by B, which can only be
    known at the next call of A, so the next traced call of the same function
    is the evidence step, or the last traced step if no call follows.
    """
    if res["invariant"]["relation"] != "FunctionLeadRelation":
        return reported
    if calls[0] is None:
        calls[0] = calls_by_function(run)
    later = [st for t, st in calls[0].get(last["function"], []) if t > last["time"]]
    if later:
        return later[0]
    return max(st for v in calls[0].values() for _, st in v)


def tc_violations(run: dict, steps: list[dict], table: dict) -> list[dict]:
    to_step = step_of_tc(steps)
    calls = [None]
    rows = []
    for res in read_results(check_dir(run) / "failed.log"):
        records = res["trace"]
        last = max(records, key=lambda r: r["time"])
        tc = last.get("meta_vars.step")
        tc = int(tc) if tc is not None and not (isinstance(tc, float) and math.isnan(tc)) else 0
        key = inv_key(res["invariant"])
        if key not in table:
            raise KeyError(f"violated invariant not found in invariants.json, {run['run_id']}")
        ev = evidence_tc_step(res, last, tc, calls, run)
        rows.append({"inv": table[key]["inv"], "relation": res["invariant"]["relation"],
                     "tc_step_reported": tc, "tc_step": ev, "step": to_step(ev),
                     "step_reported": to_step(tc), "stage": last.get("meta_vars.stage"),
                     "function": last.get("function")})
    return rows


def tc_status_counts(run: dict) -> dict:
    return {name: len(read_results(check_dir(run) / f"{name}.log"))
            for name in ("failed", "passed", "not_triggered")}


def first_out_of_band(history: list[dict], band: dict, from_step: int, total: int):
    """First epoch end at or after from_step where any watched signal is out of
    the widened band, before patience is applied. Returns its step or None."""
    for e in history:
        step = last_step_of_epoch(e["epoch"], total)
        if step < from_step:
            continue
        for layer, layer_band in band.items():
            for sig in layer_band:
                lo = float(layer_band[sig]["low"][e["epoch"] - 1])
                hi = float(layer_band[sig]["high"][e["epoch"] - 1])
                pos = band_position(e["layers"][layer][sig], lo, hi,
                                    signal_margin(sig, SETTINGS["lhd_margin"]), SETTINGS["lhd_floor"])
                if pos != "inside":
                    return step
    return None


def lhd_alarm(history: list[dict], band: dict) -> dict | None:
    return replay(history, band, SETTINGS["lhd_margin"], SETTINGS["lhd_floor"], SETTINGS["lhd_patience"])


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    runs = all_runs()
    cal = [r for r in runs if r["role"] == "cal"]
    targets = [r for r in runs if r["role"] != "cal"]
    cal_hist = [load_out(r, "tc")[0]["history"] for r in cal]
    bands = {"lhd": healthy_band(cal_hist, SIGNALS), "lhd5": healthy_band(cal_hist, SIGNALS_V2)}
    table = invariant_table()

    loaded = {r["run_id"]: {m: load_out(r, m) for m in ("tc", "plain")} for r in runs}
    twin_acc = {r["seed"]: loaded[r["run_id"]]["tc"][0]["history"][-1]["val_accuracy"]
                for r in targets if r["role"] == "fresh"}

    violations = {r["run_id"]: tc_violations(r, loaded[r["run_id"]]["tc"][1], table) for r in targets}
    fresh_ids = [r["run_id"] for r in targets if r["role"] == "fresh"]
    inv_in_fresh = {}
    for rid in fresh_ids:
        for inv in {v["inv"] for v in violations[rid]}:
            inv_in_fresh[inv] = inv_in_fresh.get(inv, 0) + 1

    run_rows, viol_rows, step_rows, epoch_rows, signal_rows, ident_rows = [], [], [], [], [], []
    for r in runs:
        rid = r["run_id"]
        data, steps = loaded[rid]["tc"]
        pdata, psteps = loaded[rid]["plain"]
        hist, total = data["history"], data["metadata"]["steps"]
        bug_step = r["bug_step"]
        healthy_until = bug_step if bug_step else total + 1

        ident_rows.append(identity_row(r, data, pdata, steps, psteps))
        for e in hist:
            epoch_rows.append({"run_id": rid, "role": r["role"], "bug": r["bug"], "seed": r["seed"],
                               "epoch": e["epoch"], "last_step": last_step_of_epoch(e["epoch"], total),
                               "train_acc": e["train_accuracy"], "val_acc": e["val_accuracy"],
                               "train_loss": e["train_loss"], "val_loss": e["val_loss"]})
            for layer, sigs in e["layers"].items():
                for sig in SIGNALS_V2:
                    lo = float(bands["lhd5"][layer][sig]["low"][e["epoch"] - 1])
                    hi = float(bands["lhd5"][layer][sig]["high"][e["epoch"] - 1])
                    pos = band_position(sigs[sig], lo, hi, signal_margin(sig, SETTINGS["lhd_margin"]),
                                        SETTINGS["lhd_floor"])
                    signal_rows.append({"run_id": rid, "role": r["role"], "bug": r["bug"], "seed": r["seed"],
                                        "epoch": e["epoch"], "layer": layer, "signal": sig,
                                        "value": sigs[sig], "band_low": lo, "band_high": hi,
                                        "position": pos})
        if r["role"] == "cal":
            continue

        info_tc, info_plain = done_info(r, "tc"), done_info(r, "plain")
        tc_cost = info_tc["collect_wall_seconds"] - info_plain["train_wall_seconds"] + info_tc["check_wall_seconds"]
        lhd_cost = pdata["metadata"]["lhd_seconds"]
        final_acc = hist[-1]["val_accuracy"]
        base = {"run_id": rid, "role": r["role"], "bug": r["bug"], "layer": r["layer"] or "",
                "seed": r["seed"], "bug_step": bug_step or "", "steps": total,
                "final_val_acc": final_acc, "twin_val_acc": twin_acc[r["seed"]],
                "acc_cost": twin_acc[r["seed"]] - final_acc}

        lhd_alarm_step = {}
        for det in ("lhd", "lhd5"):
            alarm = lhd_alarm(hist, bands[det])
            out_step = first_out_of_band(hist, bands[det], bug_step or 0, total)
            row = dict(base, detector=det, overhead_seconds=lhd_cost,
                       first_out_of_band_step=out_step if out_step is not None else "")
            if alarm is None:
                row.update(fired=0, first_alarm_step="", first_alarm_epoch="", alarms=0,
                           false_alarms_healthy=0, caught=0 if bug_step else "", delay_steps="",
                           what="", bug_only_alarms="", bug_only_delay_steps="")
                lhd_alarm_step[det] = None
            else:
                step = last_step_of_epoch(alarm["epoch"], total)
                pre = step < healthy_until
                row.update(fired=1, first_alarm_step=step, first_alarm_epoch=alarm["epoch"], alarms=1,
                           false_alarms_healthy=int(pre),
                           caught=("" if not bug_step else int(not pre)),
                           delay_steps=(step - bug_step if bug_step and not pre else ""),
                           what=f"{alarm['layer']}|{'+'.join(alarm['signals'])}|{alarm['cause']}",
                           bug_only_alarms="", bug_only_delay_steps="")
                lhd_alarm_step[det] = step
            run_rows.append(row)

        tc_alarm_steps = {}
        for det in ("traincheck", "traincheck_no_order"):
            vs = [v for v in violations[rid] if det == "traincheck" or v["relation"] not in ORDER_RELATIONS]
            vs.sort(key=lambda v: (v["step"], v["tc_step"]))
            pre = [v for v in vs if v["step"] < healthy_until]
            post = [v for v in vs if v["step"] >= healthy_until]
            first = vs[0] if vs else None
            first_post = post[0] if post else None
            only = [v for v in post if inv_in_fresh.get(v["inv"], 0) == 0]
            row = dict(base, detector=det, overhead_seconds=tc_cost, first_out_of_band_step="",
                       fired=int(bool(vs)),
                       first_alarm_step=first["step"] if first else "",
                       first_alarm_epoch=epoch_of_step(first["step"]) if first else "",
                       alarms=len(vs), false_alarms_healthy=len(pre),
                       caught=("" if not bug_step else int(bool(post))),
                       delay_steps=(first_post["step"] - bug_step if bug_step and first_post else ""),
                       what=(f"{first_post['relation']}|inv{first_post['inv']}" if first_post else ""),
                       bug_only_alarms=len(only),
                       bug_only_delay_steps=(only[0]["step"] - bug_step if bug_step and only else ""))
            run_rows.append(row)
            tc_alarm_steps[det] = sorted(v["step"] for v in vs)

        for v in violations[rid]:
            viol_rows.append({"run_id": rid, "role": r["role"], "bug": r["bug"], "seed": r["seed"],
                              "inv": v["inv"], "relation": v["relation"], "step": v["step"],
                              "epoch": epoch_of_step(v["step"]),
                              "step_reported": v["step_reported"], "tc_step": v["tc_step"],
                              "tc_step_reported": v["tc_step_reported"], "stage": v["stage"],
                              "function": v["function"],
                              "healthy_part": int(v["step"] < healthy_until),
                              "fresh_runs_violated": inv_in_fresh.get(v["inv"], 0),
                              "text": table_text(table, v["inv"])})

        t_plain = {int(p["step"]): p["t"] for p in psteps}
        for s in steps:
            st = int(s["step"])
            step_rows.append({"run_id": rid, "role": r["role"], "bug": r["bug"], "seed": r["seed"],
                              "step": st, "epoch": int(s["epoch"]), "loss": s["loss"], "acc": s["acc"],
                              "lr": s["lr"], "t_tc": s["t"], "t_plain": t_plain.get(st),
                              "bug_on": int(bool(bug_step) and st >= bug_step),
                              "lhd_alarm": int(lhd_alarm_step["lhd"] is not None and st >= lhd_alarm_step["lhd"]),
                              "lhd5_alarm": int(lhd_alarm_step["lhd5"] is not None and st >= lhd_alarm_step["lhd5"]),
                              "tc_alarms": sum(1 for a in tc_alarm_steps["traincheck"] if a <= st),
                              "tc_no_order_alarms": sum(1 for a in tc_alarm_steps["traincheck_no_order"] if a <= st)})

    write(RESULTS / "runs.csv", run_rows)
    write(RESULTS / "summary.csv", summary(run_rows))
    write(RESULTS / "tc_violations.csv", viol_rows)
    write(RESULTS / "steps.csv", step_rows)
    write(RESULTS / "epochs.csv", epoch_rows)
    write(RESULTS / "lhd_signals.csv", signal_rows)
    write(RESULTS / "identity.csv", ident_rows)
    write(RESULTS / "tc_coverage.csv", coverage_rows(targets))
    write(RESULTS / "costs.csv", cost_rows(runs))
    write(RESULTS / "settings.csv", settings_rows())


def table_text(table: dict, inv: int) -> str:
    for v in table.values():
        if v["inv"] == inv:
            return v["text"]
    return ""


def _gap(x: float, y: float) -> float:
    """Absolute difference, 0 when both are nan, infinite when only one is."""
    if math.isnan(x) or math.isnan(y):
        return 0.0 if math.isnan(x) and math.isnan(y) else math.inf
    return abs(x - y)


def identity_row(r: dict, data: dict, pdata: dict, steps: list[dict], psteps: list[dict]) -> dict:
    """Is the run under TrainCheck the same run as the plain one."""
    diff = 0.0
    for a, b in zip(data["history"], pdata["history"]):
        for layer in a["layers"]:
            for sig in SIGNALS_V2:
                diff = max(diff, _gap(a["layers"][layer][sig], b["layers"][layer][sig]))
    loss_diff = max((_gap(a["loss"], b["loss"]) for a, b in zip(steps, psteps)), default=0.0)
    return {"run_id": r["run_id"], "epochs": len(data["history"]), "steps": len(steps),
            "steps_plain": len(psteps),
            "max_abs_signal_diff": diff, "max_abs_loss_diff": loss_diff,
            "val_acc_tc": data["history"][-1]["val_accuracy"],
            "val_acc_plain": pdata["history"][-1]["val_accuracy"],
            "traincheck_tc": int(data["metadata"]["traincheck"]),
            "traincheck_plain": int(pdata["metadata"]["traincheck"]),
            "bug_on_tc": int(data["metadata"]["bug_on"]), "bug_on_plain": int(pdata["metadata"]["bug_on"])}


def coverage_rows(targets: list[dict]) -> list[dict]:
    rows = []
    for r in targets:
        c = tc_status_counts(r)
        rows.append({"run_id": r["run_id"], "bug": r["bug"], "seed": r["seed"],
                     "invariants_failed": c["failed"], "invariants_passed": c["passed"],
                     "invariants_not_triggered": c["not_triggered"]})
    return rows


def cost_rows(runs: list[dict]) -> list[dict]:
    rows = []
    for r in runs:
        tc, plain = done_info(r, "tc"), done_info(r, "plain")
        pdata = json.loads((run_dir(r, "plain") / "out" / "history.json").read_text())
        rows.append({"run_id": r["run_id"], "role": r["role"],
                     "tc_mode": "reference" if r["role"] == "cal" else "check",
                     "plain_wall_seconds": plain["train_wall_seconds"],
                     "tc_collect_wall_seconds": tc["collect_wall_seconds"],
                     "tc_check_wall_seconds": tc.get("check_wall_seconds", ""),
                     "lhd_seconds": pdata["metadata"]["lhd_seconds"],
                     "trace_mb": round(sum(p.stat().st_size for p in (run_dir(r, "tc") / "trace").glob("trace_*")) / 1e6, 2)})
    infer = json.loads((WORK / "infer" / "done.json").read_text())
    rows.append({"run_id": "infer", "role": "", "tc_mode": "infer", "plain_wall_seconds": "",
                 "tc_collect_wall_seconds": "", "tc_check_wall_seconds": infer["infer_wall_seconds"],
                 "lhd_seconds": "", "trace_mb": ""})
    return rows


def summary(run_rows: list[dict]) -> list[dict]:
    out = []
    for det in DETECTORS:
        rows = [r for r in run_rows if r["detector"] == det]
        fresh = [r for r in rows if r["role"] == "fresh"]
        for bug in ("none",) + BUGS:
            group = [r for r in rows if r["bug"] == bug]
            if not group:
                continue
            delays = sorted(r["delay_steps"] for r in group if r["delay_steps"] != "")
            out.append({"detector": det, "bug": bug, "runs": len(group),
                        "fired": sum(r["fired"] for r in group),
                        "caught": "" if bug == "none" else sum(r["caught"] for r in group),
                        "delay_steps_min": delays[0] if delays else "",
                        "delay_steps_median": delays[len(delays) // 2] if delays else "",
                        "delay_steps_max": delays[-1] if delays else "",
                        "runs_with_false_alarm": sum(1 for r in group if r["false_alarms_healthy"]),
                        "false_alarms_healthy": sum(r["false_alarms_healthy"] for r in group),
                        "healthy_runs_fired": sum(r["fired"] for r in fresh),
                        "healthy_runs": len(fresh),
                        "overhead_seconds_mean": round(sum(r["overhead_seconds"] for r in group) / len(group), 1)})
    return out


def settings_rows() -> list[dict]:
    from tclhd.plan import BUG_SEEDS, CAL_SEEDS, FRESH_SEEDS
    rows = [{"key": k, "value": v} for k, v in SETTINGS.items()]
    rows += [{"key": "cal_seeds", "value": " ".join(map(str, CAL_SEEDS))},
             {"key": "fresh_seeds", "value": " ".join(map(str, FRESH_SEEDS))},
             {"key": "bug_seeds", "value": " ".join(map(str, BUG_SEEDS))},
             {"key": "bugs", "value": " ".join(BUGS)}]
    env = json.loads((RESULTS / "env.json").read_text()) if (RESULTS / "env.json").exists() else {}
    rows += [{"key": k, "value": v} for k, v in env.items()]
    return rows


def write(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0])
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


if __name__ == "__main__":
    main()
