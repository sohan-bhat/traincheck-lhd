"""Every run in the study and every fixed setting."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work"
RESULTS = ROOT / "results"

SETTINGS = {
    "epochs": 8,
    "batch_size": 64,
    "lr": 0.005,
    "gamma": 0.95,
    "optimizer": "SGD",
    "init_std": 0.1,
    "threads": 1,
    "workers": 4,
    "train_images": 26640,
    "val_images": 4000,
    "probe_images": 256,
    "steps_per_epoch": 417,
    "bug_epoch": 3,
    "bug_step": 835,
    "bug_layer": "conv2",
    "dead_fraction": 0.5,
    "lhd_margin": 0.5,
    "lhd_floor": 0.05,
    "lhd_patience": 3,
    "tc_ref_sampling_interval": 100,
    "tc_ref_warm_up_steps": 10,
    "tc_check_sampling_interval": 10,
    "tc_check_warm_up_steps": 10,
    "tc_model_tracker": "subclass",
    "tc_ref_runs": 10,
}

CAL_SEEDS = tuple(range(0, 10))
FRESH_SEEDS = tuple(range(1000, 1010))
BUG_SEEDS = (1000, 1001, 1002)
BUGS = ("frozen", "dead", "no_zero_grad", "opt_missing_layer", "requires_grad_off")


def run_spec(role: str, bug: str, seed: int) -> dict:
    layer_bug = bug in ("frozen", "dead", "opt_missing_layer", "requires_grad_off")
    return {
        "run_id": f"{role}-{bug}-s{seed}",
        "role": role,
        "seed": seed,
        "bug": bug,
        "layer": SETTINGS["bug_layer"] if layer_bug else None,
        "bug_step": SETTINGS["bug_step"] if bug != "none" else None,
        "fraction": SETTINGS["dead_fraction"],
        "epochs": SETTINGS["epochs"],
        "batch_size": SETTINGS["batch_size"],
        "lr": SETTINGS["lr"],
        "gamma": SETTINGS["gamma"],
        "threads": SETTINGS["threads"],
    }


def all_runs() -> list[dict]:
    runs = [run_spec("cal", "none", s) for s in CAL_SEEDS]
    runs += [run_spec("fresh", "none", s) for s in FRESH_SEEDS]
    runs += [run_spec("bug", b, s) for b in BUGS for s in BUG_SEEDS]
    return runs
