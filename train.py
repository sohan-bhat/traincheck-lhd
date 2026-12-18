"""One SignNet run on GTSRB with LHD recording and one planted bug.

Run it plain, or under traincheck-collect, which instruments this file.
The run is described by the JSON file named in TCLHD_SPEC.
Written in the layout of TrainCheck's docs/assets/code/mnist.py,
train and test functions with stage annotations, so TrainCheck finds
the training loop the same way it does there.
"""

import json
import os
import sys
import time

import torch
import torch.nn.functional as F

from lhd.recorder import Recorder
from lhd.torch_adapter import TorchAdapter
from tclhd import data as gtsrb
from tclhd.bugs import Bug, lr_at_epoch, make_sgd, set_lr
from tclhd.signnet import SignNet

TC = "traincheck" in sys.modules
if TC:
    from traincheck import annotate_stage
    from traincheck.instrumentor import META_VARS
else:
    META_VARS = {}

    def annotate_stage(name):
        return None


class Clock:
    def __init__(self):
        self.start = time.perf_counter()
        self.lhd = 0.0

    def now(self):
        return time.perf_counter() - self.start


def train(spec, task, model, optimizer, bug, recorder, clock, generator, epoch, step, rows):
    annotate_stage("training")
    model.train()
    tick = time.perf_counter()
    recorder.start_epoch()
    clock.lhd += time.perf_counter() - tick
    correct = total = 0
    loss_sum = 0.0
    for data, target in task.batches(generator, spec["batch_size"]):
        step += 1
        optimizer = bug.maybe_plant(step, optimizer, make_sgd)
        if not bug.skip_zero_grad():
            optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        tick = time.perf_counter()
        recorder.after_batch()
        clock.lhd += time.perf_counter() - tick
        optimizer.step()
        bug.after_optimizer_step()
        hits = int((output.detach().argmax(-1) == target).sum())
        correct += hits
        total += len(target)
        loss_sum += float(loss) * len(target)
        rows.append((step, epoch, float(loss), hits / len(target),
                     optimizer.param_groups[0]["lr"], META_VARS.get("step", ""), clock.now()))
    return optimizer, step, correct / total, loss_sum / total


def test(task, model, recorder, clock, epoch, epoch_start, train_acc, train_loss):
    annotate_stage("testing")
    val_acc, val_loss = gtsrb.evaluate(model, task.val_x, task.val_y)
    seconds = time.perf_counter() - epoch_start
    tick = time.perf_counter()
    entry = recorder.end_epoch(epoch, train_acc, val_acc, seconds)
    clock.lhd += time.perf_counter() - tick
    entry["train_loss"] = train_loss
    entry["val_loss"] = val_loss
    print(f"epoch {epoch} train_acc {train_acc:.4f} val_acc {val_acc:.4f} val_loss {val_loss:.4f}", flush=True)


def main():
    annotate_stage("init")
    spec = json.load(open(os.environ["TCLHD_SPEC"]))
    torch.set_num_threads(spec["threads"])
    clock = Clock()
    task = gtsrb.load()
    torch.manual_seed(spec["seed"])
    model = SignNet()
    optimizer = make_sgd(model.parameters(), spec["lr"])
    adapter = TorchAdapter(model, model.lhd_layers())
    recorder = Recorder(adapter, task.probe)
    bug = Bug(spec["bug"], spec["layer"], spec["bug_step"], spec["fraction"], spec["seed"], model, adapter)
    generator = torch.Generator().manual_seed(spec["seed"])
    rows = []
    step = 0
    for epoch in range(1, spec["epochs"] + 1):
        set_lr(optimizer, lr_at_epoch(spec["lr"], spec["gamma"], epoch))
        epoch_start = time.perf_counter()
        optimizer, step, train_acc, train_loss = train(
            spec, task, model, optimizer, bug, recorder, clock, generator, epoch, step, rows)
        test(task, model, recorder, clock, epoch, epoch_start, train_acc, train_loss)

    out = spec["out"]
    os.makedirs(out, exist_ok=True)
    metadata = {**spec, "traincheck": TC, "killed_units": bug.units, "bug_on": bug.on,
                "total_seconds": clock.now(), "lhd_seconds": clock.lhd,
                "torch": torch.__version__, "steps": step}
    recorder.save(os.path.join(out, "history.tmp"), metadata)
    with open(os.path.join(out, "steps.tmp"), "w") as f:
        f.write("step,epoch,loss,acc,lr,tc_step,t\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    os.replace(os.path.join(out, "steps.tmp"), os.path.join(out, "steps.csv"))
    os.replace(os.path.join(out, "history.tmp"), os.path.join(out, "history.json"))


if __name__ == "__main__":
    main()
