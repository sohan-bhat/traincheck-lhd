import torch
import torch.nn.functional as F

from lhd.torch_adapter import TorchAdapter
from tclhd.bugs import Bug, make_sgd
from tclhd.score import canon, epoch_of_step, last_step_of_epoch, step_of_tc
from tclhd.signnet import SignNet


def setup(kind, step=2):
    torch.manual_seed(0)
    model = SignNet()
    adapter = TorchAdapter(model, model.lhd_layers())
    opt = make_sgd(model.parameters(), 0.005)
    bug = Bug(kind, "conv2", step, 0.5, 0, model, adapter)
    return model, adapter, opt, bug


def train_steps(model, opt, bug, n, start=1):
    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 43, (8,))
    for step in range(start, start + n):
        opt = bug.maybe_plant(step, opt, make_sgd)
        if not bug.skip_zero_grad():
            opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
        bug.after_optimizer_step()
    return opt


def test_shapes_match_signnet():
    model = SignNet()
    assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 43)
    assert model.fc1.in_features == 2304
    assert sum(p.numel() for p in model.parameters()) == 896 + 18496 + 295040 + 5547


def test_frozen_layer_never_moves():
    model, _, opt, bug = setup("frozen")
    train_steps(model, opt, bug, 1)
    before = model.conv2.weight.detach().clone()
    other = model.fc1.weight.detach().clone()
    train_steps(model, opt, bug, 3, start=2)
    assert torch.equal(before, model.conv2.weight)
    assert not torch.equal(other, model.fc1.weight)


def test_dead_units_output_zero():
    model, _, opt, bug = setup("dead")
    train_steps(model, opt, bug, 4)
    assert len(bug.units) == 32
    out = {}
    model.act2.register_forward_hook(lambda m, i, o: out.setdefault("a", o))
    model(torch.randn(16, 3, 32, 32))
    assert (out["a"][:, bug.units] == 0).all()


def test_no_zero_grad_accumulates():
    model, _, opt, bug = setup("no_zero_grad")
    train_steps(model, opt, bug, 1)
    g1 = model.fc2.bias.grad.clone()
    train_steps(model, opt, bug, 1, start=2)
    assert bug.on and not torch.equal(g1, model.fc2.bias.grad)
    assert model.fc2.bias.grad.norm() > 0


def test_opt_missing_layer():
    model, _, opt, bug = setup("opt_missing_layer")
    opt = train_steps(model, opt, bug, 1)
    before = model.conv2.weight.detach().clone()
    opt = train_steps(model, opt, bug, 3, start=2)
    ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert id(model.conv2.weight) not in ids and id(model.fc1.weight) in ids
    assert torch.equal(before, model.conv2.weight)
    assert model.conv2.weight.grad is not None


def test_requires_grad_off():
    model, _, opt, bug = setup("requires_grad_off")
    train_steps(model, opt, bug, 3)
    assert model.conv2.weight.grad is None
    assert not model.conv2.weight.requires_grad


def test_step_mapping():
    rows = [{"step": s, "tc_step": s + 1 + (s - 1) // 3} for s in range(1, 10)]
    f = step_of_tc(rows)
    assert f(0) == 0 and f(2) == 1 and f(4) == 3 and f(5) == 3 and f(6) == 4


def test_epoch_helpers():
    assert epoch_of_step(0) == 0 and epoch_of_step(1) == 1 and epoch_of_step(417) == 1 and epoch_of_step(418) == 2
    assert last_step_of_epoch(2, 3336) == 834


def test_canon_ignores_set_order():
    a = {"x": [{"values": ["init", "testing"]}], "n": 1}
    b = {"n": 1, "x": [{"values": ["testing", "init"]}]}
    assert canon(a) == canon(b)
    assert canon({"values": [1, 2]}) == canon({"values": [2, 1]})
    assert canon({"shape": [1, 2]}) != canon({"shape": [2, 1]})
