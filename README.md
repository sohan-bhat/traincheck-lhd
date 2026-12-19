# traincheck-lhd

TrainCheck and LHD on the same buggy PyTorch SignNet runs on GTSRB.

## Install

    git clone https://github.com/sohan-bhat/lhd ../lhd
    git clone https://github.com/OrderLab/TrainCheck third_party/TrainCheck
    git -C third_party/TrainCheck checkout 270dff12741262ac95c0abfa527c2f9a22b214d9
    uv venv -p 3.10 .venv
    uv pip install -p .venv/bin/python -r requirements.txt
    uv pip install -p .venv/bin/python -e .
    PYTHONPATH=../lhd/src .venv/bin/python -c "from experiments.data import load_task; load_task('gtsrb', 64)"

## Commands

    .venv/bin/python -m pytest -q
    mkdir -p logs
    nohup .venv/bin/python -m tclhd.study > logs/study.log 2>&1 &
    .venv/bin/python -m tclhd.study --dry
    echo 4 > work/workers
    .venv/bin/python -m tclhd.score
    nohup .venv/bin/python -m tclhd.timing > logs/timing.log 2>&1 &

Built by [Sohan Bhat](https://sohanbhat.me/).
