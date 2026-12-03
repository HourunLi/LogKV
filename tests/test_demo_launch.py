"""Exercise actual launch/selection code without starting GPUs or installing packages."""
import ast
import __future__
from copy import deepcopy
import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_low_memory_adam_updates_without_foreach_even_after_resume(monkeypatch, resume, dtype):
    import torch

    torch.manual_seed(7)
    params = [torch.nn.Parameter(torch.randn(shape, dtype=getattr(torch, dtype))) for shape in ((4, 3), (3,))]
    reference_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
    optimizer = torch.optim.AdamW([{"params": [params[0]]}, {"params": [params[1]], "weight_decay": 0.}],
                                 lr=0.01, betas=(0.9, 0.95), foreach=True)
    reference = torch.optim.AdamW(
        [{"params": [reference_params[0]]}, {"params": [reference_params[1]], "weight_decay": 0.}],
        lr=0.01, betas=(0.9, 0.95), foreach=True,
    )
    if resume:
        for p, ref in zip(params, reference_params):
            ref.grad = torch.ones_like(ref)
        reference.step()
        for p, ref in zip(params, reference_params):
            p.data.copy_(ref.data)
        optimizer.load_state_dict(deepcopy(reference.state_dict()))

    tree = ast.parse((ROOT / "demo.py").read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    policy = next(node for node in main.body if isinstance(node, ast.If)
                  and isinstance(node.test, ast.Name) and node.test.id == "fsdp_low_memory")
    exec(compile(ast.Module(body=[policy], type_ignores=[]), "demo.py", "exec"),
         dict(fsdp_low_memory=True, optimizer=optimizer, fabric=SimpleNamespace(print=lambda *args: None)))
    for p, ref in zip(params, reference_params):
        p.grad = torch.randn_like(p)
        ref.grad = p.grad.clone()
    reference.step()
    foreach = Mock(side_effect=AssertionError("low-memory AdamW must not allocate a foreach sqrt tensor list"))
    monkeypatch.setattr(torch, "_foreach_sqrt", foreach)
    optimizer.step()
    foreach.assert_not_called()
    for p, ref in zip(params, reference_params):
        torch.testing.assert_close(p, ref)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(optimizer.state[p][key], reference.state[ref][key])


@pytest.mark.parametrize('strategy', ['fsdp', 'model_parallel', 'single'])
@pytest.mark.parametrize('wrapped', [False, True])
def test_checkpoint_loader_accepts_training_state(tmp_path, strategy, wrapped):
    import torch

    tree = ast.parse((ROOT / 'litgpt/utils.py').read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'load_checkpoint')
    fsdp, model_parallel = type('FSDPStrategy', (), {}), type('ModelParallelStrategy', (), {})
    source = torch.nn.Linear(2, 1)
    target = torch.nn.Linear(2, 1)
    weights = source.state_dict()
    checkpoint = tmp_path / 'lit_model.pth'
    torch.save(dict(model=weights, optimizer={}, global_step=12, data_epoch=1) if wrapped else weights, checkpoint)

    def load(path, state, strict):
        state['model'].load_state_dict(torch.load(path)['model'], strict=strict)

    def load_raw(path, model, strict):
        model.load_state_dict(torch.load(path), strict=strict)

    fabric = SimpleNamespace(strategy={'fsdp': fsdp(), 'model_parallel': model_parallel(), 'single': None}[strategy],
                             device='cpu', load=Mock(side_effect=load), load_raw=Mock(side_effect=load_raw))
    scope = dict(FSDPStrategy=fsdp, ModelParallelStrategy=model_parallel, torch=torch, lazy_load=torch.load,
                 load_from_full_model_state_dict=lambda **kw: kw['model'].load_state_dict(kw['full_sd'], strict=kw['strict']))
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'litgpt/utils.py', 'exec',
                 flags=__future__.annotations.compiler_flag), scope)
    scope['load_checkpoint'](fabric, target, checkpoint)
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, weights[name])
    if strategy == 'fsdp':
        assert fabric.load.call_count == int(wrapped)
        assert fabric.load_raw.call_count == int(not wrapped)


def test_resave_tokenizer_from_latest_checkpoint(tmp_path):
    import glob
    import shutil

    base, latest = tmp_path / "base", tmp_path / "latest"
    base.mkdir()
    latest.mkdir()
    (base / "config.json").write_text("{}")
    (latest / "tokenizer.json").write_text("resumed tokenizer")
    tree = ast.parse((ROOT / "demo.py").read_text())
    node = next(n for n in tree.body if getattr(n, "name", "") == "_copy_tokenizer_and_configs")
    scope = dict(os=os, glob=glob, shutil=shutil, Path=Path)
    exec(compile(ast.Module([node], []), "demo.py", "exec"), scope)
    scope["_copy_tokenizer_and_configs"]([str(base), str(latest)], str(latest))
    assert (latest / "tokenizer.json").read_text() == "resumed tokenizer"
    assert (latest / "config.json").read_text() == "{}"


def test_semantic_fast_enables_auto_resume():
    config = yaml.safe_load((ROOT / 'exp/qwen1.7b-32k/arc_semantic_fast.yaml').read_text())
    assert config['auto_resume'] is True


@pytest.mark.parametrize('status,artifact,expected', [(17, False, 17), (17, True, 17), (0, False, 1), (0, True, 0)])
@pytest.mark.parametrize('smoke_memory_log', [False, True])
def test_majob_preserves_training_failure_before_output_check(tmp_path, status, artifact, expected, smoke_memory_log):
    source = (ROOT / 'majob.sh').read_text()
    stage = source[source.index('if checkpoint_exists "${SAVE_DIR}/lit_model.pth" && checkpoint_finished; then'):
                   source.index('BARRIER_DIR=')]
    shell = f'TEST_TRAIN_STATUS={status}\nSMOKE_MEMORY_LOG={str(smoke_memory_log).lower()}\n' + '''
CONFIG_FILE="config with spaces.yaml"
SAVE_DIR=$1
TEST_PYTHON=$2
NODE_RANK=0
NUM_NODES=1
GPUS_PER_NODE=8
MASTER_ADDR=localhost
TRAIN_MASTER_PORT=6000
SAVE_CKPT=true
ENABLE_TENSORBOARD=true
PYTHON_BIN=checked_python
checkpoint_exists() { [ -s "$1" ]; }
checkpoint_finished() { return 1; }
checkpoint_step_label() { echo pending; }
ensure_checkpoint_tokenizer() { return 0; }
check_tensorboard() { return 0; }
sleep() { :; }
checked_python() {
    if [ "$1" = -I ]; then
        [ "$PWD" = / ] || return 99
        "$TEST_PYTHON" "$@"
        return
    fi
    printf '<%s>\\n' "$@"
    if [ "$TEST_TRAIN_STATUS" -ne 0 ]; then
        mv litgpt "$SAVE_DIR/unavailable-litgpt"
    fi
    return "$TEST_TRAIN_STATUS"
}
'''
    checkout = tmp_path / 'checkout'
    (checkout / 'litgpt').mkdir(parents=True)
    (checkout / 'litgpt' / 'cgroup_memory.py').write_text('print("cgroup snapshot")')
    if artifact:
        (tmp_path / 'lit_model.pth').write_bytes(b'weights')
    result = subprocess.run(['bash', '-c', shell + stage + '\necho ENTERED_EVAL', 'bash', str(tmp_path), sys.executable],
                            cwd=checkout, text=True, capture_output=True)
    assert result.returncode == expected, result.stdout + result.stderr
    assert '<-m>\n<torch.distributed.run>' in result.stdout
    assert '<config with spaces.yaml>' in result.stdout
    assert ('Host memory before torchrun' in result.stdout) == smoke_memory_log
    assert ('Host memory after torchrun failure' in result.stdout) == (smoke_memory_log and status != 0)
    assert result.stdout.count('cgroup snapshot') == (1 + bool(status) if smoke_memory_log else 0)
    assert ('ENTERED_EVAL' in result.stdout) == (expected == 0)
    if status:
        assert '训练失败' in result.stdout and '训练进程返回成功' not in result.stdout


def test_tensorboard_disabled_does_not_construct_logger():
    source = (ROOT / 'demo.py').read_text()
    block = textwrap.dedent(source[source.index('    print(f"Training Python:'):source.index('    # 2. Fabric setup')])
    logger = Mock(side_effect=ModuleNotFoundError('neither tensorboard nor tensorboardx is available'))
    scope = dict(sys=sys, TensorBoardLogger=logger, enable_tensorboard=False, tensorboard_root='/tmp/unused',
                 expid='test', arch_name='Qwen/test', print=lambda *args: None)
    exec(block, scope)
    assert scope['loggers'] == []
    logger.assert_not_called()
    scope['enable_tensorboard'] = True
    with pytest.raises(ModuleNotFoundError, match=re.escape(sys.executable)):
        exec(block, scope)


@pytest.mark.parametrize('auto,resume,output,selected', [
    (False, False, False, 'base'), (False, False, True, 'base'),
    (True, False, False, 'base'), (True, False, True, 'output'),
    (True, True, True, 'resume'), (False, True, False, 'resume'),
])
def test_training_checkpoint_source_is_not_implicit_save_path(tmp_path, auto, resume, output, selected):
    source = (ROOT / 'demo.py').read_text()
    tree = ast.parse(source)
    helpers = {'_normal_path', '_checkpoint_exists', '_read_checkpoint_metadata', '_checkpoint_is_ready',
               '_checkpoint_step', '_checkpoint_sort_key', '_latest_training_checkpoint'}
    module = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in helpers],
                        type_ignores=[])
    paths = {name: tmp_path / name for name in ('base', 'resume', 'output')}
    for name, path in paths.items():
        path.mkdir()
        if name != 'output' or output:
            (path / 'lit_model.pth').write_bytes(b'weights')
    scope = dict(Path=Path, os=os, yaml=yaml, re=re, _CHECKPOINT_META_FILENAME='checkpoint_meta.yaml',
                 _STEP_CHECKPOINT_RE=re.compile(r'^step[_-](\d+)(?:_v\d+)?$'),
                 arch_name='Qwen/Qwen3-1.7B-Base', ckpt_dir=str(paths['base']),
                 resume_dir=str(paths['resume']) if resume else None, auto_resume=auto,
                 save_path=str(paths['output']), fabric=SimpleNamespace(print=lambda *args: None))
    exec(compile(module, 'demo.py', 'exec', flags=__future__.annotations.compiler_flag), scope)
    start = source.index('    checkpoint_dir = f"checkpoints/{arch_name}"')
    end = source.index('    with fabric.init_module(empty_init=True):', start)
    block = textwrap.dedent(source[start:end])
    exec(block, scope)
    assert scope['selected_ckpt_path'] == paths[selected] / 'lit_model.pth'
    # An explicit missing resume source is an input error; never use save_path
    # or silently initialize from base in its place.
    scope['resume_dir'] = str(tmp_path / 'missing-resume')
    with pytest.raises(FileNotFoundError, match='Training input checkpoint'):
        exec(block, scope)


@pytest.mark.parametrize('enabled,healthy,install_status,recheck_status', [
    ('false', False, 1, 1), ('true', True, 1, 1),
    ('true', False, 1, 1), ('true', False, 0, 1), ('true', False, 0, 0),
])
def test_tensorboard_preflight_installs_and_rechecks(enabled, healthy, install_status, recheck_status):
    source = (ROOT / 'majob.sh').read_text()
    start = source.index('    if [ "${ENABLE_TENSORBOARD}" == "true" ]; then')
    end = source.index('    "${PYTHON_BIN}" -m torch.distributed.run', start)
    shell = (f'ENABLE_TENSORBOARD={enabled}\nPROBE_STATUS={0 if healthy else 1}\n'
             f'INSTALL_STATUS={install_status}\nRECHECK_STATUS={recheck_status}\n') + '''
PYTHON_BIN=install_test
check_tensorboard() {
    if [ "$PROBE_STATUS" != 0 ]; then echo ORIGINAL_BACKEND_ERROR >&2; fi
    return "$PROBE_STATUS"
}
install_test() {
    echo "INSTALL_ATTEMPT $*"
    PROBE_STATUS=$RECHECK_STATUS
    return "$INSTALL_STATUS"
}
''' + source[start:end] + '\necho READY_FOR_TRAINING'
    result = subprocess.run(['bash', '-c', shell], capture_output=True, text=True)
    attempted = enabled == 'true' and not healthy
    failed = attempted and (install_status != 0 or recheck_status != 0)
    assert result.returncode == int(failed)
    assert ('READY_FOR_TRAINING' in result.stdout) == (not failed)
    assert ('INSTALL_ATTEMPT -m pip install tensorboard>=2.14' in result.stdout) == attempted
    assert ('ORIGINAL_BACKEND_ERROR' in result.stderr) == (attempted and install_status == 0 and recheck_status != 0)
