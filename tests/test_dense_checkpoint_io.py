"""Exercise the training checkpoint calls without initializing CUDA or loading LitData."""
import ast
import glob
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import yaml


@pytest.fixture
def training(tmp_path):
    tree = ast.parse((Path(__file__).resolve().parents[1] / "demo.py").read_text())
    main = next(n for n in tree.body if getattr(n, "name", "") == "main")
    helpers = {
        "_normal_path", "_unique_save_dir", "_remove_path", "_replace_path", "_copy_tokenizer_and_configs",
        "_checkpoint_exists", "_write_checkpoint_metadata", "_read_checkpoint_metadata", "_checkpoint_is_ready",
        "_checkpoint_step", "_checkpoint_sort_key", "_latest_training_checkpoint", "_save_training_checkpoint",
    }
    nodes = [n for n in tree.body + main.body if isinstance(n, ast.FunctionDef) and n.name in helpers]
    interval = next(n for n in ast.walk(main)
                    if isinstance(n, ast.If) and "global_step % save_interval" in ast.unparse(n.test))
    fabric = Mock(global_rank=0)
    fabric.broadcast.side_effect = lambda value: value
    fabric.save.side_effect = lambda path, state: torch.save(state, path)
    (tmp_path / "tokenizer.json").write_text("{}")
    scope = dict(
        Path=Path, glob=glob, os=os, shutil=shutil, datetime=datetime, yaml=yaml,
        _CHECKPOINT_META_FILENAME="checkpoint_meta.yaml", _STEP_CHECKPOINT_RE=re.compile(r"step_\d+"),
        fabric=fabric, checkpoint_dir=tmp_path, tok_dir=tmp_path, save_path=tmp_path / "run",
        config_obj={}, asdict=dict, global_step=400, data_epoch=1, max_steps=2000, num_epochs=1,
        dense_recipe={"selection_size": 16000}, dense_flash_probe=False,
        state={"model": torch.ones(2), "optimizer": {"step": 400}},
    )
    exec(compile(ast.Module(nodes, []), "demo.py", "exec"), scope)
    pair = compile(ast.Module(interval.body, []), "demo.py", "exec")
    return scope, lambda: exec(pair, scope)


def test_smoke_only_saves_evaluation_weights(training):
    scope, _ = training
    scope.update(dense_flash_probe=True, model=scope["state"]["model"], max_steps=1)
    root = scope["save_path"]
    scope["_save_training_checkpoint"](root, global_step=1, data_epoch=1, finished=True, kind="final", atomic_model=True)
    assert scope["_checkpoint_is_ready"](root / "lit_model.pth")
    saved = torch.load(root / "lit_model.pth", weights_only=True)
    torch.testing.assert_close(saved, {"model": scope["model"]})


@pytest.mark.parametrize("reject_rename", [False, True])
def test_dense_interval_and_latest_are_independent(training, monkeypatch, reject_rename):
    scope, save = training
    if reject_rename:
        monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("rename unsupported")))
    save()
    scope["fabric"].save.assert_called_once()
    root = scope["save_path"]
    latest, step = root / "lit_model.pth", root / "step_400/lit_model.pth"
    assert not latest.samefile(step) and not latest.is_symlink()
    assert latest.read_bytes() == step.read_bytes()
    for path, kind in ((latest, "latest"), (step, "interval")):
        assert scope["_checkpoint_is_ready"](path)
        meta = scope["_read_checkpoint_metadata"](path.parent)
        assert meta["kind"] == kind and not meta["in_progress"] and meta["dense_ulysses"] == scope["dense_recipe"]
        torch.testing.assert_close(torch.load(path, weights_only=True), scope["state"], atol=0, rtol=0)
    scope["_save_training_checkpoint"](
        root, global_step=2000, data_epoch=1, finished=True, kind="final", atomic_model=True,
    )
    assert scope["fabric"].save.call_count == 2
    assert scope["_checkpoint_is_ready"](latest)
    assert not (root / "lit_model.pth.tmp").exists()
    assert torch.load(latest, weights_only=True)["global_step"] == 2000
    assert torch.load(step, weights_only=True)["global_step"] == 400


def test_dense_follower_uses_rank_zero_decision_without_local_file(training):
    scope, save = training
    fabric = scope["fabric"]
    fabric.global_rank = 1
    fabric.save.side_effect = None
    fabric.broadcast.side_effect = lambda value: Path("rank-zero/step_400/lit_model.pth")
    save()
    fabric.broadcast.assert_called_once_with(None)
    fabric.save.assert_called_once()
    assert not scope["save_path"].exists()


@pytest.mark.parametrize("fault", ["short_copy", "metadata"])
def test_resume_after_interrupted_latest(training, monkeypatch, fault):
    scope, save = training
    save()
    root = scope["save_path"]
    scope["global_step"] = 800
    if fault == "short_copy":
        copyfile = shutil.copyfile

        def short_copy(src, dst, **kwargs):
            if Path(dst).name == "lit_model.pth.tmp":
                return Path(dst).write_bytes(b"partial")
            return copyfile(src, dst, **kwargs)

        monkeypatch.setattr(shutil, "copyfile", short_copy)
    else:
        write = scope["_write_checkpoint_metadata"]

        def fail_metadata(path, **kwargs):
            if kwargs["kind"] == "latest" and not kwargs["in_progress"]:
                (path / "checkpoint_meta.yaml").write_text("global_step: [")
                raise RuntimeError("interrupted")
            write(path, **kwargs)

        scope["_write_checkpoint_metadata"] = fail_metadata
    with pytest.raises(RuntimeError, match="Incomplete checkpoint copy|interrupted"):
        save()
    assert scope["_latest_training_checkpoint"](root) == root / "step_800/lit_model.pth"
    if fault == "short_copy":
        assert torch.load(root / "lit_model.pth", weights_only=True)["global_step"] == 400
    else:
        assert not scope["_checkpoint_is_ready"](root / "lit_model.pth")


@pytest.mark.parametrize("short_write", [True, False])
def test_failed_obs_fallback_keeps_step_and_rejects_partial_root(training, monkeypatch, short_write):
    scope, save = training
    save()
    root = scope["save_path"]
    scope["global_step"] = 800
    monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("rename unsupported")))
    copyfile = shutil.copyfile

    def fail_publish(src, dst, **kwargs):
        if dst == root / "lit_model.pth":
            assert (root / ".dense_checkpoint_in_progress").read_text().strip() == "800"
            dst.write_bytes(b"partial")
            if short_write:
                return dst
            raise OSError("interrupted")
        return copyfile(src, dst, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", fail_publish)
    with pytest.raises((RuntimeError, OSError), match="Incomplete checkpoint copy|interrupted"):
        save()
    assert scope["_latest_training_checkpoint"](root) == root / "step_800/lit_model.pth"
    assert not scope["_checkpoint_is_ready"](root / "lit_model.pth")
    assert torch.load(root / "lit_model.pth.tmp", weights_only=True)["global_step"] == 800

    monkeypatch.setattr(shutil, "copyfile", copyfile)
    scope["global_step"] = 1200
    save()
    assert scope["_checkpoint_is_ready"](root / "lit_model.pth")
    assert torch.load(root / "lit_model.pth", weights_only=True)["global_step"] == 1200


@pytest.mark.parametrize("sharded", [True, False])
def test_directory_or_non_dense_preserves_two_saves(training, sharded):
    scope, save = training
    if sharded:
        def save_directory(path, state):
            Path(path).mkdir()
            torch.save(state, Path(path) / "shard")

        scope["fabric"].save.side_effect = save_directory
    else:
        scope["dense_recipe"] = None
    save()
    assert scope["fabric"].save.call_count == 2
