from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from lightning.fabric.strategies import FSDPStrategy
from lightning.fabric.wrappers import _FabricModule, _FabricOptimizer
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from litgpt.dense_resume import load_dense_resume


def _training_pair():
    model = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8), nn.Linear(8, 4)).bfloat16()
    policy = ModuleWrapPolicy({nn.Linear})
    model = FSDP(model, use_orig_params=True, device_id=torch.device("cpu"), auto_wrap_policy=policy)
    apply_activation_checkpointing(model, auto_wrap_policy=policy)
    groups = [
        {"params": [p for name, p in model.named_parameters() if name.endswith(suffix)], "weight_decay": decay}
        for suffix, decay in (("weight", 0.1), ("bias", 0.0))
    ]
    return model, torch.optim.AdamW(groups, lr=0.01, foreach=False)


def _update(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    x = torch.arange(16, dtype=torch.bfloat16).reshape(2, 8) + dist.get_rank()
    loss = model(x).float().square().mean()
    loss.backward()
    optimizer.step()
    return loss.detach()


def _resume(rank, root):
    dist.init_process_group("gloo", init_method=f"file://{root / 'init'}", rank=rank, world_size=2)
    try:
        torch.manual_seed(27)
        path = root / "lit_model.pth"
        model, optim = _training_pair()
        _update(model, optim)
        checkpoint = dict(model=model.state_dict(), optimizer=FSDP.optim_state_dict(model, optim),
                          global_step=1, data_epoch=2)
        if rank == 0:
            torch.save(checkpoint, path)
        dist.barrier()
        strategy = FSDPStrategy(state_dict_type="full")
        reference, old_optim = _training_pair()
        old = dict(model=reference, optimizer=old_optim, global_step=0, data_epoch=1)
        strategy.load_checkpoint(path, old)

        restored, new_optim = _training_pair()
        new_optim.param_groups[0]["lr"] = 0.5
        state = dict(model=_FabricModule(restored, strategy, restored.module),
                     optimizer=_FabricOptimizer(new_optim, strategy), global_step=0, data_epoch=1)
        mapped = {}
        torch_load = torch.load

        def track_mapping(*args, **kwargs):
            mapped.update(torch_load(*args, **kwargs))
            return mapped

        with patch("torch.load", side_effect=track_mapping) as load:
            load_dense_resume(strategy, path, state)
        load.assert_called_once_with(path, map_location="cpu", mmap=True, weights_only=True)
        assert state["global_step"] == old["global_step"] == 1
        assert state["data_epoch"] == old["data_epoch"] == 2
        # A view into the checkpoint (even a single Adam step) would retain its mapping.
        origins = {t.untyped_storage().data_ptr() for e in mapped["optimizer"]["state"].values() for t in e.values()}
        assert all(t.untyped_storage().data_ptr() not in origins for e in new_optim.state.values() for t in e.values())
        for _ in range(2):
            torch.testing.assert_close(list(restored.parameters()), list(reference.parameters()), rtol=0, atol=0)
            torch.testing.assert_close(new_optim.state_dict(), old_optim.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(_update(restored, new_optim), _update(reference, old_optim), rtol=0, atol=0)

        if rank == 0:
            next(iter(checkpoint["optimizer"]["state"].values())).pop("exp_avg")
            torch.save(checkpoint, root / "invalid.pth")
        dist.barrier()
        with pytest.raises(ValueError, match="AdamW"):
            load_dense_resume(strategy, root / "invalid.pth", state)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_two_rank_dense_resume(tmp_path):
    torch.multiprocessing.spawn(_resume, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize("bad,match", [
    ({"model": {}}, "full Dense training state"),
    (dict(model={}, optimizer={}, global_step=-1, data_epoch=1), "global_step"),
    (dict(model={}, optimizer={}, global_step=1, data_epoch=0), "data_epoch"),
])
def test_invalid_dense_resume(tmp_path, bad, match):
    path = tmp_path / "lit_model.pth"
    torch.save(bad, path)
    with pytest.raises(ValueError, match=match):
        load_dense_resume(FSDPStrategy(), path, {})


def test_missing_dense_resume(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dense_resume(FSDPStrategy(), tmp_path / "missing.pth", {})
