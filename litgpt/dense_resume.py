"""Restore a full Dense Ulysses checkpoint without a private copy of all AdamW moments per rank."""

from pathlib import Path

import torch
from torch.distributed.fsdp import FullOptimStateDictConfig, FullStateDictConfig, OptimStateKeyType, StateDictType
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


def load_dense_resume(fabric, path: Path, state: dict) -> None:
    path = fabric.broadcast(path)
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(checkpoint, dict) or not {"model", "optimizer", "global_step", "data_epoch"} <= checkpoint.keys():
        raise ValueError(f"Expected full Dense training state (model, optimizer, global_step, data_epoch) in {path}")
    for key, minimum in (("global_step", 0), ("data_epoch", 1)):
        value = checkpoint[key]
        if torch.is_tensor(value) and value.ndim == 0:
            value = value.item()
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {key} in {path}")
        checkpoint[key] = value

    # Fabric's public .module returns the original GPT. Find the surrounding FSDP root.
    (model,) = FSDP.fsdp_modules(state["model"], root_only=True)
    optimizer = state["optimizer"].optimizer
    full = FSDP.rekey_optim_state_dict(checkpoint["optimizer"], OptimStateKeyType.PARAM_NAME, model, optim=optimizer)
    names = {p for group in full["param_groups"] for p in group["params"]}
    if not names or full["state"].keys() != names:
        raise ValueError(f"Incomplete Dense AdamW state in {path}")
    for name, entry in full["state"].items():
        if "step" not in entry or any(
            not torch.is_tensor(entry.get(key)) or entry[key].shape != checkpoint["model"][name].shape
            for key in ("exp_avg", "exp_avg_sq")
        ):
            raise ValueError(f"Invalid Dense AdamW state for {name} in {path}")
    with FSDP.state_dict_type(
        model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
        FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False),
    ):
        model.load_state_dict(checkpoint["model"], strict=True)
        local = FSDP.optim_state_dict_to_load(model, optimizer, full)
    # FSDP clones each local moment slice, but CPU step scalars would keep the whole mmap alive.
    for entry in local["state"].values():
        if torch.is_tensor(entry["step"]):
            entry["step"] = entry["step"].clone()
    optimizer.load_state_dict(local)
    fabric.barrier()
    state["global_step"] = checkpoint["global_step"]
    state["data_epoch"] = checkpoint["data_epoch"]
