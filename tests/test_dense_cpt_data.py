"""Two sequence groups must consume distinct samples and fail together on a reader error."""
import ast
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from litgpt.ulysses import Ulysses


def _check_dense_data(rank, rendezvous):
    # Import only the training helper, avoiding demo.py's global dtype and optional data dependencies.
    source = (Path(__file__).resolve().parents[1] / "demo.py").read_text()
    helper = next(node for node in ast.parse(source).body if getattr(node, "name", "") == "_next_dense_batch")
    scope = {"torch": torch}
    exec(compile(ast.Module([helper], []), "demo.py", "exec"), scope)

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=4,
                            timeout=timedelta(seconds=30))
    try:
        sp = Ulysses(2, 2)
        rows = torch.arange(18).reshape(2, 9) + 100 * sp.index
        rows[0, 1:4] = -100

        def read(source):
            return scope["_next_dense_batch"](iter(source) if sp.rank == 0 else None, sp, "cpu", 2, 8)

        inputs, targets, denominator = read([rows])
        start = sp.rank * 4
        torch.testing.assert_close(inputs, rows[:, start:start + 4])
        torch.testing.assert_close(targets, rows[:, start + 1:start + 5])
        assert inputs.is_contiguous() and targets.is_contiguous()
        assert denominator.item() == 13 / 2

        with pytest.raises(StopIteration):
            read([] if sp.index == 1 else [rows])
        for invalid in (rows[:, :-1], rows + 2**32):
            with pytest.raises(RuntimeError, match="data preparation failed") as exc:
                read([invalid if sp.index == 1 else rows])
            if rank == 2:
                assert isinstance(exc.value.__cause__, ValueError)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_dense_group_data_and_reader_errors(tmp_path):
    torch.multiprocessing.spawn(_check_dense_data, args=(tmp_path / "rendezvous",), nprocs=4)
