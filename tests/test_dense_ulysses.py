from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from litgpt.config import Config
from litgpt.model import GPT, apply_rope
from litgpt.ulysses import Ulysses


def _dense_training(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        torch.manual_seed(26)
        config = Config.from_name(
            "Qwen3-8B-Base", block_size=32, n_layer=2, n_embd=64, n_head=8, n_query_groups=2,
            intermediate_size=96, vocab_size=41, padded_vocab_size=41,
            rope_adjustments=dict(factor=2.0, beta_fast=32, beta_slow=1, original_max_seq_len=16),
        )
        ulysses = Ulysses(2, config.n_query_groups)
        reference = GPT(config)
        sharded = deepcopy(reference)
        sharded.set_ulysses(ulysses)
        sharded.disable_log_kv_training()

        # Change one token on either side of the shard boundary in separate batch rows.
        width = config.block_size // ulysses.size
        local = slice(rank * width, (rank + 1) * width)
        tokens = torch.randint(config.vocab_size, (1, config.block_size + 1)).repeat(3, 1)
        tokens[1, width] = (tokens[1, width] + 1) % config.vocab_size
        tokens[2, width - 1] = (tokens[2, width - 1] + 1) % config.vocab_size
        inputs, targets = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
        targets[:, :5] = -100  # Unequal valid counts make local mean CE incorrect.
        local_inputs = inputs[:, local].contiguous()
        logits = reference(inputs)
        rotated = []

        def record_rotation(x, cos, sin):
            rotated.append(apply_rope(x, cos, sin))
            return rotated[-1]

        with torch.no_grad(), patch("litgpt.model.apply_rope", record_rotation), \
                patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
            actual = sharded(local_inputs)
            # Full-head RoPE already produced the exact Q/K buffers needed by SDPA.
            assert sdpa.call_count == config.n_layer
            for i, call in enumerate(sdpa.call_args_list):
                assert call.args[0] is rotated[2 * i] and call.args[1] is rotated[2 * i + 1]
            torch.testing.assert_close(actual, logits[:, local], rtol=1e-5, atol=2e-6)
            if rank == 0:
                torch.testing.assert_close(actual[0], actual[1], rtol=0, atol=0)
            else:
                assert not torch.allclose(actual[0, 0], actual[2, 0])

        expected = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        expected.backward()
        loss = sharded(
            local_inputs, targets=targets[:, local].contiguous(), loss_chunk_size=7,
            loss_denominator=(targets != -100).sum().clamp_min(1) / ulysses.size,
        )
        mean_loss = loss.detach().clone()
        dist.all_reduce(mean_loss, group=ulysses.group)
        torch.testing.assert_close(mean_loss / ulysses.size, expected, rtol=1e-5, atol=1e-6)
        loss.backward()
        for a, b in zip(reference.parameters(), sharded.parameters(), strict=True):
            dist.all_reduce(b.grad)
            b.grad.div_(ulysses.size)
            torch.testing.assert_close(b.grad, a.grad, rtol=1e-4, atol=2e-6)
        for model in (reference, sharded):
            torch.optim.SGD(model.parameters(), lr=0.02).step()
        torch.testing.assert_close(sharded.state_dict(), reference.state_dict(), rtol=1e-5, atol=2e-7)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_two_rank_dense_training(tmp_path):
    torch.multiprocessing.spawn(_dense_training, args=(tmp_path / "rendezvous",), nprocs=2)
