"""Exchange sequence shards for complete-sequence GQA head shards."""

import torch
import torch.distributed as dist

from litgpt.log_kv_timing import logkv_timed


class _Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        out = torch.empty_like(tensor)
        with logkv_timed("ulysses"), torch.profiler.record_function("logkv/ulysses_all_to_all"):
            dist.all_to_all_single(out, tensor, group=group)
        return out

    @staticmethod
    def backward(ctx, grad):
        return _Exchange.apply(grad.contiguous(), ctx.group), None


class Ulysses:
    def __init__(self, size, kv_groups, *, backend=None):
        if not dist.is_initialized():
            raise ValueError("Ulysses requires a distributed launch with at least two ranks")
        world = dist.get_world_size()
        if size < 2 or world % size or kv_groups % size:
            raise ValueError("Ulysses size must divide both world size and the number of KV groups")
        global_rank = dist.get_rank()
        self.size = size
        self.rank = global_rank % size
        self.index = global_rank // size
        self.groups = world // size
        self.leader = self.index * size
        for start in range(0, world, size):
            group = dist.new_group(list(range(start, start + size)), backend=backend)
            if start == self.leader:
                self.group = group

    def sequence_to_heads(self, q, k, v):
        # Batch the three collectives and keep each GQA group together.
        q, k, v = (x.unflatten(1, (self.size, -1)) for x in (q, k, v))
        widths = (q.size(2), k.size(2), v.size(2))
        send = torch.cat((q, k, v), dim=2).transpose(0, 1).contiguous()
        received = _Exchange.apply(send, self.group)
        return received.permute(1, 2, 0, 3, 4).flatten(2, 3).split(widths, dim=1)

    def heads_to_sequence(self, y):
        send = y.unflatten(2, (self.size, -1)).permute(2, 0, 1, 3, 4).contiguous()
        received = _Exchange.apply(send, self.group)
        return received.transpose(0, 1).flatten(1, 2)

    def gather(self, value):
        out = [torch.empty_like(value) for _ in range(self.size)]
        dist.all_gather(out, value.contiguous(), group=self.group)
        return out

    def broadcast(self, value):
        dist.broadcast(value, self.leader, group=self.group)
        return value
