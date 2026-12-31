"""A contiguous slice of the Figure 4 P3/A2 prefill, without a vocabulary projection."""

import inspect
from pathlib import Path

import torch
from torch import nn

import eval as ev
from litgpt import GPT, Tokenizer


class _StageInput(nn.Module):
    """GPT still needs the token IDs for Alpha, but the embedding comes from the previous stage."""

    def forward(self, ids):
        hidden = self.hidden
        self.hidden = None
        return hidden


class Figure4Stage(ev.LogKVLM):
    def __init__(self, checkpoint, tokenizer_dir, config, device, start, stop):
        # Bind the same defaults as the evaluator and reuse its actual cache installation and reset.
        args = inspect.signature(ev.LogKVLM).bind(checkpoint, device=device, **config)
        args.apply_defaults()
        for key, value in args.arguments.items():
            if key.startswith("log_kv_"):
                setattr(self, key, value)
        self._device = device
        self.swa_window_size = None
        self.log_kv_semantic_s_h = None
        self._eval_cache_ready = False
        overrides = config["config_overrides"]
        self.config = ev._config_for_evaluation(checkpoint, overrides, config["arch_name"])
        ev._configure_inference_memory(self.config, overrides)
        if not 0 <= start < stop <= self.config.n_layer:
            raise ValueError(f"Invalid Figure 4 layer range [{start}, {stop})")
        if (
            self.config.rope_indices is not None
            or self.config.scale_embeddings
            or self.config.final_logit_softcapping is not None
            or self.log_kv_semantic_s_h_path
            or self.log_kv_retention_heads
            or self.log_kv_gamma_surprisal
            or self.log_kv_gamma_cue_tokens
            or self.log_kv_gamma_literals
            or self.log_kv_gamma_query_cue
            or self.log_kv_dense_mode
            or self.log_kv_alpha_swap_policy != "p3"
        ):
            raise ValueError("Figure 4 stages require the Qwen P3/A2 prefill settings")

        # Slice after construction so attention and its cache retain the global block indices.
        with torch.device("meta"):
            model = GPT(self.config)
        model.transformer.h = model.transformer.h[start:stop]
        model.transformer.ln_f = nn.Identity()
        model.lm_head = nn.Identity()
        if start:
            model.transformer.wte = _StageInput()
        model.transformer.bfloat16().to_empty(device=device)
        path = ev._checkpoint_file_for_loading(Path(checkpoint) / "lit_model.pth")
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        state = checkpoint.get("model", checkpoint)
        for block in model.transformer.h:
            prefix = f"transformer.h.{block.attn.block_idx}."
            block.load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)})
        if not start:
            model.transformer.wte.load_state_dict({"weight": state["transformer.wte.weight"]})
        del state, checkpoint
        model.cos, model.sin = (t.to(device).bfloat16() for t in model.rope_cache(device=torch.device("cpu")))
        boundaries = torch.zeros(self.config.padded_vocab_size, dtype=torch.bool, device=device)
        boundaries[list(Tokenizer(tokenizer_dir).alpha_span_boundary_ids)] = True
        model.register_buffer("alpha_span_boundaries", boundaries, persistent=False)
        self.model = model.eval()

    def _report_cache_budget(self):
        self.cache_budget = {"persistent_cache_bytes": self._cache_storage_bytes()}

    def forward_chunk(self, ids, offset, hidden):
        if isinstance(self.model.transformer.wte, _StageInput):
            self.model.transformer.wte.hidden = hidden
        end = offset + ids.numel()
        return self.model(ids[None], input_pos=torch.arange(offset, end, device=self._device), input_pos_maxp1=end)
