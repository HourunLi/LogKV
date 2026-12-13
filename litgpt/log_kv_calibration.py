"""Radius-calibration scaffolding for SemanticLogKV.

This provides the *interface* and the *data collection* for calibrating the
cluster radius per layer and per KV group, in independent pre-RoPE and
post-RoPE tables, WITHOUT committing to any numeric multiplier yet. Numbers are
deferred on purpose: we first want the equivalence probe and R2_ladder to say
whether post-RoPE routing is worth pursuing; only then do we pick multipliers.

Two pieces:

  * ``CalibrationTable`` / ``CalibEntry`` -- the typed interface a future
    production path would consult. Per (layer, group) it holds an independent
    ``pre`` and ``post`` entry; each entry carries the empirical statistic
    summaries plus three *deferred* knobs -- ``attach_mult`` (admission radius),
    ``seed_stop_mult`` (seed-opening radius), and ``temporal_norm`` (whether /
    how much to discount for the temporal term). They start ``None``; calling
    ``radius(...)`` before they are set raises, so nothing silently runs on an
    uncalibrated table. The exact functional form (multiplier of ``s_h`` vs of a
    measured percentile) is itself a deferred decision, surfaced as
    ``reference``.

  * ``CalibCollector`` -- opt-in (``LOGKV_CALIB_DIR``), read-only. Each flush it
    emits a small, capped sample of a *configurable, centroid-free* statistic in
    each space, so the offline aggregator can pool percentiles per (layer,
    group) and emit a fillable table. Centroid-free (token-to-token) keeps the
    calibration basis independent of the very routing policy we might change, so
    it cannot bias the choice. Statistics (``LOGKV_CALIB_STATS``):
      - ``nn_sqdist``  : per token, squared distance to its nearest other token
        in the flush -> the ADMISSION-radius basis (how close "same cluster" is).
      - ``fps_cover``  : farthest-point coverage gaps on a capped subset -> the
        SEED-STOP-radius basis (how spread the flush is).
      - ``key_norm2``  : ||key||^2 -> an absolute scale reference.
    Positional gaps are recorded once per flush for the temporal-normalization
    knob. Streaming: a bounded per-flush sample, no full-length trace, no state
    added to inference.

Env knobs:
  * ``LOGKV_CALIB_DIR``     -- output directory (activates the collector)
  * ``LOGKV_CALIB_LAYERS``  -- comma list or "all"; default "0,8,16,24,32"
  * ``LOGKV_CALIB_GROUPS``  -- comma list or "all"
  * ``LOGKV_CALIB_SPACES``  -- subset of "pre,post"; default "pre,post"
  * ``LOGKV_CALIB_STATS``   -- subset of the statistics above; default all
  * ``LOGKV_CALIB_SAMPLE``  -- max samples emitted per stat per flush (default 64)

Aggregate with::  python -m litgpt.log_kv_calibration <dir> [table_out.json]
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

_ENV_DIR = "LOGKV_CALIB_DIR"
_ALL_STATS = ("nn_sqdist", "fps_cover", "key_norm2")
_ALL_SPACES = ("pre", "post")
_PCTS = (10, 50, 90, 99)
_collector = None


# ---------------------------------------------------------------------------
# Interface (pure Python; the tested core)
# ---------------------------------------------------------------------------

@dataclass
class CalibEntry:
    """One (layer, group, space) calibration entry.

    ``stats`` maps a statistic name to its pooled percentile summary
    ``{"p10":.., "p50":.., "p90":.., "p99":.., "n":..}``. The three multipliers
    and ``temporal_norm`` are the *deferred* calibration decision; ``reference``
    records which quantity the multiplier scales (also deferred)."""

    stats: dict = field(default_factory=dict)
    attach_mult: float | None = None
    seed_stop_mult: float | None = None
    temporal_norm: float | None = None
    reference: str | None = None          # e.g. "s_h" or "nn_sqdist.p50"

    def _ref_value(self, s_h: float) -> float:
        if self.reference in (None, "s_h"):
            return float(s_h)
        stat, pct = self.reference.split(".")
        return float(self.stats[stat][pct])

    def radius(self, which: str, s_h: float) -> float:
        """Radius the (future) router would use. Inert until calibrated."""
        mult = {"attach": self.attach_mult, "seed_stop": self.seed_stop_mult}[which]
        if mult is None:
            raise RuntimeError(f"{which} multiplier not set (calibration deferred)")
        return mult * self._ref_value(s_h)


@dataclass
class CalibrationTable:
    """Per (layer, group) -> {"pre": CalibEntry, "post": CalibEntry}."""

    entries: dict = field(default_factory=dict)   # str "layer,group" -> {"pre":.., "post":..}
    temporal_normalize: bool = False

    @staticmethod
    def _key(layer: int, group: int) -> str:
        return f"{layer},{group}"

    def entry(self, layer: int, group: int, space: str) -> CalibEntry:
        return self.entries[self._key(layer, group)][space]

    def set_entry(self, layer: int, group: int, space: str, entry: CalibEntry) -> None:
        self.entries.setdefault(self._key(layer, group), {})[space] = entry

    def to_json(self, path: str) -> None:
        obj = {
            "temporal_normalize": self.temporal_normalize,
            "entries": {k: {sp: asdict(e) for sp, e in spaces.items()}
                        for k, spaces in self.entries.items()},
        }
        with open(path, "w") as fh:
            json.dump(obj, fh, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, path: str) -> "CalibrationTable":
        with open(path) as fh:
            obj = json.load(fh)
        t = cls(temporal_normalize=obj.get("temporal_normalize", False))
        for k, spaces in obj["entries"].items():
            t.entries[k] = {sp: CalibEntry(**e) for sp, e in spaces.items()}
        return t


# ---------------------------------------------------------------------------
# Collector (opt-in; read-only)
# ---------------------------------------------------------------------------

def _calib_collector():
    global _collector
    out_dir = os.environ.get(_ENV_DIR)
    if not out_dir:
        return None
    if _collector is None:
        _collector = CalibCollector(out_dir)
    return _collector


def _parse_set(env_val):
    if env_val is None or env_val.strip().lower() == "all":
        return None
    return {int(x) for x in env_val.split(",") if x.strip() != ""}


def _parse_list(env_val, allowed, default):
    if env_val is None or env_val.strip() == "":
        return list(default)
    picked = [x.strip() for x in env_val.split(",") if x.strip()]
    return [x for x in picked if x in allowed] or list(default)


class CalibCollector:
    def __init__(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        self._rank = os.environ.get("RANK", "0")
        self._fh = open(os.path.join(out_dir, f"calib_rank{self._rank}.jsonl"), "a", buffering=1)
        self._layers = _parse_set(os.environ.get("LOGKV_CALIB_LAYERS", "0,8,16,24,32"))
        if self._layers is None and os.environ.get("LOGKV_CALIB_LAYERS", "").strip().lower() != "all":
            self._layers = {0, 8, 16, 24, 32}
        self._groups = _parse_set(os.environ.get("LOGKV_CALIB_GROUPS"))
        self._spaces = _parse_list(os.environ.get("LOGKV_CALIB_SPACES"), _ALL_SPACES, _ALL_SPACES)
        self._stats = _parse_list(os.environ.get("LOGKV_CALIB_STATS"), _ALL_STATS, _ALL_STATS)
        self._sample = int(os.environ.get("LOGKV_CALIB_SAMPLE", "64"))
        self._fps_cap = 128
        self._layer_ids: dict[int, int] = {}
        self._seq: dict[int, int] = {}
        self._flush_in_seq: dict[int, int] = {}
        self._last_maxpos: dict[int, int] = {}
        self._errored = False

    def _layer_id(self, cache) -> int:
        key = id(cache)
        if key not in self._layer_ids:
            self._layer_ids[key] = len(self._layer_ids)
        return self._layer_ids[key]

    def observe_flush(self, cache, k_raw, positions, positions_host) -> None:
        try:
            self._observe(cache, k_raw, positions)
        except Exception as exc:  # never break eval
            if not self._errored:
                self._errored = True
                self._fh.write(json.dumps({"error": repr(exc)}) + "\n")

    def _observe(self, cache, k_raw, positions) -> None:
        import torch

        from litgpt.log_kv_position import materialize_anchor_keys

        layer = self._layer_id(cache)
        if self._layers is not None and layer not in self._layers:
            return
        B, G, T, dk = k_raw.shape
        if positions.dim() == 1:
            positions = positions.unsqueeze(0).expand(B, -1)
        minp, maxp = int(positions.min()), int(positions.max())
        if layer not in self._last_maxpos or minp <= self._last_maxpos[layer]:
            self._seq[layer] = self._seq.get(layer, -1) + 1
            self._flush_in_seq[layer] = 0
        else:
            self._flush_in_seq[layer] += 1
        self._last_maxpos[layer] = maxp
        seq_id, flush_in_seq = self._seq[layer], self._flush_in_seq[layer]

        xt_all = None
        if "post" in self._spaces:
            anchors = positions[:, None, :, None].expand(B, G, T, 1)
            xt_all = materialize_anchor_keys(k_raw.float(), anchors, cache.cos_cache,
                                             cache.sin_cache, cache.rope_n_elem).squeeze(-2)

        def cap(x):  # host list, capped sample, uniform stride
            n = x.numel()
            if n <= self._sample:
                return x.tolist()
            idx = torch.linspace(0, n - 1, self._sample, device=x.device).long()
            return x[idx].tolist()

        for b in range(B):
            pos = positions[b].to(torch.float64)
            posg = torch.sort(pos).values.diff() if T > 1 else pos.new_zeros(0)
            for g in range(G):
                if self._groups is not None and g not in self._groups:
                    continue
                rec = {"rank": self._rank, "layer": layer, "b": b, "g": g, "seq": seq_id,
                       "flush": flush_in_seq, "n_tokens": int(T),
                       "seg_eta": float(cache.seg_eta), "seg_g0": float(cache.seg_g0),
                       "lam": float(cache.cluster_lambda_rel), "s_h": float(cache.s_h[b, g]),
                       "pos_gap": cap(posg)}
                for space in self._spaces:
                    X = (k_raw[b, g] if space == "pre" else xt_all[b, g]).to(torch.float64)
                    sd = {}
                    if "key_norm2" in self._stats:
                        sd["key_norm2"] = cap(X.square().sum(-1))
                    if "nn_sqdist" in self._stats and T > 1:
                        # Sample queries first, compare to the FULL reference set
                        # (exact NN for the sampled queries), excluding self-matches.
                        # O(nq*T) instead of O(T*T): ~16-32x less for a 2048 flush.
                        nq = min(self._sample, T)
                        qidx = torch.linspace(0, T - 1, nq, device=X.device).long()
                        dq = torch.cdist(X[qidx], X).square()
                        dq[torch.arange(nq, device=X.device), qidx] = float("inf")
                        sd["nn_sqdist"] = dq.min(-1).values.tolist()
                    if "fps_cover" in self._stats and T > 1:
                        sd["fps_cover"] = self._fps_cover(X, torch)
                    rec[space] = sd
                self._fh.write(json.dumps(rec) + "\n")

    def _fps_cover(self, X, torch) -> list:
        """Farthest-point coverage gaps on a capped subset (seed-stop basis)."""
        n = X.size(0)
        if n > self._fps_cap:
            idx = torch.linspace(0, n - 1, self._fps_cap, device=X.device).long()
            X = X[idx]
            n = self._fps_cap
        cover = []
        start = 0
        dist = (X - X[start]).square().sum(-1)
        last = start
        for _ in range(min(n - 1, self._sample)):
            dist[last] = -float("inf")
            nxt = int(dist.argmax())
            cover.append(float(dist[nxt]))
            last = nxt
            dist = torch.minimum(dist, (X - X[nxt]).square().sum(-1))
        return cover


# ---------------------------------------------------------------------------
# Aggregation CLI -> fillable CalibrationTable
# ---------------------------------------------------------------------------

def _percentiles(values: list) -> dict:
    if not values:
        return {f"p{p}": None for p in _PCTS} | {"n": 0}
    v = sorted(values)
    out = {"n": len(v)}
    for p in _PCTS:
        k = (len(v) - 1) * (p / 100.0)
        lo, hi = int(k), min(int(k) + 1, len(v) - 1)
        out[f"p{p}"] = v[lo] + (v[hi] - v[lo]) * (k - lo)
    return out


def _aggregate(out_dir: str, table_out: str | None = None) -> None:
    import glob
    import re
    from collections import defaultdict

    pools = defaultdict(lambda: defaultdict(list))   # (layer,g,space) -> stat -> [values]
    ctx = {}                                          # (layer,g) -> (s_h, seg_eta, seg_g0, lam)
    n_rows = 0
    for path in sorted(glob.glob(os.path.join(out_dir, "calib_rank*.jsonl"))):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if "error" in r:
                    print(f"[warn] collector error recorded: {r['error']}")
                    continue
                n_rows += 1
                lg = (r["layer"], r["g"])
                ctx[lg] = (r.get("s_h"), r.get("seg_eta"), r.get("seg_g0"), r.get("lam"))
                for space in _ALL_SPACES:
                    if space in r:
                        for stat, vals in r[space].items():
                            pools[(r["layer"], r["g"], space)][stat].extend(vals)

    if not n_rows:
        print(f"no calibration records in {out_dir}")
        return

    table = CalibrationTable()
    lgs = sorted({(l, g) for (l, g, _) in pools})
    print(f"records={n_rows}  (layer,group) pairs={len(lgs)}\n")
    header = f"{'layer':>5} {'g':>3} {'space':>5} {'stat':>10} {'p10':>11} {'p50':>11} {'p90':>11} {'p99':>11} {'n':>8}"
    print(header)
    for (layer, g) in lgs:
        for space in _ALL_SPACES:
            key = (layer, g, space)
            if key not in pools:
                continue
            entry = CalibEntry(stats={})
            for stat in _ALL_STATS:
                if stat in pools[key]:
                    pc = _percentiles(pools[key][stat])
                    entry.stats[stat] = pc
                    print(f"{layer:>5} {g:>3} {space:>5} {stat:>10} "
                          + " ".join(f"{(pc[f'p{p}'] if pc[f'p{p}'] is not None else float('nan')):>11.4g}" for p in _PCTS)
                          + f" {pc['n']:>8}")
            table.set_entry(layer, g, space, entry)

    print("\nDeferred: attach_mult / seed_stop_mult / temporal_norm / reference are left null.")
    print("Candidate basis (NOT applied): admission ~ nn_sqdist percentile; seed-stop ~ fps_cover")
    print("percentile; both reported in pre and post space so the choice can differ by space.")
    sh = {lg: ctx[lg][0] for lg in ctx}
    if any(v is not None for v in sh.values()):
        print("current production s_h per (layer,group):",
              {f"{l},{g}": round(v, 4) for (l, g), v in sh.items() if v is not None})
    if table_out:
        table.to_json(table_out)
        print(f"\nwrote fillable calibration table -> {table_out}")
        print("(edit the null multipliers to calibrate; CalibEntry.radius() stays inert until set)")


if __name__ == "__main__":
    import sys

    if len(sys.argv) not in (2, 3):
        print("usage: python -m litgpt.log_kv_calibration <dir> [table_out.json]")
        raise SystemExit(2)
    _aggregate(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
