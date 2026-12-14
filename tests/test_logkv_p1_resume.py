"""Exercise the P1 CLI with old-format logs and no CUDA or model imports."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import logkv_p1 as p1


def lines(folder, name, rows):
    dest = folder / (name + ".jsonl")
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text("".join(json.dumps(row) + "\n" for row in rows))


def prompts(folder, chars):
    lines(folder, "prompts", [dict(tokens=8192, sha256=c * 64) for c in chars])


def diagnostic(folder, *, bad_hash=False, bad_ladder=False, d_path="novelty_fused", warm=None, seed=3.5):
    arm = folder.name
    rows, dual, shadow, dispatch = [], [], [], []
    for layer in range(36):
        for seq in range(2):
            for flush in range(3):
                start = flush * 2048
                dispatch.append(dict(layer=layer, start=start, valid=16384, device="cuda:0", interpreter=False,
                                     assignment_sha256=("f" if bad_hash else "a") * 64, active_after=[[22] * 8],
                                     path=d_path if arm == "D" else "torch", decision_ms=1,
                                     free=4, lanes=8, opened=0, mixed=True, zero_with_free=4))
                for g in range(8):
                    k = dict(layer=layer, seq=seq, flush=flush, g=g)
                    rows.append(dict(k, rank=0, b=0, n_tokens=2048, admission_rate=0.5, active_after=22,
                                     min_pos=start, max_pos=start + 2047, historical=arm in "CD",
                                     active_before=22 if flush else 0, r2=1 if arm == "A" else 2,
                                     seed_r2=1 if arm == "A" else 2 * (warm if flush and warm else seed)))
                    if layer in p1.LAYERS:
                        dual.append(dict(k, rank=0, b=0, arm="PROD", active=22, eff_clusters=20))
                        shadow.append(dict(k, mass=start + 2048, match=True, k_ideal=int(bad_ladder),
                                           k_realized=1, k_surplus=0, v_ideal=1, v_realized=1 + int(
                                               warm is not None and flush > 0 and layer == 24), v_surplus=0))
    lines(folder, "stage1/routing_diag_rank0", rows)
    lines(folder, "stage2a/dual_route_rank0", dual)
    lines(folder, "shadow", shadow)
    lines(folder, "dispatch", dispatch)
    ties = 3 if arm in "CD" else 0
    return dict(status="REVIEW" if ties else "PASS", flushes=[3, 3], mirror_disagreements=ties,
                probe=dict(verdict=True, total=491520, exact=491520 - ties, coverage_verified=True,
                           unexplained=0, by_reason=dict(nearest_tie=ties)))


class ResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "matrix"
        self.calls = []
        self.bad_hash = self.bad_ladder = False
        prompts(self.root / "calibration", "ab")
        hashes = p1.fingerprints(self.root / "calibration")
        scales = [[2.0] * 8 for _ in range(36)]
        p1.write(self.root / "winner.json", dict(s_h=scales, calibration_hashes=hashes))
        p1.write(self.root / "run.json", dict(arms=list("ABCD"), task="niah_single_2", scales=scales,
                                             attach=1.0, seed=3.5, shadow=True, timing_only=False,
                                             calibration_hashes=hashes))
        for arm in "ABC":
            folder = self.root / arm
            self.outputs(folder)
            p1.write(folder / "summary.json", diagnostic(folder))

    def outputs(self, folder):
        prompts(folder, "cd")
        lines(folder, "timing", [dict(prefill_s=1), dict(prefill_s=2)])
        (folder / "eval.log").write_text("Eval-only job finished.\n")

    def gpu(self, folder, stop, layers, plan, *, experiment):
        self.assertFalse(plan)
        self.assertEqual(experiment["timing_only"], folder.parent.name == "timing")
        self.assertEqual(experiment["config"]["log_kv_semantic_novelty_dispatch"], folder.name == "D")
        self.config = experiment["config"]
        self.calls.append(f"timing/{folder.name}" if experiment["timing_only"] else folder.name)
        self.outputs(folder)

    def check(self, folder, *unused):
        return diagnostic(folder, bad_hash=self.bad_hash, bad_ladder=self.bad_ladder, d_path="torch_no_fps",
                          seed=self.config.get("log_kv_semantic_lambda_seed", 3.5),
                          warm=self.config.get("log_kv_semantic_lambda_seed_warm"))

    def cli(self, *args, timing=True):
        if timing:
            args = ("--with-timing", *args)
        self.log = io.StringIO()
        with patch.object(sys, "argv", ["logkv_p1.py", "resume", str(self.root), *args]), \
                patch.object(p1.smoke, "gpu", self.gpu), patch.object(p1.smoke, "check", self.check), \
                redirect_stdout(self.log):
            return p1.main()

    def test_warm_pair_preserves_source_and_compares_cumulative_mass(self):
        cfg = p1.read(self.root / "run.json")
        p1.write(self.root / "run.json", dict(cfg, arms=["C", "D"], seed=3.0))
        for arm in "CD":
            folder = self.root / arm
            self.outputs(folder)
            p1.write(folder / "summary.json", diagnostic(folder, seed=3.0, d_path="torch_no_fps"))

        def snapshot():
            return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

        original = snapshot()
        target = self.root.with_name("matrix_warm1.75")
        args = ("--warm-seed", "1.75")
        with self.assertRaisesRegex(ValueError, "warm seed"):
            self.cli("--warm-seed", "0.5", timing=False)
        self.cli(*args, "--plan", timing=False)
        self.assertFalse(target.exists() or self.calls)
        self.assertEqual(self.cli(*args, timing=False), 2)  # synthetic nearest ties
        self.assertEqual(self.config["log_kv_semantic_lambda_seed_warm"], 1.75)
        self.assertIn("C/D assignments and PROD: PASS", self.log.getvalue())
        report = p1.read(target / "report.json")
        rows = report["comparison"]["rows"]
        self.assertEqual(len(rows), 15)
        layer = [r for r in rows if r["layer"] == 24]
        self.assertEqual([r["active_F"] for r in layer], [22, 22, 22])
        self.assertEqual([r["mass"] for r in layer], [32768, 65536, 98304])
        self.assertEqual([r["v_realized"]["change_pct"] for r in layer], [0, 100, 100])
        self.assertEqual(self.cli(*args, timing=False), 2)
        self.assertEqual(self.calls, ["C", "D"])
        self.assertEqual(snapshot(), original)
        with self.assertRaisesRegex(ValueError, "wrong seed_r2"):
            p1.arm_report(target / "D", "D", dict(cfg, warm_seed=2.0, seed=3.0))

    def test_legacy_resume_then_repeat(self):
        original = (self.root / "C/summary.json").read_bytes()
        self.cli("--plan")
        self.assertEqual(self.log.getvalue().count("Would run"), 5)
        self.assertFalse(self.calls or (self.root / "D").exists() or (self.root / "timing").exists())
        self.assertEqual(self.cli(), 2)
        self.assertEqual(self.calls, ["D", "timing/A", "timing/B", "timing/C", "timing/D"])
        report = p1.read(self.root / "report.json")
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["arms"]["C"]["mirror_disagreements"], 3)
        self.assertEqual(set(report["prefill_s_without_probes"]), set("ABCD"))
        self.assertEqual((self.root / "C/summary.json").read_bytes(), original)
        self.calls.clear()
        self.assertEqual(self.cli(), 2)
        self.assertFalse(self.calls)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(p1.report(self.root), 2)
        self.assertEqual(p1.read(self.root / "report.json"), report)

    def test_reuse_completed_timing(self):
        cfg = p1.read(self.root / "run.json")
        p1.write(self.root / "timing/run.json", dict(cfg, timing_only=True, shadow=False))
        self.outputs(self.root / "timing/A")
        self.assertEqual(self.cli(), 2)
        self.assertEqual(self.calls, ["D", "timing/B", "timing/C", "timing/D"])

    def test_redo_d_keeps_original_matrix_and_checks_pair_before_timing(self):
        source = self.root
        self.outputs(source / "D")
        p1.write(source / "D/summary.json", diagnostic(source / "D", bad_hash=True))
        self.outputs(source / "timing/D")
        old = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
        dest = source.with_name("matrix_torch")
        with patch.object(self, "gpu", wraps=self.gpu) as gpu:
            self.cli("--redo-d", "--plan")
            self.assertFalse(dest.exists())
            self.assertEqual(self.log.getvalue().count("Would run"), 5)
            gpu.assert_not_called()
        self.assertEqual(self.cli("--redo-d"), 2)
        self.assertEqual(self.calls, ["D", "timing/A", "timing/B", "timing/C", "timing/D"])
        out = p1.read(dest / "report.json")
        self.assertEqual(out["arms"]["D"]["paths"], {"torch_no_fps": 216})
        self.assertEqual(set(out["prefill_s_without_probes"]), set("ABCD"))
        self.calls.clear()
        self.assertEqual(self.cli("--redo-d"), 2)
        self.assertFalse(self.calls)
        self.assertEqual(old, {p: p.read_bytes() for p in source.rglob("*") if p.is_file()})

    def test_diagnose_only_affected_layers_in_separate_directory(self):
        targets = {(5, 0, 2), (10, 0, 1), (10, 0, 2)}

        def output(folder, compare):
            self.outputs(folder)
            p1.write(folder / "summary.json", diagnostic(folder))
            rows = p1.records(folder, "dispatch")
            for i, row in enumerate(rows):
                key = row["layer"], i // 3 % 2, i % 3
                if key in targets:
                    row["assignment_sha256"] = "d" * 64
                if compare and row["layer"] in (5, 10):
                    row["comparison"] = dict(torch_sha256="a" * 64, mismatches=int(key in targets),
                                             no_fps_mismatches=0)
            lines(folder, "dispatch", rows)

        def launch(folder, arm, cfg, table, *, compare_layers):
            self.assertEqual(arm, "D")
            self.assertEqual(compare_layers, [5, 10])
            self.assertEqual(table, self.root / "winner.json")
            self.assertNotEqual(folder.parent, self.root)
            self.calls.append(arm)
            output(folder, True)

        output(self.root / "D", False)
        old = (self.root / "D/dispatch.jsonl").read_bytes()
        cmd = ["logkv_p1.py", "diagnose", str(self.root)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(p1, "launch", launch), redirect_stdout(io.StringIO()):
            with patch.object(sys, "argv", [*cmd, "--plan"]):
                p1.main()
                self.assertFalse(self.calls)
            with patch.object(sys, "argv", cmd), patch.object(p1.tempfile, "mkdtemp", return_value=tmp):
                p1.main()
            report = p1.read(Path(tmp) / "comparison.json")
        self.assertEqual(self.calls, ["D"])
        self.assertEqual(report["changed_vs_D"], [])
        self.assertEqual(report["compared_batches"], 12)
        self.assertEqual(report["mismatches"], 3)
        self.assertEqual(report["no_fps_mismatches"], 0)
        self.assertTrue(all(r["torch_matches_C"] for r in report["batches"]))
        self.assertEqual((self.root / "D/dispatch.jsonl").read_bytes(), old)
        with self.assertRaisesRegex(ValueError, "C/D assignment mismatch"):
            self.cli()

    def test_pin_legacy_checkpoint_and_reject_conflicts(self):
        (self.root / "A/eval.log").write_text("Checkpoint weights: /models/step_42/lit_model.pth\n")
        with patch.dict(os.environ, EVAL_CHECKPOINT_DIR="/models"):
            self.cli("--plan")
            self.assertEqual(os.environ["EVAL_CHECKPOINT_DIR"], "/models/step_42")
            (self.root / "C/eval.log").write_text("Checkpoint weights: /models/step_43/lit_model.pth\n")
            with self.assertRaisesRegex(ValueError, "inconsistent saved checkpoints"):
                self.cli()
        self.assertFalse(self.calls)

    def test_bad_coverage_or_probe_verdict_stops_before_d(self):
        path = self.root / "C/summary.json"
        for key in ("coverage_verified", "verdict"):
            data = p1.read(path)
            data["probe"][key] = False
            p1.write(path, data)
            with self.assertRaisesRegex(ValueError, "failed routing check"):
                self.cli()
            data["probe"][key] = True
            p1.write(path, data)
        self.assertFalse(self.calls)

    def test_assignment_mismatch_stops_before_timing(self):
        self.bad_hash = True
        with self.assertRaisesRegex(ValueError, "C/D assignment mismatch"):
            self.cli()
        self.assertEqual(self.calls, ["D"])
        self.assertFalse((self.root / "timing").exists())

    def test_ladder_mismatch_stops_before_timing(self):
        self.bad_ladder = True
        with self.assertRaisesRegex(ValueError, "C/D ladder totals differ"):
            self.cli()
        self.assertEqual(self.calls, ["D"])

    def test_reject_other_disagreements(self):
        path = self.root / "C/summary.json"
        data = p1.read(path)
        data["probe"]["by_reason"] = dict(nearest_tie=2, admission=1)
        p1.write(path, data)
        with self.assertRaisesRegex(ValueError, "non-tie"):
            self.cli()
        self.assertFalse(self.calls)

    def test_reject_prompt_mismatch(self):
        prompts(self.root / "C", "ef")
        with self.assertRaisesRegex(ValueError, "prompt identity"):
            self.cli()
        self.assertFalse(self.calls)

    def test_reject_stale_calibration(self):
        path = self.root / "winner.json"
        data = p1.read(path)
        data["s_h"][0][0] += 1
        p1.write(path, data)
        with self.assertRaisesRegex(ValueError, "winner.json"):
            self.cli()
        self.assertFalse(self.calls)

    def test_incomplete_folder_is_not_overwritten(self):
        (self.root / "D").mkdir()
        with self.assertRaisesRegex(ValueError, "incomplete diagnostic"):
            self.cli()
        self.assertFalse(self.calls)
