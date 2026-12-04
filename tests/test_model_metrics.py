"""Algebra and held-out-data checks for the optional CPU model diagnostics."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy required for adapter diagnostics")
class AdapterMetricsTest(unittest.TestCase):
    def write_checkpoint(self, directory, tensors, config):
        header, blobs, offset = {}, [], 0
        for key, (dtype, data) in tensors.items():
            buf = data.tobytes()
            header[key] = {"shape": list(data.shape), "dtype": dtype, "data_offsets": [offset, offset + len(buf)]}
            blobs.append(buf)
            offset += len(buf)
        meta = json.dumps(header).encode()
        meta += b" " * (-len(meta) % 8)
        (directory / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(meta)) + meta + b"".join(blobs))
        (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")

    def test_exact_rectangular_matches_dense(self):
        from ptm_bench.adapter import exact_lowrank_svd
        rng = np.random.default_rng(42)
        for rows, rank, cols in [(7, 3, 5), (2, 4, 3)]:
            a, b = rng.normal(size=(rank, cols)), rng.normal(size=(rows, rank))
            s = exact_lowrank_svd(a, b, 0.75)
            dense = np.linalg.svd(0.75 * b @ a, compute_uv=False)
            np.testing.assert_allclose(s, dense[:len(s)])
            np.testing.assert_allclose(dense[len(s):], 0, atol=1e-12)

    def test_read_bfloat_and_shared_kv(self):
        from ptm_bench.adapter import audit_adapter
        data = np.diag(np.array([2, 1], dtype="<f4"))
        bf = (data.view("<u4") >> 16).astype("<u2")
        key = "model.layers.0.self_attn.k_proj."
        tensors = {key + "lora_A.weight": ("BF16", bf), key + "lora_B.weight": ("F16", np.eye(2, dtype="<f2"))}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.write_checkpoint(directory, tensors, {"r": 2, "lora_alpha": 4})
            rep = audit_adapter(directory, shared_kv_layers=[0])
        self.assertAlmostEqual(rep["stored_global_frob"], np.sqrt(20))
        self.assertAlmostEqual(rep["logical_global_frob"], np.sqrt(40))
        self.assertNotIn("v_proj", rep["projection_summary"])
        self.assertEqual(rep["logical_projection_summary"]["v_proj"]["count"], 1)
        self.assertAlmostEqual(rep["projection_summary"]["k_proj"]["mean_top1_energy_share"], 0.8)
        self.assertAlmostEqual(rep["projection_summary"]["k_proj"]["mean_stable_rank"], 1.25)

    def test_missing_factor_fails(self):
        from ptm_bench.adapter import audit_adapter
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            tensors = {"m.layer.lora_A.weight": ("F32", np.eye(2, dtype="<f4"))}
            self.write_checkpoint(directory, tensors, {"r": 2, "lora_alpha": 2})
            with self.assertRaisesRegex(ValueError, "Missing LoRA factor"):
                audit_adapter(directory)


try:
    import sklearn
except ImportError:
    sklearn = None


@unittest.skipIf(np is None or sklearn is None, "NumPy and scikit-learn required for t* probes")
class TstarTest(unittest.TestCase):
    def arrays(self):
        groups = np.repeat(np.arange(16), 2)
        y = np.tile([0, 1], 16)
        chars = 13 + groups + y
        tokens = 2 + groups % 3
        length_feats = np.column_stack((2 * chars - tokens, 3 * tokens + 4))
        full = length_feats.astype(float)
        full[:, 0] += 15 * (2 * y - 1)
        return dict(X=np.stack([length_feats, full], axis=1), char_len=chars, tok_len=tokens,
                    groups=groups, y=y, fold_id=groups % 2)

    def test_residuals_are_trained_on_train_only(self):
        from ptm_bench.probe import residualize_length
        z = np.array([[10, 4], [11, 6], [14, 5], [12, 9]])
        x = z @ np.array([[2, 3], [3, -1]]) + 8
        train, test = residualize_length(x, x[:1] + 123, z, z[:1])
        np.testing.assert_allclose(train, 0, atol=1e-10)
        np.testing.assert_allclose(test, 123)

    def test_group_disjoint_and_length_only_chance(self):
        from ptm_bench.probe import probe_tstar
        data = self.arrays()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "states.npz"
            np.savez(path, **data)
            report = probe_tstar(path)
            self.assertEqual(report["layers"][0]["length_residualized"]["auc"], 0.5)
            self.assertEqual(report["layers"][1]["length_residualized"]["auc"], 1.0)
            data["fold_id"][0] = 1 - data["fold_id"][0]
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, "group spans"):
                probe_tstar(path)
            del data["fold_id"]
            np.savez(path, **data)
            assignment = np.array(probe_tstar(path)["fold_assignment"])
            for group in np.unique(data["groups"]):
                self.assertEqual(len(set(assignment[data["groups"] == group])), 1)
