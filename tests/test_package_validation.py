"""
tests/test_package_validation.py

Tests for the export / verify / collect packaging pipeline.
Uses temporary directories and fake model files (no actual GPU/model loading).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import shutil
import tempfile
import zipfile
import pytest

from src.packaging.export_expert import export_expert, _compute_package_hash
from src.packaging.verify_expert_package import verify_package
from src.packaging.collect_remote_experts import collect_remote_experts, _detect_expert_type


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_model_dir(tmpdir: Path, expert: str) -> Path:
    """Create a minimal fake model directory with required files."""
    d = tmpdir / f"model_{expert}"
    d.mkdir(parents=True, exist_ok=True)

    num_labels = {"binary": 2, "cyber_context": 12, "intent_context": 22}[expert]

    (d / "config.json").write_text(
        json.dumps({"model_type": "modernbert", "num_labels": num_labels}),
        encoding="utf-8",
    )
    labels = {
        "binary":         {"phishing": 1, "legitimate": 0},
        "cyber_context":  {l: i for i, l in enumerate(["urgency", "fear", "authority_pressure",
            "trust_building", "generic_greeting", "call_to_action",
            "confidentiality_pressure", "credential_theft", "bec",
            "brand_impersonation", "sender_spoofing", "email_security_language"])},
        "intent_context": {"credential_theft": 0, "no_attack_or_unknown": 21},
    }[expert]
    (d / "label_mapping.json").write_text(json.dumps(labels), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps({"f1": 0.92}), encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizerFast"}), encoding="utf-8")
    # Fake model weight
    (d / "model.safetensors").write_bytes(b"\x00" * 16)
    (d / "artifact_manifest.json").write_text(
        json.dumps({"expert_type": expert}), encoding="utf-8"
    )
    return d


# ---------------------------------------------------------------------------
# Tests: export_expert
# ---------------------------------------------------------------------------

class TestExportExpert:

    def test_creates_zip(self, tmp_path):
        model_dir = _make_fake_model_dir(tmp_path, "binary")
        out_zip   = tmp_path / "binary.zip"
        result    = export_expert("binary", str(model_dir), str(out_zip))
        assert Path(result).exists()
        assert zipfile.is_zipfile(out_zip)

    def test_zip_contains_required_files(self, tmp_path):
        model_dir = _make_fake_model_dir(tmp_path, "binary")
        out_zip   = tmp_path / "binary.zip"
        export_expert("binary", str(model_dir), str(out_zip))
        with zipfile.ZipFile(out_zip) as zf:
            names = zf.namelist()
        assert "config.json" in names
        assert "label_mapping.json" in names
        assert "artifact_manifest.json" in names
        assert "package_hash.txt" in names

    def test_overwrite_false_raises_on_existing(self, tmp_path):
        model_dir = _make_fake_model_dir(tmp_path, "binary")
        out_zip   = tmp_path / "binary.zip"
        export_expert("binary", str(model_dir), str(out_zip))
        with pytest.raises(FileExistsError):
            export_expert("binary", str(model_dir), str(out_zip), overwrite=False)

    def test_overwrite_true_replaces(self, tmp_path):
        model_dir = _make_fake_model_dir(tmp_path, "binary")
        out_zip   = tmp_path / "binary.zip"
        export_expert("binary", str(model_dir), str(out_zip))
        export_expert("binary", str(model_dir), str(out_zip), overwrite=True)
        assert out_zip.exists()

    def test_unknown_expert_raises(self, tmp_path):
        with pytest.raises(ValueError):
            export_expert("unknown_type", str(tmp_path), str(tmp_path / "out.zip"))


# ---------------------------------------------------------------------------
# Tests: verify_expert_package (no model load)
# ---------------------------------------------------------------------------

class TestVerifyExpertPackage:

    def test_valid_package_passes(self, tmp_path):
        model_dir = _make_fake_model_dir(tmp_path, "cyber_context")
        out_zip   = tmp_path / "cyber.zip"
        export_expert("cyber_context", str(model_dir), str(out_zip))

        ok, msgs = verify_package(str(out_zip), expert="cyber_context", run_inference=False)
        fails = [m for m in msgs if m.startswith("FAIL")]
        assert not fails, f"Unexpected failures: {fails}"

    def test_missing_package_fails(self, tmp_path):
        ok, msgs = verify_package(str(tmp_path / "nonexistent.zip"), run_inference=False)
        assert not ok
        assert any("not found" in m for m in msgs)

    def test_all_experts(self, tmp_path):
        for expert in ["binary", "cyber_context", "intent_context"]:
            model_dir = _make_fake_model_dir(tmp_path, expert)
            out_zip   = tmp_path / f"{expert}.zip"
            export_expert(expert, str(model_dir), str(out_zip))
            ok, msgs = verify_package(str(out_zip), expert=expert, run_inference=False)
            fails = [m for m in msgs if m.startswith("FAIL")]
            assert not fails, f"Expert {expert} failed: {fails}"


# ---------------------------------------------------------------------------
# Tests: collect_remote_experts
# ---------------------------------------------------------------------------

class TestCollectRemoteExperts:

    def _make_zips(self, tmp_path):
        zips = []
        for expert in ["binary", "cyber_context", "intent_context"]:
            model_dir = _make_fake_model_dir(tmp_path, expert)
            out_zip   = tmp_path / f"{expert}.zip"
            export_expert(expert, str(model_dir), str(out_zip))
            zips.append(str(out_zip))
        return zips

    def test_collects_all_experts(self, tmp_path):
        zips    = self._make_zips(tmp_path)
        out_dir = tmp_path / "collected"
        result  = collect_remote_experts(zips, str(out_dir), skip_verify=True)
        assert "binary" in result
        assert "cyber_context" in result
        assert "intent_context" in result

    def test_extraction_creates_subdirs(self, tmp_path):
        zips    = self._make_zips(tmp_path)
        out_dir = tmp_path / "collected"
        collect_remote_experts(zips, str(out_dir), skip_verify=True)
        assert (out_dir / "binary_phishing_risk").exists()
        assert (out_dir / "cyber_context").exists()
        assert (out_dir / "intent_context").exists()

    def test_collection_manifest_written(self, tmp_path):
        zips    = self._make_zips(tmp_path)
        out_dir = tmp_path / "collected"
        collect_remote_experts(zips, str(out_dir), skip_verify=True)
        manifest = out_dir / "collection_manifest.json"
        assert manifest.exists()
        data = json.loads(manifest.read_text())
        assert "collected" in data

    def test_overwrite_false_skips_existing(self, tmp_path):
        zips    = self._make_zips(tmp_path)
        out_dir = tmp_path / "collected"
        collect_remote_experts(zips, str(out_dir), skip_verify=True)
        # Second call without overwrite — should not raise
        result = collect_remote_experts(zips, str(out_dir), skip_verify=True, overwrite=False)
        assert "binary" in result

    def test_detect_expert_type(self, tmp_path):
        for expert in ["binary", "cyber_context", "intent_context"]:
            model_dir = _make_fake_model_dir(tmp_path, expert)
            out_zip   = tmp_path / f"{expert}_test.zip"
            export_expert(expert, str(model_dir), str(out_zip))
            detected = _detect_expert_type(out_zip)
            assert detected == expert, f"Expected {expert}, got {detected}"
