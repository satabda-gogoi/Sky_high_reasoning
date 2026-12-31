"""Unit tests for HTTPFastVisionClient, procedural dataset scale, and eval harness."""

import io
import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from sky_high_reasoning.agent.fast_vision import HTTPFastVisionClient
from sky_high_reasoning.dataset.formatter import export_chatml_splits
from sky_high_reasoning.dataset.synthesizer import generate_curriculum_pairs
from sky_high_reasoning.reasoner.eval import evaluate_val_jsonl
from sky_high_reasoning.reasoner.inference import HeuristicReasoner


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_http_fast_vision_client_parses_coords_and_threshold():
    client = HTTPFastVisionClient("http://localhost:9999/locate", confidence_threshold=0.6)
    img = Image.new("RGB", (1000, 500), color=(20, 20, 20))

    ok_payload = json.dumps(
        {"found": True, "x_norm": 0.5, "y_norm": 0.25, "confidence": 0.9, "matched_label": "Settings"}
    ).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=_FakeResponse(ok_payload)):
        res = client.locate(img, "Settings")
    assert res.found is True
    assert (res.x, res.y) == (500, 125)
    assert res.matched_label == "Settings"

    low_payload = json.dumps({"found": True, "x": 10, "y": 10, "confidence": 0.3}).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=_FakeResponse(low_payload)):
        low_res = client.locate(img, "Settings")
    assert low_res.found is False
    assert low_res.error_type == "low_confidence"


def test_procedural_dataset_uniqueness_and_eval(tmp_path: Path):
    pairs = generate_curriculum_pairs(count_per_category=100, seed=77)
    train_f, val_f = export_chatml_splits(pairs, out_dir=tmp_path, val_ratio=0.1)
    train_lines = [ln for ln in train_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_lines = [ln for ln in val_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Procedural generation should keep almost all 600 examples unique
    assert len(train_lines) + len(val_lines) >= 540

    summary = evaluate_val_jsonl(HeuristicReasoner(), val_path=val_f, max_samples=50)
    assert summary.total == len(val_lines[:50])
    assert summary.valid_json == summary.total
    assert summary.found_match >= int(summary.total * 0.7)
