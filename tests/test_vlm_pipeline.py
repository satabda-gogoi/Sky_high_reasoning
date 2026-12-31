"""Unit tests for SkyHighInstantClient, FlyHigh v7 zip importer, VLM export, and VLM inference."""

import io
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from sky_high_reasoning.agent.fast_vision import SkyHighInstantClient
from sky_high_reasoning.dataset.flyhigh_importer import import_flyhigh_v7_zip
from sky_high_reasoning.dataset.vlm_export import export_vlm_dataset
from sky_high_reasoning.reasoner.inference import OllamaVisionReasoner
from sky_high_reasoning.reasoner.prompt_builder import build_vlm_messages
from sky_high_reasoning.schemas import FastVisionFailure, ReasonerInput, ReasonerOutput


class _FakeHTTPResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_skyhigh_instant_client_wire_protocol():
    client = SkyHighInstantClient(
        base_url="https://example.trycloudflare.com",
        token="secret-tok",
        window_origin=lambda: (100, 50, 1000, 500),
    )
    img = Image.new("RGB", (800, 400), color=(30, 40, 50))
    captured_req = {}

    def _fake_urlopen(req, timeout=15.0):
        captured_req["url"] = req.full_url
        captured_req["headers"] = dict(req.header_items())
        return _FakeHTTPResp(json.dumps({"x": 500, "y": 250}).encode("utf-8"))

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        res = client.locate(img, "Confirm Order")

    assert res.found is True
    assert (res.x, res.y) == (600, 175)
    assert captured_req["url"] == "https://example.trycloudflare.com/ground"
    assert "Target: Click 'Confirm Order'" in captured_req["headers"]["X-prompt"]


def test_flyhigh_v7_zip_importer_and_vlm_export(tmp_path: Path):
    zpath = tmp_path / "mini_v7.zip"
    img_buf = io.BytesIO()
    Image.new("RGB", (320, 200), color=(60, 70, 80)).save(img_buf, format="WEBP")

    train_records = [
        {
            "id": "s1_0",
            "session_id": "s1",
            "app_name": "explorer.exe",
            "control_type": "MenuItemControl",
            "target_bbox_norm": [100, 50, 200, 90],
            "messages": [
                {"role": "user", "content": [{"type": "image", "image": "images/screen1.webp"}, {"type": "text", "text": "Target: Click 'View'. Return only normalized [0-1000] JSON coordinates."}]}
            ],
        },
        {
            "id": "s1_1",
            "session_id": "s1",
            "app_name": "explorer.exe",
            "control_type": "ButtonControl",
            "target_bbox_norm": [300, 50, 420, 90],
            "messages": [
                {"role": "user", "content": [{"type": "image", "image": "images/screen1.webp"}, {"type": "text", "text": "Target: Click 'Settings'. Return only normalized [0-1000] JSON coordinates."}]}
            ],
        },
    ]
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("images/screen1.webp", img_buf.getvalue())
        zf.writestr("train.jsonl", "\n".join(json.dumps(r) for r in train_records))
        zf.writestr("val.jsonl", json.dumps(train_records[0]))

    tr, va = import_flyhigh_v7_zip(zpath, images_out_dir=tmp_path / "imgs", seed=1)
    assert len(tr) >= 3
    assert len(va) >= 2
    assert tr[0]["messages"][1]["content"][0]["type"] == "image"

    stats = export_vlm_dataset(
        raw_dir=tmp_path / "no_raw",
        out_dir=tmp_path / "vlm_out",
        flyhigh_zip=zpath,
        zip_out_path=tmp_path / "pack.zip",
    )
    assert stats["train_samples"] >= 3
    assert (tmp_path / "pack.zip").exists()


def test_ollama_vision_reasoner_sends_image_and_parses_json():
    reasoner = OllamaVisionReasoner(model="qwen3-vl:2b")
    img = Image.new("RGB", (320, 200), color=(10, 20, 30))
    r_in = ReasonerInput(
        goal="Open Developer Options",
        fast_vision_failure=FastVisionFailure(query="Developer Options"),
    )
    valid_out = ReasonerOutput(
        diagnosis="hidden_in_menu",
        reasoning_brief="Click gear icon at top right.",
        status="delegate_fast_vision",
        found=True,
        next_action={"tool": "fast_vision_click", "target_queries": ["Gear icon", "Settings"]},
    )
    captured_body = {}

    def _fake_urlopen(req, timeout=45.0):
        captured_body.update(json.loads(req.data.decode("utf-8")))
        return _FakeHTTPResp(
            json.dumps({"message": {"content": valid_out.model_dump_json()}}).encode("utf-8")
        )

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        out = reasoner.reason(r_in, image=img)

    assert out.found is True
    assert out.next_action.target_queries == ["Gear icon", "Settings"]
    assert "images" in captured_body["messages"][1]
    assert len(build_vlm_messages(r_in, "images/s.webp")) == 2
