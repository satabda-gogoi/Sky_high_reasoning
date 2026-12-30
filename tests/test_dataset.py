"""Unit tests for Windows UIA pruner, dataset synthesis, and ChatML formatting."""

from pathlib import Path

from sky_high_reasoning.capture.uia_inspector import prune_ui_nodes
from sky_high_reasoning.dataset.formatter import export_chatml_splits
from sky_high_reasoning.dataset.synthesizer import (
    episodes_to_training_pairs,
    generate_curriculum_pairs,
)
from sky_high_reasoning.schemas import ActiveWindowInfo, CaptureStepRecord, UIElementNode


def test_prune_ui_nodes_keeps_interactive_and_drops_empty_containers():
    nodes = [
        UIElementNode(name="", control_type="Pane", depth=1),
        UIElementNode(name="Settings", control_type="Button", depth=1),
        UIElementNode(name="Secret Item", control_type="Button", is_offscreen=True, depth=2),
    ]
    pruned = prune_ui_nodes(nodes, max_nodes=10, include_offscreen=True)
    names = [n.name for n in pruned]
    assert names == ["Settings", "Secret Item"]


def test_curriculum_covers_all_six_categories():
    pairs = generate_curriculum_pairs(count_per_category=12, seed=42)
    categories = {p.category for p in pairs}
    assert categories == {
        "hidden_in_menu",
        "scrolled_out",
        "alternate_name_needed",
        "wrong_subtree",
        "needs_drag",
        "impossible",
    }
    negatives = [p for p in pairs if p.category == "impossible"]
    assert all(p.output.found is False and p.output.status == "not_found" for p in negatives)
    drags = [p for p in pairs if p.category == "needs_drag"]
    assert all(p.output.next_action.tool == "fast_vision_drag" for p in drags)


def test_episodes_to_training_pairs_and_export(tmp_path: Path):
    ep_dir = tmp_path / "raw" / "ep_test"
    ep_dir.mkdir(parents=True)
    (ep_dir / "meta.json").write_text('{"goal": "Open Diagnostics Export"}', encoding="utf-8")

    s1 = CaptureStepRecord(
        episode_id="ep_test",
        step_index=1,
        timestamp_utc="2026-12-30T10:00:00Z",
        screenshot_path="step_001.png",
        screenshot_hash="abc123",
        active_window=ActiveWindowInfo(process_name="app.exe", title="App"),
        ui_tree=[UIElementNode(name="More Menu", control_type="MenuItem", is_expandable=True)],
        user_action_type="click_left",
        clicked_element_name="More Menu",
    )
    s2 = CaptureStepRecord(
        episode_id="ep_test",
        step_index=2,
        timestamp_utc="2026-12-30T10:00:02Z",
        screenshot_path="step_002.png",
        screenshot_hash="def456",
        active_window=ActiveWindowInfo(process_name="app.exe", title="App"),
        ui_tree=[UIElementNode(name="Diagnostics Export", control_type="MenuItem")],
        user_action_type="click_left",
        clicked_element_name="Diagnostics Export",
    )
    (ep_dir / "episode.jsonl").write_text(
        s1.model_dump_json() + "\n" + s2.model_dump_json() + "\n", encoding="utf-8"
    )

    pairs = episodes_to_training_pairs(tmp_path / "raw")
    assert len(pairs) == 1
    assert pairs[0].output.next_action.target_queries[0] == "More Menu"

    train_f, val_f = export_chatml_splits(pairs + generate_curriculum_pairs(4), tmp_path / "out")
    assert train_f.exists() and val_f.exists()
    assert train_f.stat().st_size > 0
