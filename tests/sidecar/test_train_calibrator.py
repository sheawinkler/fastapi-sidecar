import importlib.util
import json
import sys
from pathlib import Path

import pytest


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _PROJECT_ROOT / "scripts" / "train_calibrator.py"


def _load_train_calibrator_module():
    spec = importlib.util.spec_from_file_location("train_calibrator_under_test", _SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_feedback(feedback_dir: Path, *, rows: int = 50, dim: int = 3) -> None:
    feedback_dir.mkdir(parents=True)
    path = feedback_dir / "2026-06-22.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for i in range(rows):
            cls = i % 2
            realized_return = 0.05 if cls else -0.05
            features = [
                float(cls),
                float(i % 5) / 5.0,
                float(i) / float(rows),
            ]
            while len(features) < dim:
                features.append(0.0)
            fh.write(
                json.dumps(
                    {
                        "features": features[:dim],
                        "realized_return": realized_return,
                    }
                )
                + "\n"
            )


def _run_train(monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    module = _load_train_calibrator_module()
    monkeypatch.setattr(sys, "argv", ["train_calibrator.py", *args])
    return int(module.main())


def test_no_update_latest_writes_holdout_manifest_without_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    feedback_dir = tmp_path / "feedback"
    out_root = tmp_path / "calibrator"
    _write_feedback(feedback_dir)

    code = _run_train(
        monkeypatch,
        "--data-dir",
        str(feedback_dir),
        "--out-root",
        str(out_root),
        "--expected-dim",
        "3",
        "--min-samples",
        "20",
        "--min-holdout-samples",
        "5",
        "--no-update-latest",
    )

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is True
    assert result["latest_updated"] is False
    assert not (out_root / "latest.json").exists()

    manifest = json.loads((Path(result["artifact_dir"]) / "manifest.json").read_text())
    assert manifest["status"] == "ok"
    assert manifest["dataset"]["train_rows"] == 40
    assert manifest["dataset"]["holdout_rows"] == 10
    assert manifest["metrics"]["score_model_accuracy_holdout"] is not None
    assert manifest["metrics"]["return_model_mae_holdout"] is not None
    assert manifest["validation"]["holdout_passed"] is True


def test_require_holdout_pass_blocks_latest_when_gate_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    feedback_dir = tmp_path / "feedback"
    out_root = tmp_path / "calibrator"
    _write_feedback(feedback_dir)

    code = _run_train(
        monkeypatch,
        "--data-dir",
        str(feedback_dir),
        "--out-root",
        str(out_root),
        "--expected-dim",
        "3",
        "--min-samples",
        "20",
        "--min-holdout-samples",
        "5",
        "--min-holdout-accuracy",
        "1.01",
        "--require-holdout-pass",
    )

    assert code == 3
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False
    assert result["latest_updated"] is False
    assert not (out_root / "latest.json").exists()

    manifest = json.loads((Path(result["artifact_dir"]) / "manifest.json").read_text())
    assert manifest["status"] == "gated_off"
    assert manifest["validation"]["holdout_passed"] is False
    assert manifest["validation"]["issues"] == ["holdout_accuracy_below_min"]


def test_publish_latest_requires_configured_holdout_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    feedback_dir = tmp_path / "feedback"
    out_root = tmp_path / "calibrator"
    _write_feedback(feedback_dir)

    code = _run_train(
        monkeypatch,
        "--data-dir",
        str(feedback_dir),
        "--out-root",
        str(out_root),
        "--expected-dim",
        "3",
        "--min-samples",
        "20",
        "--min-holdout-samples",
        "5",
        "--publish-latest",
    )

    assert code == 3
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False
    assert result["latest_updated"] is False
    assert not (out_root / "latest.json").exists()

    manifest = json.loads((Path(result["artifact_dir"]) / "manifest.json").read_text())
    assert manifest["status"] == "gated_off"
    assert manifest["validation"]["holdout_passed"] is False
    assert manifest["validation"]["issues"] == ["holdout_gate_unconfigured"]
    assert manifest["validation"]["publish_latest_requested"] is True
