import asyncio
import contextlib
import errno
import json
import os
import sqlite3
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

import src.api.predictive_trainer as predictive_trainer
from src.api.predictive_trainer import (
    PredictiveTrainerConfig,
    PredictiveTrainerManager,
    PromotionGateBlockedError,
)

SHADOW_CORPUS_FAMILY_ID = "predictive_candidate_firehose:raw_shadow:v1"


def _runtime_shadow_payload(
    index: int,
    *,
    agent_id: str = "predictive_candidate_firehose",
    decision_id: str | None = None,
    metadata: dict[str, object] | None = None,
    include_metadata: bool = True,
    selection_reason: str | None = None,
    source: str | None = None,
) -> dict[str, object]:
    inner: dict[str, object] = {
        "agent_id": agent_id,
        "decision_id": decision_id or f"predictive_candidate_firehose:test:{index}",
    }
    if include_metadata:
        inner["metadata"] = (
            metadata
            if metadata is not None
            else {"shadow_corpus_family_id": SHADOW_CORPUS_FAMILY_ID}
        )
    if selection_reason is not None:
        inner["selection_reason"] = selection_reason
    if source is not None:
        inner["source"] = source
    return {"payload": inner}


def _write_shadow_sqlite_count(
    sqlite_path: Path,
    count: int,
    *,
    corpus_instance_id: str = "corpus-a",
    corpus_family_id: str = SHADOW_CORPUS_FAMILY_ID,
) -> None:
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(sqlite_path))
    conn.executescript(
        """
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS predictive_candidate_firehose_shadow_outcomes_stats (
            singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
            entry_count INTEGER NOT NULL DEFAULT 0,
            last_seq INTEGER NOT NULL DEFAULT 0,
            last_write_at TEXT,
            corpus_instance_id TEXT,
            corpus_created_at TEXT,
            corpus_family_id TEXT
        );
        """,
    )
    conn.execute(
        """
        INSERT OR REPLACE INTO predictive_candidate_firehose_shadow_outcomes_stats
            (
                singleton,
                entry_count,
                last_seq,
                last_write_at,
                corpus_instance_id,
                corpus_created_at,
                corpus_family_id
            )
        VALUES (1, ?, ?, '2026-04-07T00:00:00Z', ?, '2026-04-07T00:00:00Z', ?)
        """,
        (count, count, corpus_instance_id, corpus_family_id),
    )
    conn.commit()
    conn.close()


def _write_runtime_shadow_rows(
    db_path: Path,
    count: int,
    *,
    start_ms: int = 1_000,
    payloads: list[dict[str, object] | str] | None = None,
) -> None:
    if payloads is not None and len(payloads) != count:
        raise ValueError("payload count must match row count")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS telemetry_queue (
            kind TEXT NOT NULL,
            file_name TEXT NOT NULL,
            timestamp_ms INTEGER NOT NULL,
            payload_json TEXT
        )
        """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS telemetry_queue_file_name_timestamp_idx
        ON telemetry_queue(file_name, timestamp_ms DESC)
        """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS telemetry_queue_kind_timestamp_idx
        ON telemetry_queue(kind, timestamp_ms DESC)
        """)
    conn.execute("DELETE FROM telemetry_queue")
    rows = []
    for idx in range(count):
        payload = (
            payloads[idx] if payloads is not None else _runtime_shadow_payload(idx)
        )
        payload_json = payload if isinstance(payload, str) else json.dumps(payload)
        rows.append(
            (
                "memmcp_runtime_blob:arena",
                f"arena__outcomes__predictive_candidate_firehose_{idx}.json",
                start_ms + idx,
                payload_json,
            )
        )
    conn.executemany(
        """
        INSERT INTO telemetry_queue (kind, file_name, timestamp_ms, payload_json)
        VALUES (?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()


def _append_runtime_shadow_row(
    db_path: Path,
    *,
    index: int,
    timestamp_ms: int,
    payload: dict[str, object] | str,
) -> None:
    payload_json = payload if isinstance(payload, str) else json.dumps(payload)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        INSERT INTO telemetry_queue (kind, file_name, timestamp_ms, payload_json)
        VALUES (?, ?, ?, ?)
        """,
        (
            "memmcp_runtime_blob:arena",
            f"arena__outcomes__predictive_candidate_firehose_{index}.json",
            timestamp_ms,
            payload_json,
        ),
    )
    conn.commit()
    conn.close()


def _write_active_training_artifact(
    config: PredictiveTrainerConfig,
    *,
    raw_shadow_entry_count: int,
    shadow_rows: int | None = None,
    rows: int | None = None,
    corpus_instance_id: str = "corpus-a",
    corpus_family_id: str = SHADOW_CORPUS_FAMILY_ID,
    corpus_last_seq: int | None = None,
) -> None:
    config.training_path.write_text(
        json.dumps(
            {
                "training": {
                    "rows": rows if rows is not None else raw_shadow_entry_count,
                    "shadow_rows": (
                        shadow_rows
                        if shadow_rows is not None
                        else raw_shadow_entry_count
                    ),
                    "raw_shadow_entry_count": raw_shadow_entry_count,
                    "shadow_corpus_instance_id": corpus_instance_id,
                    "shadow_corpus_family_id": corpus_family_id,
                    "shadow_corpus_entry_count": raw_shadow_entry_count,
                    "shadow_corpus_last_seq": (
                        raw_shadow_entry_count
                        if corpus_last_seq is None
                        else corpus_last_seq
                    ),
                    "shadow_corpus_durability_state": "durable_local_only",
                },
                "validation": {
                    "positive_rows": 10,
                    "negative_rows": 5,
                    "trained_at": "2026-04-08T00:00:00Z",
                },
            }
        ),
        encoding="utf-8",
    )


def _write_completed_manifest(
    config: PredictiveTrainerConfig,
    *,
    run_id: str,
    raw_shadow_entry_count: int,
    shadow_corpus_instance_id: str,
    shadow_corpus_family_id: str = SHADOW_CORPUS_FAMILY_ID,
    shadow_corpus_last_seq: int | None = None,
) -> None:
    run_dir = config.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    last_seq = (
        raw_shadow_entry_count
        if shadow_corpus_last_seq is None
        else shadow_corpus_last_seq
    )
    payload = {
        "run_id": run_id,
        "status": "completed",
        "requested_by": "scheduler_row_threshold",
        "started_at": "2026-04-07T00:00:00Z",
        "raw_shadow_entry_count": raw_shadow_entry_count,
        "shadow_corpus_instance_id": shadow_corpus_instance_id,
        "shadow_corpus_family_id": shadow_corpus_family_id,
        "shadow_corpus_last_seq": last_seq,
        "candidate_model": {
            "raw_shadow_entry_count": raw_shadow_entry_count,
            "shadow_corpus_entry_count": raw_shadow_entry_count,
            "shadow_corpus_instance_id": shadow_corpus_instance_id,
            "shadow_corpus_family_id": shadow_corpus_family_id,
            "shadow_corpus_last_seq": last_seq,
        },
        "promotion": {"state": "gated_off"},
    }
    (run_dir / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")


def _make_config(tmp_path: Path) -> PredictiveTrainerConfig:
    algo_repo = tmp_path / "algo"
    (algo_repo / "logs/analysis/predictive_entry").mkdir(parents=True, exist_ok=True)
    (algo_repo / "logs/analysis/monte_carlo").mkdir(parents=True, exist_ok=True)
    (algo_repo / "logs/index").mkdir(parents=True, exist_ok=True)
    (algo_repo / "logs/run_context").mkdir(parents=True, exist_ok=True)
    return PredictiveTrainerConfig(
        algo_repo_dir=algo_repo,
        data_dir=tmp_path / "sidecar_data",
        train_interval_secs=600,
        scheduler_poll_secs=30,
        scheduler_enabled=False,
        scheduler_config_source="test_disabled",
        scheduler_disabled_reason="test_fixture_disabled",
        auto_promote=True,
        relaunch_enabled=True,
        python_bin="python3",
        train_timeout_secs=1800,
        min_new_shadow_rows_to_trigger=100,
        max_staleness_secs=3600,
        stale_running_grace_secs=3600,
        positive_share_collapse_tolerance=0.05,
        calibration_mae_degradation_factor=1.25,
        p_positive_brier_degradation_factor=1.25,
        shadow_max_raw_entries=1000,
        shadow_snapshot_tmpdir=tmp_path / "shadow_snapshots",
    )


def test_from_env_accepts_numeric_truthy_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    algo_repo = tmp_path / "algo"
    algo_repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ALGO_REPO_DIR", str(algo_repo))
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ENABLED", "1")
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_AUTO_PROMOTE", "yes")
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_RELAUNCH_ENABLED", "on")
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_POLL_SECS", "45")
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_MIN_NEW_SHADOW_ROWS", "125")
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_SHADOW_MAX_RAW_ENTRIES", "0")
    monkeypatch.setenv(
        "PREDICTIVE_TRAIN_ENABLE_SHADOW_OUTCOME_SOL_REGIME_FEATURES", "true"
    )
    monkeypatch.setenv(
        "SIDECAR_PREDICTIVE_SHADOW_SNAPSHOT_TMPDIR",
        str(tmp_path / "shadow_snapshots"),
    )

    config = PredictiveTrainerConfig.from_env(tmp_path / "data")

    assert config.scheduler_enabled is True
    assert config.scheduler_config_source == "env_enabled"
    assert config.scheduler_disabled_reason is None
    assert config.auto_promote is True
    assert config.relaunch_enabled is True
    assert config.scheduler_poll_secs == 45
    assert config.min_new_shadow_rows_to_trigger == 125
    assert config.shadow_max_raw_entries is None
    assert config.shadow_snapshot_tmpdir == (tmp_path / "shadow_snapshots").resolve()
    assert config.enable_shadow_outcome_sol_regime_features is True


def test_from_env_uses_deploy_trigger_min_delta_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    algo_repo = tmp_path / "algo"
    algo_repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ALGO_REPO_DIR", str(algo_repo))
    monkeypatch.delenv("SIDECAR_PREDICTIVE_TRAINER_MIN_NEW_SHADOW_ROWS", raising=False)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_TRIGGER_MIN_DELTA", "25000")

    config = PredictiveTrainerConfig.from_env(tmp_path / "data")

    assert config.min_new_shadow_rows_to_trigger == 25000


def test_from_env_min_new_shadow_rows_overrides_deploy_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    algo_repo = tmp_path / "algo"
    algo_repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ALGO_REPO_DIR", str(algo_repo))
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_MIN_NEW_SHADOW_ROWS", "50000")
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_TRIGGER_MIN_DELTA", "25000")

    config = PredictiveTrainerConfig.from_env(tmp_path / "data")

    assert config.min_new_shadow_rows_to_trigger == 50000


def test_from_env_can_disable_shadow_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    algo_repo = tmp_path / "algo"
    algo_repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ALGO_REPO_DIR", str(algo_repo))
    monkeypatch.setenv("SIDECAR_PREDICTIVE_SHADOW_ARCHIVE_ENABLED", "false")

    config = PredictiveTrainerConfig.from_env(tmp_path / "data")

    assert config.shadow_archive_enabled is False


def test_from_env_defaults_to_runtime_analytics_without_shadow_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    algo_repo = tmp_path / "algo"
    algo_repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ALGO_REPO_DIR", str(algo_repo))
    monkeypatch.delenv("PREDICTIVE_SHADOW_SOURCE", raising=False)
    monkeypatch.delenv("SIDECAR_PREDICTIVE_SHADOW_ARCHIVE_ENABLED", raising=False)
    monkeypatch.delenv("PREDICTIVE_SHADOW_ARCHIVE_ENABLED", raising=False)

    config = PredictiveTrainerConfig.from_env(tmp_path / "data")

    assert config.shadow_source == "runtime_analytics"
    assert (
        config.runtime_analytics_db_path
        == predictive_trainer.DEFAULT_RUNTIME_ANALYTICS_DB
    )
    assert config.shadow_archive_enabled is False


def test_from_env_allows_explicit_local_sqlite_shadow_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    algo_repo = tmp_path / "algo"
    algo_repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ALGO_REPO_DIR", str(algo_repo))
    monkeypatch.setenv("PREDICTIVE_SHADOW_SOURCE", "sqlite")

    config = PredictiveTrainerConfig.from_env(tmp_path / "data")

    assert config.shadow_source == "local_sqlite"


def test_from_env_allows_disabling_train_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    algo_repo = tmp_path / "algo"
    algo_repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ALGO_REPO_DIR", str(algo_repo))
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_TIMEOUT_SECS", "0")

    config = PredictiveTrainerConfig.from_env(tmp_path / "data")

    assert config.train_timeout_secs is None


def test_from_env_defaults_to_long_train_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    algo_repo = tmp_path / "algo"
    algo_repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ALGO_REPO_DIR", str(algo_repo))
    monkeypatch.delenv("SIDECAR_PREDICTIVE_TRAINER_TIMEOUT_SECS", raising=False)

    config = PredictiveTrainerConfig.from_env(tmp_path / "data")

    assert config.train_timeout_secs == 200_000


def test_from_env_enforces_minimum_positive_train_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    algo_repo = tmp_path / "algo"
    algo_repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ALGO_REPO_DIR", str(algo_repo))
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_TIMEOUT_SECS", "12")

    config = PredictiveTrainerConfig.from_env(tmp_path / "data")

    assert config.train_timeout_secs == 300


def test_from_env_enforces_minimum_stale_running_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    algo_repo = tmp_path / "algo"
    algo_repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ALGO_REPO_DIR", str(algo_repo))
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_STALE_RUNNING_GRACE_SECS", "12")

    config = PredictiveTrainerConfig.from_env(tmp_path / "data")

    assert config.stale_running_grace_secs == 300


def test_from_env_defaults_scheduler_enabled_when_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    algo_repo = tmp_path / "algo"
    algo_repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ALGO_REPO_DIR", str(algo_repo))
    monkeypatch.delenv("SIDECAR_PREDICTIVE_TRAINER_ENABLED", raising=False)
    monkeypatch.delenv("SIDECAR_GUIDANCE", raising=False)

    config = PredictiveTrainerConfig.from_env(tmp_path / "data")

    assert config.scheduler_enabled is True
    assert config.scheduler_config_source == "default_enabled"
    assert config.scheduler_disabled_reason is None


def test_from_env_reports_disabled_reason_when_guidance_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    algo_repo = tmp_path / "algo"
    algo_repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ALGO_REPO_DIR", str(algo_repo))
    monkeypatch.setenv("SIDECAR_PREDICTIVE_TRAINER_ENABLED", "0")
    monkeypatch.setenv("SIDECAR_GUIDANCE", "1")

    config = PredictiveTrainerConfig.from_env(tmp_path / "data")

    assert config.scheduler_enabled is False
    assert config.scheduler_config_source == "env_disabled"
    assert (
        config.scheduler_disabled_reason
        == "scheduler_explicitly_disabled_while_guidance_enabled"
    )


def test_evaluate_candidate_accepts_improvement(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 100,
        "shadow_rows": 90,
        "positive_rows": 60,
        "negative_rows": 40,
        "calibration_global_mae_sol": 0.8,
        "p_positive_after_cost_brier": 0.2,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.6,
            "tradeability_head_brier": {"p_positive_after_cost": 0.18},
        }
    }
    candidate_attestation = {
        "training": {"rows": 120, "shadow_rows": 110},
        "validation": {"positive_rows": 78, "negative_rows": 42},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is True
    assert result["issues"] == []


def test_evaluate_candidate_blocks_shadow_outcome_sol_regime_research_only(
    tmp_path: Path,
):
    config = replace(
        _make_config(tmp_path),
        enable_shadow_outcome_sol_regime_features=True,
    )
    manager = PredictiveTrainerManager(config)
    active = {
        "training_rows": 100,
        "shadow_rows": 90,
        "positive_rows": 60,
        "negative_rows": 40,
        "calibration_global_mae_sol": 0.8,
        "p_positive_after_cost_brier": 0.2,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.6,
            "tradeability_head_brier": {"p_positive_after_cost": 0.18},
        }
    }
    candidate_attestation = {
        "training": {"rows": 120, "shadow_rows": 110},
        "validation": {"positive_rows": 78, "negative_rows": 42},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is False
    assert result["primary_issue"] == "shadow_outcome_sol_regime_features_research_only"
    assert result["shadow_outcome_sol_regime_features_research_only"] is True
    assert result["runtime_feature_parity_required_before_promotion"] is True


def test_evaluate_candidate_rejects_beyond_additive_tolerance(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 100,
        "shadow_rows": 90,
        "positive_rows": 60,
        "negative_rows": 40,
        "calibration_global_mae_sol": 0.005373277756584471,
        "p_positive_after_cost_brier": 0.14706820121183797,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.0055,
            "tradeability_head_brier": {"p_positive_after_cost": 0.1505},
        }
    }
    candidate_attestation = {
        "training": {"rows": 120, "shadow_rows": 110},
        "validation": {"positive_rows": 68, "negative_rows": 52},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is False
    assert "global_mae_not_additive" in result["issues"]
    assert "p_positive_brier_not_additive" in result["issues"]
    assert "no_quality_metric_improved" in result["issues"]


def test_evaluate_candidate_accepts_additive_near_equivalent_quality(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 100,
        "shadow_rows": 90,
        "positive_rows": 60,
        "negative_rows": 40,
        "calibration_global_mae_sol": 0.0055925215025914325,
        "p_positive_after_cost_brier": 0.14589883301739492,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.005604304687079369,
            "tradeability_head_brier": {"p_positive_after_cost": 0.1473472660146796},
        }
    }
    candidate_attestation = {
        "training": {"rows": 120, "shadow_rows": 110},
        "validation": {"positive_rows": 70, "negative_rows": 50},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is True
    assert result["issues"] == []
    assert result["global_mae_additive_tolerance_sol"] == pytest.approx(
        active["calibration_global_mae_sol"] * 0.01
    )
    assert result["p_positive_brier_additive_tolerance"] == pytest.approx(
        0.0015
    )


def test_evaluate_candidate_accepts_one_metric_gain_without_quality_drift(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 100,
        "shadow_rows": 90,
        "positive_rows": 60,
        "negative_rows": 40,
        "calibration_global_mae_sol": 0.8,
        "p_positive_after_cost_brier": 0.2,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.82,
            "tradeability_head_brier": {"p_positive_after_cost": 0.18},
        }
    }
    candidate_attestation = {
        "training": {"rows": 120, "shadow_rows": 110},
        "validation": {"positive_rows": 78, "negative_rows": 42},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is True
    assert result["issues"] == []


def test_evaluate_candidate_rejects_degraded_metric_despite_other_gain(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 100,
        "shadow_rows": 90,
        "positive_rows": 60,
        "negative_rows": 40,
        "calibration_global_mae_sol": 0.8,
        "p_positive_after_cost_brier": 0.2,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 1.01,
            "tradeability_head_brier": {"p_positive_after_cost": 0.18},
        }
    }
    candidate_attestation = {
        "training": {"rows": 120, "shadow_rows": 110},
        "validation": {"positive_rows": 78, "negative_rows": 42},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is False
    assert result["issues"] == ["global_mae_degraded"]


def test_evaluate_candidate_waives_row_counts_for_non_comparable_runtime_corpus(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 100,
        "shadow_rows": 90,
        "positive_rows": 60,
        "negative_rows": 40,
        "calibration_global_mae_sol": 0.8,
        "p_positive_after_cost_brier": 0.2,
        "shadow_corpus_instance_id": "legacy-sqlite-corpus",
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.7,
            "tradeability_head_brier": {"p_positive_after_cost": 0.18},
        }
    }
    candidate_attestation = {
        "training": {
            "rows": 80,
            "shadow_rows": 70,
            "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
        },
        "validation": {"positive_rows": 65, "negative_rows": 35},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is True
    assert result["issues"] == []
    assert result["row_count_gates_comparable"] is False
    assert result["row_count_gate_waived_issues"] == [
        "training_rows_not_improved",
        "shadow_rows_not_improved",
    ]
    assert result["row_count_gate_waiver_reason"] == (
        "non_comparable_corpus_quality_gate_clean_with_metric_gain"
    )


def test_evaluate_candidate_reports_source_regime_shift_without_gate_issue(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 100,
        "shadow_rows": 90,
        "executed_rows": 10,
        "positive_rows": 60,
        "negative_rows": 40,
        "calibration_global_mae_sol": 0.8,
        "p_positive_after_cost_brier": 0.2,
        "source_provenance_class_counts_shadow": {"yellowstone_authoritative": 90},
        "source_provenance_class_counts_executed": {"yellowstone_authoritative": 10},
        "yellowstone_authoritative_shadow_rows": 90,
        "yellowstone_authoritative_executed_rows": 10,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.7,
            "tradeability_head_brier": {"p_positive_after_cost": 0.18},
        }
    }
    candidate_attestation = {
        "training": {"rows": 120, "shadow_rows": 110, "executed_rows": 10},
        "validation": {"positive_rows": 78, "negative_rows": 42},
        "source_provenance_class_counts_shadow": {
            "yellowstone_authoritative": 40,
            "mixed_event_flow": 70,
        },
        "source_provenance_class_counts_executed": {
            "yellowstone_authoritative": 2,
            "mixed_event_flow": 8,
        },
        "yellowstone_authoritative_shadow_rows": 40,
        "yellowstone_authoritative_executed_rows": 2,
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is True
    assert result["issues"] == []
    diagnostic = result["source_regime_diagnostic"]
    assert diagnostic["diagnostic_only"] is True
    assert diagnostic["source_regime_shift"] is True
    assert diagnostic["interpretation"] == "candidate_source_mix_degraded_vs_active"
    assert diagnostic["active"]["regime"] == "yellowstone_authoritative"
    assert diagnostic["candidate"]["regime"] == "mixed_source"
    assert diagnostic["yellowstone_total_share_delta"] == -0.65


def test_evaluate_candidate_waives_row_counts_for_advanced_same_corpus_quality_gain(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 24_437,
        "shadow_rows": 24_050,
        "positive_rows": 14_931,
        "negative_rows": 9_506,
        "calibration_global_mae_sol": 0.005605071021983755,
        "p_positive_after_cost_brier": 0.14667613903679572,
        "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
        "raw_shadow_entry_count": 121_493,
        "shadow_corpus_last_seq": 1_779_898_596_730,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.005465926229890883,
            "tradeability_head_brier": {"p_positive_after_cost": 0.11171112941904222},
        }
    }
    candidate_attestation = {
        "training": {
            "rows": 584,
            "shadow_rows": 197,
            "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
            "raw_shadow_entry_count": 121_755,
            "shadow_corpus_last_seq": 1_779_899_948_346,
        },
        "validation": {"positive_rows": 391, "negative_rows": 193},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is True
    assert result["issues"] == []
    assert result["row_count_gates_comparable"] is True
    assert result["same_corpus_advanced"] is True
    assert result["row_count_gate_waived_issues"] == [
        "training_rows_not_improved",
        "shadow_rows_not_improved",
    ]
    assert result["row_count_gate_waiver_reason"] == (
        "same_corpus_advanced_quality_gate_clean_with_metric_gain"
    )


def test_evaluate_candidate_waives_same_corpus_row_gate_for_one_gain_no_drift(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 1000,
        "shadow_rows": 800,
        "positive_rows": 600,
        "negative_rows": 400,
        "calibration_global_mae_sol": 0.8,
        "p_positive_after_cost_brier": 0.2,
        "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
        "raw_shadow_entry_count": 1000,
        "shadow_corpus_last_seq": 1000,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.7,
            "tradeability_head_brier": {"p_positive_after_cost": 0.2},
        }
    }
    candidate_attestation = {
        "training": {
            "rows": 120,
            "shadow_rows": 70,
            "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
            "raw_shadow_entry_count": 1100,
            "shadow_corpus_last_seq": 1100,
        },
        "validation": {"positive_rows": 72, "negative_rows": 48},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is True
    assert result["same_corpus_advanced"] is True
    assert result["row_count_gate_waived_issues"] == [
        "training_rows_not_improved",
        "shadow_rows_not_improved",
    ]
    assert result["issues"] == []


def test_evaluate_candidate_keeps_same_corpus_row_gate_without_quality_gain(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 1000,
        "shadow_rows": 800,
        "positive_rows": 600,
        "negative_rows": 400,
        "calibration_global_mae_sol": 0.8,
        "p_positive_after_cost_brier": 0.2,
        "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
        "raw_shadow_entry_count": 1000,
        "shadow_corpus_last_seq": 1000,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.8,
            "tradeability_head_brier": {"p_positive_after_cost": 0.2},
        }
    }
    candidate_attestation = {
        "training": {
            "rows": 120,
            "shadow_rows": 70,
            "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
            "raw_shadow_entry_count": 1100,
            "shadow_corpus_last_seq": 1100,
        },
        "validation": {"positive_rows": 72, "negative_rows": 48},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is False
    assert result["same_corpus_advanced"] is True
    assert result["row_count_gate_waived_issues"] == []
    assert result["issues"] == [
        "training_rows_not_improved",
        "shadow_rows_not_improved",
    ]


def test_evaluate_candidate_ignores_roundoff_only_quality_gain(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 550,
        "shadow_rows": 12,
        "positive_rows": 170,
        "negative_rows": 380,
        "calibration_global_mae_sol": 0.004723806778869837,
        "p_positive_after_cost_brier": 0.12494738877842083,
        "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
        "raw_shadow_entry_count": 1_000_000,
        "shadow_corpus_last_seq": 1_000_000,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.004723806778869837,
            "tradeability_head_brier": {
                "p_positive_after_cost": 0.12494738877842078
            },
        }
    }
    candidate_attestation = {
        "training": {
            "rows": 550,
            "shadow_rows": 12,
            "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
            "raw_shadow_entry_count": 1_100_000,
            "shadow_corpus_last_seq": 1_100_000,
        },
        "validation": {"positive_rows": 170, "negative_rows": 380},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is False
    assert result["same_corpus_advanced"] is True
    assert result["row_count_gate_waived_issues"] == []
    assert result["row_count_gate_waiver_reason"] is None
    assert result["issues"] == [
        "training_rows_not_improved",
        "shadow_rows_not_improved",
    ]


def test_evaluate_candidate_waives_bounded_representative_live_row_gate(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 71_361,
        "shadow_rows": 70_975,
        "positive_rows": 46_459,
        "negative_rows": 24_902,
        "calibration_global_mae_sol": 0.0055025894001330235,
        "p_positive_after_cost_brier": 0.14995488094947076,
        "shadow_corpus_instance_id": "runtime_analytics:/Volumes/wd_black/runtime.noindex/algotrader/runtime_analytics.sqlite",
        "raw_shadow_entry_count": 268_662,
        "shadow_corpus_last_seq": 1_780_560_127_406,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.00556872201994025,
            "tradeability_head_brier": {"p_positive_after_cost": 0.14944504767942696},
        }
    }
    candidate_attestation = {
        "training": {
            "rows": 6_980,
            "shadow_rows": 6_593,
            "shadow_corpus_instance_id": "runtime_analytics:/Volumes/wd_black/runtime.noindex/algotrader/runtime_analytics.sqlite",
            "raw_shadow_entry_count": 270_589,
            "shadow_corpus_last_seq": 1_780_566_467_063,
        },
        "validation": {"positive_rows": 4_220, "negative_rows": 2_760},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is True
    assert result["issues"] == []
    assert result["row_count_gate_waived_issues"] == [
        "training_rows_not_improved",
        "shadow_rows_not_improved",
    ]
    assert result["row_count_gate_waiver_reason"] == (
        "same_corpus_advanced_quality_gate_clean_with_metric_gain"
    )


def test_evaluate_candidate_requires_quality_gain_to_waive_non_comparable_rows(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 100,
        "shadow_rows": 90,
        "positive_rows": 60,
        "negative_rows": 40,
        "calibration_global_mae_sol": 0.8,
        "p_positive_after_cost_brier": 0.2,
        "shadow_corpus_instance_id": "legacy-sqlite-corpus",
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.8,
            "tradeability_head_brier": {"p_positive_after_cost": 0.2},
        }
    }
    candidate_attestation = {
        "training": {
            "rows": 80,
            "shadow_rows": 70,
            "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
        },
        "validation": {"positive_rows": 65, "negative_rows": 35},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is False
    assert result["row_count_gates_comparable"] is False
    assert "row_count_regression_without_mae_improvement" in result["issues"]
    assert "row_count_regression_without_brier_improvement" in result["issues"]


def test_evaluate_candidate_rejects_positive_share_collapse(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 100,
        "shadow_rows": 90,
        "positive_rows": 70,
        "negative_rows": 30,
    }
    candidate_model = {"calibration": {}}
    candidate_attestation = {
        "training": {"rows": 120, "shadow_rows": 110},
        "validation": {"positive_rows": 50, "negative_rows": 70},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is False
    assert result["positive_share_collapsed"] is True
    assert result["positive_share_collapse_waived"] is False
    assert "positive_share_collapsed" in result["issues"]


def test_evaluate_candidate_waives_positive_share_collapse_for_stale_same_corpus(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 100,
        "shadow_rows": 90,
        "positive_rows": 70,
        "negative_rows": 30,
        "raw_shadow_entry_count": 1_000,
        "shadow_corpus_last_seq": 10_000,
        "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
        "calibration_global_mae_sol": 0.0055,
        "p_positive_after_cost_brier": 0.148,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.0053,
            "tradeability_head_brier": {"p_positive_after_cost": 0.155},
        }
    }
    candidate_attestation = {
        "training": {
            "rows": 140,
            "shadow_rows": 130,
            "raw_shadow_entry_count": 2_500,
            "shadow_corpus_last_seq": 20_000,
            "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
        },
        "validation": {"positive_rows": 48, "negative_rows": 72},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is True
    assert result["same_corpus_advanced"] is True
    assert result["same_corpus_materially_advanced"] is True
    assert result["positive_share_collapsed"] is True
    assert result["positive_share_collapse_waived"] is True
    assert (
        result["positive_share_collapse_waiver_reason"]
        == "same_corpus_materially_advanced_mae_improved_not_degraded"
    )
    assert "positive_share_collapsed" not in result["issues"]


def test_evaluate_candidate_keeps_positive_share_gate_when_brier_degraded(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    active = {
        "training_rows": 100,
        "shadow_rows": 90,
        "positive_rows": 70,
        "negative_rows": 30,
        "raw_shadow_entry_count": 1_000,
        "shadow_corpus_last_seq": 10_000,
        "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
        "calibration_global_mae_sol": 0.0055,
        "p_positive_after_cost_brier": 0.148,
    }
    candidate_model = {
        "calibration": {
            "global_mae_sol": 0.0053,
            "tradeability_head_brier": {"p_positive_after_cost": 0.20},
        }
    }
    candidate_attestation = {
        "training": {
            "rows": 140,
            "shadow_rows": 130,
            "raw_shadow_entry_count": 2_500,
            "shadow_corpus_last_seq": 20_000,
            "shadow_corpus_instance_id": "runtime_analytics:/tmp/runtime.sqlite",
        },
        "validation": {"positive_rows": 48, "negative_rows": 72},
    }

    result = manager._evaluate_candidate(
        active=active,
        candidate_model=candidate_model,
        candidate_attestation=candidate_attestation,
    )

    assert result["ok"] is False
    assert result["positive_share_collapsed"] is True
    assert result["positive_share_collapse_waived"] is False
    assert "positive_share_collapsed" in result["issues"]
    assert "p_positive_brier_degraded" in result["issues"]


def test_build_attestation_carries_provenance_summary(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    candidate_model_path = tmp_path / "model_candidate.json"
    candidate_model_path.write_text(
        json.dumps(
            {
                "version": "predictive-entry-v12.2",
                "trained_at": "2026-04-08T00:00:00Z",
                "data_quality": {
                    "row_count": 12,
                    "positive_net_sol_count": 8,
                    "negative_net_sol_count": 4,
                },
                "executed_data_quality": {"row_count": 2},
                "shadow_data_quality": {"row_count": 10},
                "training_window": {
                    "rows": 12,
                    "executed_rows": 2,
                    "shadow_rows": 10,
                    "excluded_invalid_target_rows": {"executed": 0, "shadow": 0},
                },
                "source_provenance_class_counts_shadow": {
                    "yellowstone_authoritative": 9
                },
                "source_provenance_class_counts_executed": {
                    "yellowstone_authoritative": 2
                },
                "yellowstone_authoritative_shadow_rows": 9,
                "yellowstone_authoritative_executed_rows": 2,
                "mixed_event_flow_shadow_rows": 1,
                "legacy_or_unattributed_rows": 3,
                "selected_shadow_row_count": 10,
                "selected_executed_row_count": 2,
                "selected_total_training_rows": 12,
                "raw_shadow_entry_count": 222,
                "executed_prior_audit": [
                    {
                        "timestamp": "2026-04-06T18:19:35.789997Z",
                        "mint": "mint-a",
                        "source_provenance_class": "yellowstone_authoritative",
                        "strategy_family": "EVENT_FLOW_ACCELERATION",
                        "exit_policy": "fast_fee_clear_lock",
                        "net_sol": 0.003054,
                        "exit_reason": "trailing_stop_loss",
                    }
                ],
                "positive_negative_split_by_provenance": {
                    "shadow": {
                        "yellowstone_authoritative": {
                            "positives": 7,
                            "negatives": 2,
                            "total": 9,
                            "positive_rate": 0.7777,
                        }
                    }
                },
                "event_policy_provenance_executed_priors": {
                    "ignition|fast_fee_clear_lock|yellowstone_authoritative": {
                        "sample_count": 2,
                        "effective_sample_count": 5.0,
                        "realized_prior_sample_sufficient": False,
                    }
                },
                "realized_prior_sample_sufficient": {
                    "threshold_effective_sample_count": 20.0,
                    "by_event_policy_provenance": {
                        "ignition|fast_fee_clear_lock|yellowstone_authoritative": False
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    attestation = manager._build_attestation(
        candidate_model_path=candidate_model_path,
        dataset_path=tmp_path / "dataset.jsonl",
        dataset_summary={
            "ok": True,
            "rows": 12,
            "quality_gates": {},
            "summary": "summary",
        },
        dataset_summary_path=tmp_path / "dataset_summary.json",
        candidate_output_hint=tmp_path / "candidate.json",
    )

    assert attestation["yellowstone_authoritative_shadow_rows"] == 9
    assert attestation["mixed_event_flow_shadow_rows"] == 1
    assert (
        attestation["event_policy_provenance_executed_priors"][
            "ignition|fast_fee_clear_lock|yellowstone_authoritative"
        ]["effective_sample_count"]
        == 5.0
    )
    assert attestation["training"]["raw_shadow_entry_count"] == 222
    assert attestation["training"]["selected_shadow_row_count"] == 10
    assert attestation["training"]["selected_executed_row_count"] == 2
    assert attestation["training"]["selected_total_training_rows"] == 12
    assert attestation["executed_prior_audit"][0]["mint"] == "mint-a"


def test_active_artifacts_carry_compact_source_regime(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.config.training_path.write_text(
        json.dumps(
            {
                "training": {"rows": 12, "shadow_rows": 10, "executed_rows": 2},
                "validation": {
                    "positive_rows": 8,
                    "negative_rows": 4,
                    "trained_at": "2026-04-08T00:00:00Z",
                },
            }
        ),
        encoding="utf-8",
    )
    manager.config.model_path.write_text(
        json.dumps(
            {
                "source_provenance_class_counts_shadow": {
                    "yellowstone_authoritative": 9,
                    "mixed_event_flow": 1,
                },
                "source_provenance_class_counts_executed": {
                    "yellowstone_authoritative": 2
                },
                "yellowstone_authoritative_shadow_rows": 9,
                "yellowstone_authoritative_executed_rows": 2,
                "mixed_event_flow_shadow_rows": 1,
                "legacy_or_unattributed_rows": 0,
            }
        ),
        encoding="utf-8",
    )

    active = manager._active_artifacts()
    compact = manager._compact_active_model_payload(active)

    assert active["source_regime"]["regime"] == "mixed_source"
    assert active["source_regime"]["yellowstone_total_share"] == 0.916667
    assert compact["source_provenance_class_counts_shadow"] == {
        "yellowstone_authoritative": 9,
        "mixed_event_flow": 1,
    }
    assert compact["source_regime"]["source_health_state"] == (
        "not_reported_by_trainer_artifacts"
    )


@pytest.mark.asyncio
async def test_start_run_prevents_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 150)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()
    started = asyncio.Event()
    release = asyncio.Event()

    async def _fake_run_cycle(
        *, run_id: str, requested_by: str, auto_promote: bool | None
    ) -> None:
        started.set()
        await release.wait()

    monkeypatch.setattr(manager, "_run_cycle", _fake_run_cycle)

    first = await manager.start_run(requested_by="manual", auto_promote=None)
    await asyncio.wait_for(started.wait(), timeout=1.0)
    second = await manager.start_run(requested_by="manual", auto_promote=None)

    assert first["status"] == "started"
    assert second["status"] == "already_running"
    assert second["run_id"] == first["run_id"]

    release.set()
    await asyncio.wait_for(manager._current_task, timeout=1.0)


def test_scheduler_trigger_prefers_row_threshold(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager._write_scheduler_state(
        {
            "last_run_id": "run-old",
            "last_requested_by": "scheduler_interval",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_interval",
            "last_trigger_shadow_entry_count": 40,
        }
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 150)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    trigger = manager._scheduler_trigger_payload()

    assert trigger["should_start"] is True
    assert trigger["requested_by"] == "scheduler_row_threshold"
    assert trigger["new_shadow_rows_since_trigger"] == 110
    assert trigger["row_threshold_reached"] is True


def test_scheduler_trigger_uses_runtime_analytics_shadow_source(tmp_path: Path):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
    )
    manager = PredictiveTrainerManager(config)
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 999)
    _write_runtime_shadow_rows(runtime_db, 260)
    _write_active_training_artifact(config, raw_shadow_entry_count=120)
    manager._write_scheduler_state(
        {
            "last_run_id": "run-old",
            "last_requested_by": "scheduler_interval",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_interval",
            "last_trigger_shadow_entry_count": 100,
        }
    )
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    trigger = manager._scheduler_trigger_payload()

    assert trigger["shadow_index_source"] == "runtime_analytics"
    assert trigger["current_shadow_entry_count"] == 260
    assert trigger["shadow_index_last_seq"] == 1259
    assert trigger["new_shadow_rows_since_trigger"] == 160
    assert trigger["should_start"] is True
    assert trigger["requested_by"] == "scheduler_row_threshold"
    assert trigger["row_threshold_reached"] is True


def test_runtime_analytics_v1_identity_excludes_noncanonical_rows(tmp_path: Path):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    payloads = [
        _runtime_shadow_payload(0),
        _runtime_shadow_payload(1, include_metadata=False),
        _runtime_shadow_payload(
            2,
            metadata={
                "shadow_corpus_family_id": None,
                "alpha_autoresearch_v2_physical_outcome": None,
            },
        ),
        _runtime_shadow_payload(
            3,
            decision_id="predictive_candidate_firehose_alpha_v2:historical-3",
        ),
        _runtime_shadow_payload(
            4,
            metadata={
                "shadow_corpus_family_id": "predictive_candidate_firehose:raw_shadow:v2"
            },
        ),
        _runtime_shadow_payload(
            5,
            metadata={
                "shadow_corpus_family_id": SHADOW_CORPUS_FAMILY_ID,
                "alpha_autoresearch_v2_physical_outcome": {"proof": "dedicated"},
            },
        ),
        "{not-valid-json",
        _runtime_shadow_payload(
            7,
            agent_id="alpha_v2_physical_research",
            metadata={
                "shadow_corpus_family_id": SHADOW_CORPUS_FAMILY_ID,
                "selection_reason": "predictive_candidate_firehose",
                "source": "predictive_candidate_firehose",
            },
            selection_reason="predictive_candidate_firehose",
            source="predictive_candidate_firehose",
        ),
    ]
    _write_runtime_shadow_rows(runtime_db, len(payloads), payloads=payloads)

    stats = predictive_trainer._read_runtime_shadow_stats(runtime_db)

    assert stats["shadow_index_probe_state"] == "available"
    assert stats["shadow_index_count_error"] is None
    assert stats["current_shadow_entry_count"] == 1
    assert stats["shadow_corpus_created_at"] == "1970-01-01T00:00:01Z"
    assert stats["shadow_index_last_seq"] == 1000
    assert stats["shadow_corpus_last_seq"] == 1000
    assert stats["shadow_index_last_write_at"] == "1970-01-01T00:00:01Z"


def test_runtime_analytics_alpha_rows_do_not_advance_incremental_sequence(
    tmp_path: Path,
):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    _write_runtime_shadow_rows(runtime_db, 3)
    initial = predictive_trainer._read_runtime_shadow_stats(runtime_db)
    _append_runtime_shadow_row(
        runtime_db,
        index=10,
        timestamp_ms=3000,
        payload=_runtime_shadow_payload(
            10,
            agent_id="alpha_v2_physical_research",
            metadata={
                "shadow_corpus_family_id": SHADOW_CORPUS_FAMILY_ID,
                "selection_reason": "predictive_candidate_firehose",
                "source": "predictive_candidate_firehose",
            },
            selection_reason="predictive_candidate_firehose",
            source="predictive_candidate_firehose",
        ),
    )

    after_alpha = predictive_trainer._read_runtime_shadow_stats(runtime_db, initial)

    assert after_alpha["shadow_index_incremental"] is True
    assert after_alpha["shadow_index_incremental_delta_count"] == 0
    assert after_alpha["current_shadow_entry_count"] == 3
    assert after_alpha["shadow_index_last_seq"] == 1002

    _append_runtime_shadow_row(
        runtime_db,
        index=11,
        timestamp_ms=2000,
        payload=_runtime_shadow_payload(11),
    )
    after_canonical = predictive_trainer._read_runtime_shadow_stats(
        runtime_db, after_alpha
    )

    assert after_canonical["shadow_index_incremental"] is True
    assert after_canonical["shadow_index_incremental_base_count"] == 3
    assert after_canonical["shadow_index_incremental_delta_count"] == 1
    assert after_canonical["current_shadow_entry_count"] == 4
    assert after_canonical["shadow_index_last_seq"] == 2000


def test_runtime_analytics_selector_recount_is_deferred_until_async_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
        scheduler_enabled=True,
        scheduler_config_source="test_enabled",
        scheduler_disabled_reason=None,
    )
    old_instance_id = (
        f"runtime_analytics:{runtime_db}#selector="
        f"{SHADOW_CORPUS_FAMILY_ID}:runtime_sql_selector:v1"
    )
    _write_runtime_shadow_rows(runtime_db, 3)
    _write_completed_manifest(
        config,
        run_id="run-pre-selector",
        raw_shadow_entry_count=1,
        shadow_corpus_instance_id=old_instance_id,
        shadow_corpus_last_seq=1000,
    )
    runtime_stat = runtime_db.stat()
    config.scheduler_state_path.parent.mkdir(parents=True, exist_ok=True)
    config.scheduler_state_path.write_text(
        json.dumps(
            {
                "current_shadow_entry_count": 99,
                "shadow_corpus_created_at": "1970-01-01T00:00:01Z",
                "shadow_corpus_family_id": SHADOW_CORPUS_FAMILY_ID,
                "shadow_corpus_instance_id": old_instance_id,
                "shadow_corpus_last_seq": 9000,
                "shadow_index_count_refreshed_at": predictive_trainer._utc_iso(),
                "shadow_index_last_seq": 9000,
                "shadow_index_mtime_ns": runtime_stat.st_mtime_ns,
                "shadow_index_probe_state": "available",
                "shadow_index_size_bytes": runtime_stat.st_size,
                "shadow_index_source": "runtime_analytics",
            }
        ),
        encoding="utf-8",
    )

    read_calls: list[Path] = []
    real_reader = predictive_trainer._read_runtime_shadow_stats

    def tracked_reader(path: Path, cached=None):
        read_calls.append(path)
        return real_reader(path, cached)

    monkeypatch.setattr(
        predictive_trainer,
        "_read_runtime_shadow_stats",
        tracked_reader,
    )

    manager = PredictiveTrainerManager(config)

    assert read_calls == []
    cached = manager._shadow_index_stats_cache
    assert cached["shadow_corpus_instance_id"] == old_instance_id
    assert cached["shadow_index_probe_state"] == "stale_cached"
    assert cached["shadow_index_probe_error"] == "shadow_corpus_identity_mismatch"

    async def start_and_stop() -> None:
        await manager.start()
        try:
            assert read_calls == [runtime_db]
            refreshed = manager._shadow_index_stats_cache
            assert refreshed["shadow_index_incremental"] is False
            assert refreshed["current_shadow_entry_count"] == 3
            assert refreshed["shadow_index_last_seq"] == 1002
            assert refreshed["shadow_corpus_instance_id"] == (
                predictive_trainer._runtime_shadow_corpus_instance_id(runtime_db)
            )
            assert (
                predictive_trainer.RUNTIME_ANALYTICS_PREDICTIVE_V1_SELECTOR_FINGERPRINT
                in str(refreshed["shadow_corpus_instance_id"])
            )
            default_state = manager._default_scheduler_state()
            assert default_state["last_trigger_reason"] == "bootstrap_current_shadow_index"
            assert default_state["last_trigger_shadow_entry_count"] == 3
            assert manager._latest_completed_shadow_baseline(refreshed) == (None, None)
        finally:
            await manager.shutdown()

    asyncio.run(start_and_stop())


def test_disabled_scheduler_start_keeps_runtime_stats_cache_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
        scheduler_enabled=False,
        scheduler_config_source="test_disabled",
        scheduler_disabled_reason="test_fixture_disabled",
    )
    _write_runtime_shadow_rows(runtime_db, 3)

    read_calls: list[Path] = []
    real_reader = predictive_trainer._read_runtime_shadow_stats

    def tracked_reader(path: Path, cached=None):
        read_calls.append(path)
        return real_reader(path, cached)

    monkeypatch.setattr(
        predictive_trainer,
        "_read_runtime_shadow_stats",
        tracked_reader,
    )
    manager = PredictiveTrainerManager(config)

    async def start_and_stop():
        await manager.start()
        try:
            return manager.health_payload()
        finally:
            await manager.shutdown()

    health = asyncio.run(start_and_stop())

    assert read_calls == []
    assert health["scheduler_enabled"] is False
    assert health["scheduler_runtime"]["scheduler_task_state"] == "disabled"
    assert health["scheduler_trigger"]["should_start"] is False


@pytest.mark.parametrize(
    ("cached_source", "cached_instance", "expected_error"),
    [
        ("sqlite_stats", None, "shadow_index_source_mismatch"),
        (
            "runtime_analytics",
            "runtime_analytics:/tmp/old.sqlite#selector=legacy",
            "shadow_corpus_identity_mismatch",
        ),
    ],
)
def test_disabled_runtime_snapshots_reject_incompatible_cached_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cached_source: str,
    cached_instance: str | None,
    expected_error: str,
):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
        scheduler_enabled=False,
        scheduler_config_source="test_disabled",
        scheduler_disabled_reason="test_fixture_disabled",
    )
    config.scheduler_state_path.parent.mkdir(parents=True, exist_ok=True)
    config.scheduler_state_path.write_text(
        json.dumps(
            {
                "current_shadow_entry_count": 385605,
                "shadow_index_source": cached_source,
                "shadow_corpus_instance_id": cached_instance,
                "shadow_index_count_refreshed_at": "2026-04-07T00:00:00Z",
                "shadow_index_probe_state": "available",
            }
        ),
        encoding="utf-8",
    )
    _write_runtime_shadow_rows(runtime_db, 3)

    read_calls: list[Path] = []
    real_reader = predictive_trainer._read_runtime_shadow_stats

    def tracked_reader(path: Path, cached=None):
        read_calls.append(path)
        return real_reader(path, cached)

    monkeypatch.setattr(
        predictive_trainer,
        "_read_runtime_shadow_stats",
        tracked_reader,
    )
    manager = PredictiveTrainerManager(config)

    async def start_and_stop():
        await manager.start()
        try:
            return manager.health_payload()
        finally:
            await manager.shutdown()

    health = asyncio.run(start_and_stop())

    assert read_calls == []
    assert health["current_shadow_entry_count"] == 0
    assert health["scheduler_trigger"]["shadow_index_source"] == "runtime_analytics"
    assert health["scheduler_trigger"]["shadow_corpus_instance_id"] == (
        predictive_trainer._runtime_shadow_corpus_instance_id(runtime_db)
    )
    assert health["shadow_index_probe_state"] == "stale_cached"
    assert health["shadow_index_probe_error"] == expected_error


def test_scheduler_startup_coalesces_runtime_recount_across_training_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
        scheduler_enabled=True,
        scheduler_config_source="test_enabled",
        scheduler_disabled_reason=None,
        scheduler_poll_secs=3600,
        max_staleness_secs=1,
    )
    _write_runtime_shadow_rows(runtime_db, 3)
    _write_completed_manifest(
        config,
        run_id="run-stale",
        raw_shadow_entry_count=1,
        shadow_corpus_instance_id=(
            predictive_trainer._runtime_shadow_corpus_instance_id(runtime_db)
        ),
        shadow_corpus_last_seq=1000,
    )

    read_calls: list[Path] = []
    real_reader = predictive_trainer._read_runtime_shadow_stats

    def tracked_reader(path: Path, cached=None):
        read_calls.append(path)
        return real_reader(path, cached)

    monkeypatch.setattr(
        predictive_trainer,
        "_read_runtime_shadow_stats",
        tracked_reader,
    )

    manager = PredictiveTrainerManager(config)
    cycle_entered = threading.Event()
    cycle_release = threading.Event()

    def run_cycle_stub(*, run_id: str, requested_by: str, auto_promote: bool | None):
        manager._ensure_shadow_index_stats_cache_fresh_sync()
        cycle_entered.set()
        cycle_release.wait(timeout=5.0)

    monkeypatch.setattr(manager, "_run_cycle_sync", run_cycle_stub)

    async def start_and_stop() -> None:
        await manager.start()
        try:
            for _ in range(100):
                if cycle_entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert cycle_entered.is_set()
            assert manager._scheduler_cycle_ok_count == 1
            assert read_calls == [runtime_db]
        finally:
            cycle_release.set()
            await manager.shutdown()

    asyncio.run(start_and_stop())


@pytest.mark.asyncio
async def test_snapshot_loop_retries_scheduler_after_initial_start_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
        scheduler_enabled=True,
        scheduler_config_source="test_enabled",
        scheduler_disabled_reason=None,
        scheduler_poll_secs=3600,
    )
    _write_runtime_shadow_rows(runtime_db, 1)
    manager = PredictiveTrainerManager(config)
    manager._snapshot_refresh_secs = 0.01
    ensure_calls = 0
    real_ensure = manager._ensure_shadow_index_stats_cache_fresh

    async def flaky_ensure() -> dict[str, object]:
        nonlocal ensure_calls
        ensure_calls += 1
        if ensure_calls == 1:
            raise RuntimeError("transient startup refresh failure")
        return await real_ensure()

    monkeypatch.setattr(manager, "_ensure_shadow_index_stats_cache_fresh", flaky_ensure)

    try:
        with pytest.raises(RuntimeError, match="transient startup refresh failure"):
            await manager.start()
        for _ in range(100):
            if manager._scheduler_task is not None:
                break
            await asyncio.sleep(0.01)
        assert ensure_calls >= 2
        assert manager._snapshot_task is not None
        assert manager._scheduler_task is not None
        assert not manager._scheduler_task.done()
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_runtime_cache_refreshes_when_only_wal_sidecar_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
        scheduler_poll_secs=3600,
    )
    _write_runtime_shadow_rows(runtime_db, 3)

    writer = sqlite3.connect(str(runtime_db))
    manager: PredictiveTrainerManager | None = None
    try:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        writer.execute("PRAGMA wal_autocheckpoint=0")

        read_calls: list[Path] = []
        real_reader = predictive_trainer._read_runtime_shadow_stats

        def tracked_reader(path: Path, cached=None):
            read_calls.append(path)
            return real_reader(path, cached)

        monkeypatch.setattr(
            predictive_trainer,
            "_read_runtime_shadow_stats",
            tracked_reader,
        )
        manager = PredictiveTrainerManager(config)

        first = await manager._ensure_shadow_index_stats_cache_fresh()
        assert first["current_shadow_entry_count"] == 3
        assert read_calls == [runtime_db]
        main_stat_before = runtime_db.stat()

        writer.execute(
            """
            INSERT INTO telemetry_queue (kind, file_name, timestamp_ms, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                "memmcp_runtime_blob:arena",
                "arena__outcomes__predictive_candidate_firehose_3.json",
                2000,
                json.dumps(_runtime_shadow_payload(3)),
            ),
        )
        writer.commit()

        main_stat_after = runtime_db.stat()
        assert main_stat_after.st_size == main_stat_before.st_size
        assert main_stat_after.st_mtime_ns == main_stat_before.st_mtime_ns
        wal_path = Path(f"{runtime_db}-wal")
        assert wal_path.exists()
        assert wal_path.stat().st_size > 0

        refreshed = await manager._ensure_shadow_index_stats_cache_fresh()

        assert read_calls == [runtime_db, runtime_db]
        assert refreshed["current_shadow_entry_count"] == 4
        assert refreshed["shadow_index_wal_size_bytes"] > 0

        restored_manager = PredictiveTrainerManager(config)
        try:
            restored = restored_manager._shadow_index_stats_cache
            assert restored["shadow_index_wal_size_bytes"] == refreshed[
                "shadow_index_wal_size_bytes"
            ]
            assert restored["shadow_index_wal_mtime_ns"] == refreshed[
                "shadow_index_wal_mtime_ns"
            ]
        finally:
            await restored_manager.shutdown()
    finally:
        if manager is not None:
            await manager.shutdown()
        writer.close()


def test_runtime_alpha_rows_do_not_affect_schedule_lag_or_freshness(tmp_path: Path):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
        min_new_shadow_rows_to_trigger=1,
    )
    payloads = [
        _runtime_shadow_payload(0),
        _runtime_shadow_payload(1, include_metadata=False),
        _runtime_shadow_payload(
            2,
            agent_id="alpha_v2_physical_research",
            selection_reason="predictive_candidate_firehose",
            source="predictive_candidate_firehose",
        ),
        _runtime_shadow_payload(
            3,
            decision_id="predictive_candidate_firehose_alpha_v2:historical-3",
        ),
        _runtime_shadow_payload(
            4,
            metadata={
                "shadow_corpus_family_id": "predictive_candidate_firehose:raw_shadow:v2"
            },
        ),
        _runtime_shadow_payload(
            5,
            metadata={
                "shadow_corpus_family_id": SHADOW_CORPUS_FAMILY_ID,
                "alpha_autoresearch_v2_physical_outcome": True,
            },
        ),
    ]
    _write_runtime_shadow_rows(runtime_db, len(payloads), payloads=payloads)
    manager = PredictiveTrainerManager(config)
    stats = manager._refresh_shadow_index_stats_cache_sync()
    instance_id = str(stats["shadow_corpus_instance_id"])
    _write_active_training_artifact(
        config,
        raw_shadow_entry_count=1,
        corpus_instance_id=instance_id,
        corpus_last_seq=1000,
    )
    manager._write_scheduler_state(
        {
            "last_run_id": None,
            "last_requested_by": "scheduler_row_threshold",
            "last_run_started_at": predictive_trainer._utc_iso(),
            "last_trigger_reason": "scheduler_row_threshold",
            "last_trigger_shadow_entry_count": 1,
            "shadow_index_source": "runtime_analytics",
            "shadow_corpus_instance_id": instance_id,
        }
    )

    trigger = manager._scheduler_trigger_payload()
    freshness = manager._freshness_payload()

    assert trigger["current_shadow_entry_count"] == 1
    assert trigger["shadow_index_last_seq"] == 1000
    assert trigger["new_shadow_rows_since_trigger"] == 0
    assert trigger["shadow_row_lag_vs_active_model"] == 0
    assert trigger["should_start"] is False
    assert trigger["reason"] == "active_model_superset_same_family"
    assert freshness["current_shadow_entry_count"] == 1
    assert freshness["shadow_row_lag_vs_active_model"] == 0
    assert freshness["model_freshness_state"] == "current"


def test_runtime_analytics_shadow_stats_refresh_uses_cached_increment(
    tmp_path: Path,
):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
    )
    runtime_instance_id = predictive_trainer._runtime_shadow_corpus_instance_id(
        runtime_db
    )
    config.scheduler_state_path.parent.mkdir(parents=True, exist_ok=True)
    config.scheduler_state_path.write_text(
        json.dumps(
            {
                "current_shadow_entry_count": 3,
                "shadow_corpus_created_at": "1970-01-01T00:00:01Z",
                "shadow_corpus_family_id": SHADOW_CORPUS_FAMILY_ID,
                "shadow_corpus_instance_id": runtime_instance_id,
                "shadow_corpus_last_seq": 1002,
                "shadow_index_count_refreshed_at": "2026-04-07T00:00:00Z",
                "shadow_index_last_seq": 1002,
                "shadow_index_probe_state": "available",
                "shadow_index_source": "runtime_analytics",
            }
        ),
        encoding="utf-8",
    )
    _write_runtime_shadow_rows(runtime_db, 5)

    manager = PredictiveTrainerManager(config)
    payload = manager._refresh_shadow_index_stats_cache_sync()

    assert payload["shadow_index_source"] == "runtime_analytics"
    assert payload["shadow_index_incremental"] is True
    assert payload["shadow_index_incremental_base_count"] == 3
    assert payload["shadow_index_incremental_delta_count"] == 2
    assert payload["current_shadow_entry_count"] == 5
    assert payload["shadow_index_last_seq"] == 1004


def test_runtime_analytics_source_ignores_stale_cached_sqlite_count(tmp_path: Path):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
        scheduler_enabled=True,
        scheduler_config_source="test_enabled",
        scheduler_disabled_reason=None,
    )
    config.scheduler_state_path.parent.mkdir(parents=True, exist_ok=True)
    config.scheduler_state_path.write_text(
        json.dumps(
            {
                "current_shadow_entry_count": 385605,
                "shadow_index_source": "sqlite_stats",
                "shadow_index_count_refreshed_at": "2026-04-07T00:00:00Z",
                "shadow_index_probe_state": "available",
            }
        ),
        encoding="utf-8",
    )
    _write_runtime_shadow_rows(runtime_db, 333)

    manager = PredictiveTrainerManager(config)
    payload = manager.health_payload()

    assert payload["shadow_source"] == "runtime_analytics"
    assert payload["shadow_stats_path"] == str(runtime_db)
    assert payload["shadow_index_path"] == str(runtime_db)
    assert payload["shadow_index_legacy_path"] is None
    assert payload["shadow_duckdb_path"] is None
    assert payload["shadow_local_paths_active"] is False
    assert payload["shadow_local_sqlite_path"] == str(config.shadow_sqlite_path)
    assert payload["current_shadow_entry_count"] == 333
    assert payload["scheduler_trigger"]["shadow_index_source"] == "runtime_analytics"


def test_runtime_analytics_scheduler_baseline_ignores_legacy_counts(tmp_path: Path):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
        min_new_shadow_rows_to_trigger=10,
    )
    runtime_instance_id = predictive_trainer._runtime_shadow_corpus_instance_id(
        runtime_db
    )
    _write_runtime_shadow_rows(runtime_db, 60)
    _write_active_training_artifact(
        config,
        raw_shadow_entry_count=380,
        corpus_instance_id="legacy-sqlite-corpus",
    )
    _write_completed_manifest(
        config,
        run_id="run-runtime",
        raw_shadow_entry_count=40,
        shadow_corpus_instance_id=runtime_instance_id,
        shadow_corpus_last_seq=1039,
    )
    manager = PredictiveTrainerManager(config)
    manager._write_scheduler_state(
        {
            "last_run_id": "run-runtime",
            "last_requested_by": "scheduler_row_threshold",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_row_threshold",
            "last_trigger_shadow_entry_count": 385,
            "shadow_index_source": "runtime_analytics",
            "shadow_corpus_instance_id": runtime_instance_id,
        }
    )
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    trigger = manager._scheduler_trigger_payload()

    assert trigger["shadow_index_source"] == "runtime_analytics"
    assert trigger["current_shadow_entry_count"] == 60
    assert trigger["active_model_raw_shadow_entry_count"] == 380
    assert trigger["active_model_shadow_count_comparable"] is False
    assert trigger["last_trigger_shadow_entry_count"] == 40
    assert (
        trigger["last_trigger_shadow_entry_count_source"]
        == "latest_completed_same_shadow_corpus"
    )
    assert trigger["effective_trigger_shadow_entry_count"] == 40
    assert trigger["new_shadow_rows_since_effective_baseline"] == 20
    assert trigger["row_threshold_reached"] is True
    assert trigger["should_start"] is True
    assert trigger["requested_by"] == "scheduler_row_threshold"


def test_python_cmd_forces_unbuffered_python(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))

    cmd = manager._python_cmd(Path("/tmp/example.py"), "--flag", "value")

    assert cmd == ["python3", "-u", "/tmp/example.py", "--flag", "value"]


def test_read_json_retries_resource_deadlock_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "model.json"
    path.write_text('{"ok": true}', encoding="utf-8")
    real_read_text = Path.read_text
    attempts = {"count": 0}

    def _flaky_read_text(self: Path, *args, **kwargs):
        if self == path and attempts["count"] < 2:
            attempts["count"] += 1
            raise OSError(errno.EDEADLK, "Resource deadlock avoided")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _flaky_read_text)

    assert predictive_trainer._read_json(path) == {"ok": True}
    assert attempts["count"] == 2


def test_scheduler_runtime_payload_reports_dead_scheduler_task(tmp_path: Path):
    config = replace(
        _make_config(tmp_path),
        scheduler_enabled=True,
        scheduler_config_source="test_enabled",
        scheduler_disabled_reason=None,
    )
    manager = PredictiveTrainerManager(config)

    async def _failed_task() -> asyncio.Task:
        async def _boom() -> None:
            raise RuntimeError("scheduler died")

        task = asyncio.create_task(_boom())
        await asyncio.sleep(0)
        return task

    manager._scheduler_task = asyncio.run(_failed_task())

    payload = manager._scheduler_runtime_payload()

    assert payload["scheduler_task_state"] == "done"
    assert payload["scheduler_task_done"] is True
    assert payload["scheduler_task_cancelled"] is False
    assert payload["scheduler_task_exception_type"] == "RuntimeError"
    assert payload["scheduler_task_exception_message"] == "scheduler died"


def test_active_artifacts_degrades_when_model_read_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.config.model_path.write_text('{"ok": true}', encoding="utf-8")
    real_read_json = predictive_trainer._read_json

    def _flaky_read_json(path: Path):
        if path == manager.config.model_path:
            raise OSError(errno.EDEADLK, "Resource deadlock avoided")
        return real_read_json(path)

    monkeypatch.setattr(predictive_trainer, "_read_json", _flaky_read_json)

    payload = manager._active_artifacts()

    assert payload["raw_shadow_entry_count"] == 0
    assert payload["trained_at"] is None
    assert payload["model_read_error"]["type"] == "OSError"
    assert "Resource deadlock avoided" in payload["model_read_error"]["message"]


def test_scheduler_trigger_skips_auto_retrain_when_active_model_covers_current_same_family(
    tmp_path: Path,
):
    config = _make_config(tmp_path)
    manager = PredictiveTrainerManager(config)
    _write_active_training_artifact(
        config,
        raw_shadow_entry_count=200,
        shadow_rows=120,
        rows=125,
        corpus_instance_id="historical-corpus-a",
    )
    manager._write_scheduler_state(
        {
            "last_run_id": "run-old",
            "last_requested_by": "scheduler_interval",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_interval",
            "last_trigger_shadow_entry_count": 150,
        }
    )
    _write_shadow_sqlite_count(
        manager.config.shadow_sqlite_path,
        200,
        corpus_instance_id="recovered-corpus-b",
    )
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    trigger = manager._scheduler_trigger_payload()

    assert trigger["should_start"] is False
    assert trigger["reason"] == "active_model_superset_same_family"
    assert trigger["active_model_raw_shadow_entry_count"] == 200
    assert trigger["effective_trigger_shadow_entry_count"] == 200
    assert trigger["new_shadow_rows_since_effective_baseline"] == 0
    assert trigger["corpus_advanced_beyond_active_model"] is False
    assert trigger["shadow_corpus_consistency_state"] == "recreated"
    assert (
        trigger["shadow_corpus_compatibility_state"]
        == "compatible_same_family_active_superset"
    )
    assert trigger["shadow_corpus_integrity_reason"] is None


def test_scheduler_trigger_uses_max_staleness_when_active_model_lags_current_corpus(
    tmp_path: Path,
):
    config = _make_config(tmp_path)
    manager = PredictiveTrainerManager(config)
    _write_active_training_artifact(
        config, raw_shadow_entry_count=170, shadow_rows=110, rows=115
    )
    manager._write_scheduler_state(
        {
            "last_run_id": "run-old",
            "last_requested_by": "scheduler_interval",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_interval",
            "last_trigger_shadow_entry_count": 195,
        }
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 200)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    trigger = manager._scheduler_trigger_payload()

    assert trigger["should_start"] is True
    assert trigger["requested_by"] == "scheduler_max_staleness"
    assert trigger["reason"] == "max_staleness"
    assert trigger["row_threshold_reached"] is False
    assert trigger["max_staleness_reached"] is True
    assert trigger["shadow_row_lag_vs_active_model"] == 30
    assert trigger["corpus_advanced_beyond_active_model"] is True
    assert (
        trigger["shadow_corpus_compatibility_state"]
        == "compatible_same_family_current_superset"
    )


def test_scheduler_trigger_holds_only_on_incompatible_family(tmp_path: Path):
    config = _make_config(tmp_path)
    manager = PredictiveTrainerManager(config)
    _write_active_training_artifact(
        config,
        raw_shadow_entry_count=170,
        shadow_rows=110,
        rows=115,
        corpus_instance_id="historical-corpus-a",
        corpus_family_id="predictive_candidate_firehose:raw_shadow:v2",
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 200)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    trigger = manager._scheduler_trigger_payload()

    assert trigger["should_start"] is False
    assert trigger["reason"] == "shadow_corpus_integrity_hold"
    assert trigger["shadow_corpus_consistency_state"] == "recreated"
    assert trigger["shadow_corpus_compatibility_state"] == "incompatible_family"
    assert (
        trigger["shadow_corpus_integrity_reason"]
        == "current_corpus_family_differs_from_active_model"
    )


def test_scheduler_trigger_uses_max_staleness_when_row_threshold_not_met(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager._write_scheduler_state(
        {
            "last_run_id": "run-old",
            "last_requested_by": "scheduler_interval",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_interval",
            "last_trigger_shadow_entry_count": 50,
        }
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 80)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    trigger = manager._scheduler_trigger_payload()

    assert trigger["should_start"] is True
    assert trigger["requested_by"] == "scheduler_max_staleness"
    assert trigger["reason"] == "max_staleness"
    assert trigger["max_staleness_reached"] is True
    assert trigger["new_shadow_rows_since_trigger"] == 30
    assert trigger["row_threshold_reached"] is False


def test_scheduler_trigger_recovers_from_terminal_manifest_stale_task(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 220)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()
    run_id = "run-stale-terminal"
    manager._active_run_id = run_id
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "completed",
            "raw_shadow_entry_count": 100,
        },
    )

    class _NeverDoneTask:
        def done(self) -> bool:
            return False

    manager._current_task = _NeverDoneTask()
    manager._write_scheduler_state(
        {
            "last_run_id": run_id,
            "last_requested_by": "scheduler_interval",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_interval",
            "last_trigger_shadow_entry_count": 100,
        }
    )

    trigger = manager._scheduler_trigger_payload()

    assert manager._current_task is None
    assert manager._active_run_id is None
    assert trigger["should_start"] is True
    assert trigger["requested_by"] == "scheduler_row_threshold"
    assert trigger["stale_running_state"] is True
    assert trigger["stale_reason"] == "terminal_manifest_without_lock"


def test_reconcile_clears_terminal_manifest_stale_lock_without_live_task(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-terminal-stale-lock"
    manager._active_run_id = run_id
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "completed",
            "started_at": "2026-04-07T00:00:00Z",
            "completed_at": "2026-04-07T00:01:00Z",
        },
    )
    manager.config.lock_path.parent.mkdir(parents=True, exist_ok=True)
    manager.config.lock_path.write_text(
        json.dumps({"run_id": run_id, "started_at": "2026-04-07T00:00:00Z"}),
        encoding="utf-8",
    )

    reconciliation = manager._reconcile_run_state()

    assert reconciliation["stale_running_state"] is True
    assert (
        reconciliation["stale_reason"]
        == "terminal_manifest_with_stale_lock_without_live_task"
    )
    assert manager._active_run_id is None
    assert not manager.config.lock_path.exists()


def test_reconcile_marks_running_manifest_without_lock_failed(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-manifest-only"
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "running",
            "started_at": "2026-04-07T00:00:00Z",
        },
    )

    reconciliation = manager._reconcile_run_state()
    manifest = manager._read_manifest(run_id)

    assert reconciliation["stale_running_state"] is True
    assert reconciliation["stale_reason"] == "running_manifest_without_lock"
    assert manifest["status"] == "failed"
    assert manifest["error"]["type"] == "StaleRunState"


def test_reconcile_marks_running_manifest_with_stale_lock_failed(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-stale-lock"
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "running",
            "started_at": "2026-04-07T00:00:00Z",
        },
    )
    manager.config.lock_path.parent.mkdir(parents=True, exist_ok=True)
    manager.config.lock_path.write_text(
        json.dumps({"run_id": run_id, "started_at": "2026-04-07T00:00:00Z"}),
        encoding="utf-8",
    )

    reconciliation = manager._reconcile_run_state()
    manifest = manager._read_manifest(run_id)

    assert reconciliation["stale_running_state"] is True
    assert (
        reconciliation["stale_reason"]
        == "running_manifest_with_stale_lock_without_live_task"
    )
    assert manifest["status"] == "failed"
    assert manifest["error"]["type"] == "StaleRunState"
    assert manifest["error"]["reason"] == reconciliation["stale_reason"]
    assert not manager.config.lock_path.exists()


def test_reconcile_preserves_running_manifest_with_live_external_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-live-external"
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "running",
            "started_at": "2026-04-07T00:00:00Z",
        },
    )
    manager.config.lock_path.parent.mkdir(parents=True, exist_ok=True)
    manager.config.lock_path.write_text(
        json.dumps({"run_id": run_id, "started_at": "2026-04-07T00:00:00Z"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        manager, "_trainer_process_alive_for_run", lambda candidate: candidate == run_id
    )

    reconciliation = manager._reconcile_run_state()
    manifest = manager._read_manifest(run_id)

    assert reconciliation["stale_running_state"] is False
    assert reconciliation["external_running_state"] is True
    assert reconciliation["stale_reason"] == "running_manifest_has_live_trainer_process"
    assert manager._active_run_id == run_id
    assert manager.is_running() is True
    assert manifest["status"] == "running"
    assert manager.config.lock_path.exists()


def test_reconcile_holds_recent_artifact_progress_instead_of_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(
        replace(_make_config(tmp_path), stale_running_grace_secs=3600)
    )
    run_id = "run-recent-artifact"
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "running",
            "started_at": "2026-04-07T00:00:00Z",
            "stage": "train",
            "stage_updated_at": "2026-04-07T00:00:00Z",
        },
    )
    run_dir = manager._run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "model_candidate.json").write_text("{}", encoding="utf-8")
    manager.config.lock_path.parent.mkdir(parents=True, exist_ok=True)
    manager.config.lock_path.write_text(
        json.dumps({"run_id": run_id, "started_at": "2026-04-07T00:00:00Z"}),
        encoding="utf-8",
    )
    now = predictive_trainer._utc_now()
    monkeypatch.setattr(predictive_trainer, "_utc_now", lambda: now)
    monkeypatch.setattr(
        manager,
        "_trainer_process_alive_for_run",
        lambda candidate: False,
    )

    reconciliation = manager._reconcile_run_state()
    manifest = manager._read_manifest(run_id)

    assert reconciliation["stale_running_state"] is False
    assert reconciliation["external_running_state"] is True
    assert (
        reconciliation["stale_reason"]
        == "running_manifest_has_recent_artifact_progress"
    )
    assert reconciliation["stale_running_recovery_hold"]["run_id"] == run_id
    assert (
        reconciliation["stale_running_recovery_hold"]["latest_activity_source"]
        == "artifact:model_candidate"
    )
    assert manager._active_run_id == run_id
    assert manager.is_running() is True
    assert manifest["status"] == "running"
    assert manager.config.lock_path.exists()


def test_reconcile_marks_artifact_progress_stale_after_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(
        replace(_make_config(tmp_path), stale_running_grace_secs=300)
    )
    run_id = "run-old-artifact"
    old_now = predictive_trainer._parse_utc_ts("2026-04-07T00:10:01Z")
    assert old_now is not None
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "running",
            "started_at": "2026-04-07T00:00:00Z",
            "stage": "train",
            "stage_updated_at": "2026-04-07T00:00:00Z",
        },
    )
    run_dir = manager._run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    model_candidate = run_dir / "model_candidate.json"
    model_candidate.write_text("{}", encoding="utf-8")
    stale_epoch = predictive_trainer._parse_utc_ts("2026-04-07T00:00:00Z")
    assert stale_epoch is not None
    os.utime(model_candidate, (stale_epoch.timestamp(), stale_epoch.timestamp()))
    manager.config.lock_path.parent.mkdir(parents=True, exist_ok=True)
    manager.config.lock_path.write_text(
        json.dumps({"run_id": run_id, "started_at": "2026-04-07T00:00:00Z"}),
        encoding="utf-8",
    )
    os.utime(
        manager.config.lock_path,
        (stale_epoch.timestamp(), stale_epoch.timestamp()),
    )
    monkeypatch.setattr(predictive_trainer, "_utc_now", lambda: old_now)
    monkeypatch.setattr(
        manager,
        "_trainer_process_alive_for_run",
        lambda candidate: False,
    )

    reconciliation = manager._reconcile_run_state()
    manifest = manager._read_manifest(run_id)

    assert reconciliation["stale_running_state"] is True
    assert (
        reconciliation["stale_reason"]
        == "running_manifest_with_stale_lock_without_live_task"
    )
    assert manifest["status"] == "failed"
    assert manifest["error"]["type"] == "StaleRunState"
    assert not manager.config.lock_path.exists()


def test_scheduler_trigger_retries_failed_run_for_lagging_current_corpus(
    tmp_path: Path,
):
    config = _make_config(tmp_path)
    manager = PredictiveTrainerManager(config)
    run_id = "run-failed"
    _write_active_training_artifact(
        config,
        raw_shadow_entry_count=170,
        shadow_rows=110,
        rows=115,
    )
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "failed",
            "started_at": "2026-04-07T00:00:00Z",
        },
    )
    manager._write_scheduler_state(
        {
            "last_run_id": run_id,
            "last_requested_by": "scheduler_max_staleness",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_max_staleness",
            "last_trigger_shadow_entry_count": 200,
        }
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 200)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    trigger = manager._scheduler_trigger_payload()

    assert trigger["should_start"] is True
    assert trigger["requested_by"] == "scheduler_failed_run_retry"
    assert trigger["reason"] == "failed_run_retry"
    assert trigger["new_shadow_rows_since_effective_baseline"] == 0
    assert trigger["failed_run_retry_due"] is True
    assert trigger["last_run_status"] == "failed"


def test_scheduler_trigger_does_not_retry_gated_off_run_below_min_new_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config = _make_config(tmp_path)
    manager = PredictiveTrainerManager(config)
    now = predictive_trainer._parse_utc_ts("2026-04-07T00:15:00Z")
    assert now is not None
    monkeypatch.setattr(predictive_trainer, "_utc_now", lambda: now)
    run_id = "run-gated-off"
    _write_active_training_artifact(
        config,
        raw_shadow_entry_count=170,
        shadow_rows=110,
        rows=115,
    )
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "completed",
            "started_at": "2026-04-07T00:00:00Z",
            "raw_shadow_entry_count": 200,
            "shadow_corpus_instance_id": "corpus-a",
            "shadow_corpus_family_id": SHADOW_CORPUS_FAMILY_ID,
            "shadow_corpus_last_seq": 200,
            "promotion": {
                "state": "gated_off",
                "gate_result": {
                    "ok": False,
                    "primary_issue": "global_mae_not_additive",
                    "issues": ["global_mae_not_additive"],
                },
            },
        },
    )
    manager._write_scheduler_state(
        {
            "last_run_id": run_id,
            "last_requested_by": "scheduler_row_threshold",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_row_threshold",
            "last_trigger_shadow_entry_count": 200,
        }
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 225)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    trigger = manager._scheduler_trigger_payload()

    assert trigger["should_start"] is False
    assert trigger["requested_by"] is None
    assert trigger["reason"] == "current_corpus_newer_same_family"
    assert trigger["row_threshold_reached"] is False
    assert trigger["gated_off_retry_due"] is False
    assert trigger["gated_off_run_has_new_rows"] is True
    assert trigger["gated_off_run_new_shadow_rows"] == 25
    assert trigger["gated_off_run_min_new_rows_reached"] is False
    assert trigger["last_run_promotion_state"] == "gated_off"
    assert trigger["new_shadow_rows_since_effective_baseline"] == 25


def test_scheduler_trigger_retries_gated_off_run_after_min_new_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config = _make_config(tmp_path)
    manager = PredictiveTrainerManager(config)
    now = predictive_trainer._parse_utc_ts("2026-04-07T00:15:00Z")
    assert now is not None
    monkeypatch.setattr(predictive_trainer, "_utc_now", lambda: now)
    run_id = "run-gated-off"
    _write_active_training_artifact(
        config,
        raw_shadow_entry_count=170,
        shadow_rows=110,
        rows=115,
    )
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "completed",
            "started_at": "2026-04-07T00:00:00Z",
            "raw_shadow_entry_count": 200,
            "shadow_corpus_instance_id": "corpus-a",
            "shadow_corpus_family_id": SHADOW_CORPUS_FAMILY_ID,
            "shadow_corpus_last_seq": 200,
            "promotion": {
                "state": "gated_off",
                "gate_result": {
                    "ok": False,
                    "primary_issue": "global_mae_not_additive",
                    "issues": ["global_mae_not_additive"],
                },
            },
        },
    )
    manager._write_scheduler_state(
        {
            "last_run_id": run_id,
            "last_requested_by": "scheduler_row_threshold",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_row_threshold",
            "last_trigger_shadow_entry_count": 320,
        }
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 325)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    trigger = manager._scheduler_trigger_payload()

    assert trigger["should_start"] is True
    assert trigger["requested_by"] == "scheduler_gated_off_retry"
    assert trigger["reason"] == "gated_off_retry_new_rows"
    assert trigger["row_threshold_reached"] is False
    assert trigger["gated_off_retry_due"] is True
    assert trigger["gated_off_run_has_new_rows"] is True
    assert trigger["gated_off_run_new_shadow_rows"] == 125
    assert trigger["gated_off_run_min_new_rows_reached"] is True
    assert trigger["last_run_promotion_state"] == "gated_off"
    assert trigger["new_shadow_rows_since_effective_baseline"] == 5


def test_scheduler_trigger_does_not_retry_gated_off_run_without_new_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config = _make_config(tmp_path)
    manager = PredictiveTrainerManager(config)
    now = predictive_trainer._parse_utc_ts("2026-04-07T00:15:00Z")
    assert now is not None
    monkeypatch.setattr(predictive_trainer, "_utc_now", lambda: now)
    run_id = "run-gated-off"
    _write_active_training_artifact(
        config,
        raw_shadow_entry_count=170,
        shadow_rows=110,
        rows=115,
    )
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "completed",
            "started_at": "2026-04-07T00:00:00Z",
            "raw_shadow_entry_count": 200,
            "shadow_corpus_instance_id": "corpus-a",
            "shadow_corpus_family_id": SHADOW_CORPUS_FAMILY_ID,
            "shadow_corpus_last_seq": 200,
            "promotion": {
                "state": "gated_off",
                "gate_result": {
                    "ok": False,
                    "primary_issue": "global_mae_not_additive",
                    "issues": ["global_mae_not_additive"],
                },
            },
        },
    )
    manager._write_scheduler_state(
        {
            "last_run_id": run_id,
            "last_requested_by": "scheduler_row_threshold",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_row_threshold",
            "last_trigger_shadow_entry_count": 200,
        }
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 200)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    trigger = manager._scheduler_trigger_payload()

    assert trigger["should_start"] is False
    assert trigger["reason"] == "current_corpus_newer_same_family"
    assert trigger["gated_off_retry_due"] is False
    assert trigger["gated_off_run_has_new_rows"] is False
    assert trigger["gated_off_run_new_shadow_rows"] == 0
    assert trigger["gated_off_run_min_new_rows_reached"] is False


def test_health_payload_reports_model_freshness_state(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.config.training_path.write_text(
        json.dumps(
            {
                "training": {"rows": 200, "shadow_rows": 200, "executed_rows": 1},
                "validation": {
                    "positive_rows": 120,
                    "negative_rows": 80,
                    "trained_at": "2026-04-07T03:38:24.484862Z",
                },
            }
        ),
        encoding="utf-8",
    )
    manager.config.model_path.write_text("{}", encoding="utf-8")
    manager.config.calibration_path.write_text(
        json.dumps({"rows": 10}), encoding="utf-8"
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 260)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()
    manager._write_scheduler_state(
        {
            "last_run_id": "run-old",
            "last_requested_by": "scheduler_interval",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_interval",
            "last_trigger_shadow_entry_count": 220,
        }
    )

    payload = manager.health_payload()

    assert payload["active_model_trained_at"] == "2026-04-07T03:38:24.484862Z"
    assert payload["active_model_shadow_rows"] == 200
    assert payload["current_shadow_entry_count"] == 260
    assert payload["new_shadow_rows_since_trigger"] == 40
    assert payload["model_freshness_state"] == "pending_retrain"


def test_health_payload_reports_current_when_latest_run_gated_no_change(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.config.training_path.write_text(
        json.dumps(
            {
                "training": {"rows": 200, "shadow_rows": 200, "executed_rows": 1},
                "validation": {
                    "positive_rows": 120,
                    "negative_rows": 80,
                    "trained_at": "2026-04-07T03:38:24.484862Z",
                },
            }
        ),
        encoding="utf-8",
    )
    manager.config.model_path.write_text("{}", encoding="utf-8")
    manager.config.calibration_path.write_text(
        json.dumps({"rows": 10}), encoding="utf-8"
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 260)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()
    manager._write_scheduler_state(
        {
            "last_run_id": "run-current",
            "last_requested_by": "scheduler_interval",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_interval",
            "last_trigger_shadow_entry_count": 260,
        }
    )
    manager._write_manifest(
        "run-current",
        {
            "run_id": "run-current",
            "status": "completed",
            "raw_shadow_entry_count": 260,
            "promotion": {
                "state": "gated_off",
                "gate_result": {
                    "ok": False,
                    "issues": [
                        "training_rows_not_improved",
                        "shadow_rows_not_improved",
                    ],
                    "source_regime_diagnostic": {
                        "diagnostic_only": True,
                        "interpretation": "candidate_source_mix_degraded_vs_active",
                    },
                },
            },
        },
    )
    manager._write_manifest(
        "run-later-failed",
        {
            "run_id": "run-later-failed",
            "status": "failed",
            "raw_shadow_entry_count": 260,
            "promotion": {"state": "not_attempted"},
            "error": {
                "type": "StaleRunState",
                "message": "reconciled running manifest without live task or lock",
            },
        },
    )

    payload = manager.health_payload()

    assert payload["latest_completed_run_id"] == "run-current"
    assert payload["latest_completed_run_raw_shadow_entry_count"] == 260
    assert payload["latest_completed_promotion_state"] == "gated_off"
    assert payload["model_freshness_state"] == "current_gated_no_change"
    assert payload["shadow_row_lag_vs_active_model"] == 60
    assert payload["latest_completed_source_regime_diagnostic"] == {
        "diagnostic_only": True,
        "interpretation": "candidate_source_mix_degraded_vs_active",
    }


def test_health_payload_sanitizes_promoted_gate_failed_latest_run(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.config.training_path.write_text(
        json.dumps(
            {
                "training": {"rows": 200, "shadow_rows": 200, "executed_rows": 1},
                "validation": {
                    "positive_rows": 120,
                    "negative_rows": 80,
                    "trained_at": "2026-04-07T03:38:24.484862Z",
                },
            }
        ),
        encoding="utf-8",
    )
    manager.config.model_path.write_text("{}", encoding="utf-8")
    manager.config.calibration_path.write_text(
        json.dumps({"rows": 10}), encoding="utf-8"
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 260)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()
    manager._write_scheduler_state(
        {
            "last_run_id": "run-current",
            "last_requested_by": "scheduler_interval",
            "last_run_started_at": "2026-04-07T00:00:00Z",
            "last_trigger_reason": "scheduler_interval",
            "last_trigger_shadow_entry_count": 260,
        }
    )
    manager._write_manifest(
        "run-current",
        {
            "run_id": "run-current",
            "status": "completed",
            "raw_shadow_entry_count": 260,
            "promotion": {
                "state": "promoted_no_restart_live_process_running",
                "gate_result": {
                    "ok": False,
                    "primary_issue": "global_mae_not_additive",
                    "issues": ["global_mae_not_additive"],
                },
            },
        },
    )

    payload = manager.health_payload()

    assert payload["latest_completed_promotion_state"] == "gated_off"
    assert (
        payload["latest_completed_promotion_gate_blocked_reason"]
        == "gate:global_mae_not_additive"
    )
    assert payload["model_freshness_state"] == "current_gated_no_change"


def test_health_payload_reports_current_for_same_family_active_superset(tmp_path: Path):
    config = _make_config(tmp_path)
    manager = PredictiveTrainerManager(config)
    _write_active_training_artifact(
        config,
        raw_shadow_entry_count=31270,
        shadow_rows=16016,
        rows=16029,
        corpus_instance_id="historical-shadow-31270",
    )
    _write_shadow_sqlite_count(
        manager.config.shadow_sqlite_path,
        15076,
        corpus_instance_id="recovered-shadow-15076",
    )
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    payload = manager.health_payload()

    assert payload["shadow_corpus_consistency_state"] == "recreated"
    assert (
        payload["shadow_corpus_compatibility_state"]
        == "compatible_same_family_active_superset"
    )
    assert payload["shadow_corpus_integrity_reason"] is None
    assert payload["model_freshness_state"] == "current"


def test_health_payload_uses_cached_sqlite_stats_not_json_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 333)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()
    monkeypatch.setattr(
        "src.api.predictive_trainer._count_json_array_entries",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("json hot path used")
        ),
    )

    payload = manager.health_payload()

    assert payload["current_shadow_entry_count"] == 333
    assert payload["scheduler_trigger"]["shadow_index_count_cached"] is True
    assert payload["scheduler_trigger"]["shadow_index_count_error"] is None


def test_health_payload_refreshes_stale_cached_sqlite_missing_when_file_exists(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager._write_scheduler_state(
        {
            "current_shadow_entry_count": 0,
            "shadow_index_size_bytes": 0,
            "shadow_index_mtime_ns": 0,
            "shadow_index_count_refreshed_at": "2026-04-07T00:00:00Z",
            "shadow_index_count_error": "sqlite_missing",
            "shadow_index_probe_state": "stale_cached",
            "shadow_index_probe_error": "sqlite_missing",
        }
    )
    manager._shadow_index_stats_cache = manager._bootstrap_shadow_index_stats_cache()
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 333)

    payload = manager.health_payload()

    assert payload["current_shadow_entry_count"] == 333
    assert payload["shadow_index_probe_state"] == "available"
    assert payload["shadow_index_probe_error"] is None
    assert payload["scheduler_trigger"]["shadow_index_count_error"] is None


def test_scheduler_trigger_reports_shadow_index_unavailable_without_fake_modeled_state(
    tmp_path: Path,
):
    config = _make_config(tmp_path)
    manager = PredictiveTrainerManager(config)
    _write_active_training_artifact(
        config, raw_shadow_entry_count=200, shadow_rows=120, rows=125
    )
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    trigger = manager._scheduler_trigger_payload()
    payload = manager.health_payload()

    assert trigger["should_start"] is False
    assert trigger["reason"] == "shadow_index_unavailable"
    assert trigger["shadow_index_probe_state"] == "unavailable"
    assert payload["model_freshness_state"] == "shadow_index_unavailable"
    assert payload["shadow_index_probe_state"] == "unavailable"
    assert payload["new_shadow_rows_since_trigger"] is None
    assert payload["shadow_row_lag_vs_active_model"] is None


def test_status_payload_reports_shadow_store_paths(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))

    payload = manager.status_payload()

    assert payload["scheduler_enabled"] is False
    assert payload["scheduler_config_source"] == "test_disabled"
    assert payload["scheduler_disabled_reason"] == "test_fixture_disabled"
    assert payload["shadow_index_path"] == str(manager.config.shadow_sqlite_path)
    assert payload["shadow_index_legacy_path"] == str(manager.config.shadow_index_path)
    assert payload["shadow_duckdb_path"] == str(manager.config.shadow_duckdb_path)
    assert payload["shadow_local_paths_active"] is True
    assert payload["shadow_index_probe_state"] in {
        "available",
        "unavailable",
        "stale_cached",
    }


def test_status_payload_reports_active_run_stage_and_artifact_flags(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-stage"
    run_dir = manager._run_dir(run_id)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "model_candidate.json").write_text("{}", encoding="utf-8")
    manager._active_run_id = run_id

    class _NeverDoneTask:
        def done(self) -> bool:
            return False

    manager._current_task = _NeverDoneTask()
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "running",
            "stage": "train",
            "stage_started_at": "2026-04-07T00:00:00Z",
            "stage_updated_at": "2026-04-07T00:00:05Z",
            "stage_message": "training candidate model",
        },
    )

    payload = manager.status_payload()

    assert payload["status"] == "running"
    assert payload["active_run_stage"] == "train"
    assert payload["active_run_stage_message"] == "training candidate model"
    assert payload["active_run"]["model_candidate_exists"] is True
    assert payload["active_run"]["training_candidate_exists"] is False
    assert payload["active_run"]["eval_pack_exists"] is False
    assert payload["active_run"]["log_paths"]["train_stdout"].endswith(
        "train.stdout.log"
    )


def test_status_payload_overlays_active_run_on_cached_idle_snapshot(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager._status_snapshot_payload = manager._status_payload_base_snapshot()
    manager._health_snapshot_payload = manager._health_payload_base_snapshot()
    manager._snapshot_updated_monotonic = time.monotonic()
    manager._status_snapshot_state = "fresh"
    manager._health_snapshot_state = "fresh"

    run_id = "run-cached-active"
    manager._active_run_id = run_id

    class _NeverDoneTask:
        def done(self) -> bool:
            return False

    manager._current_task = _NeverDoneTask()
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "running",
            "stage": "train",
            "stage_message": "training candidate model",
        },
    )

    status = manager.status_payload()
    health = manager.health_payload()

    assert status["status"] == "running"
    assert status["active_run_id"] == run_id
    assert status["active_run_stage"] == "train"
    assert status["active_run_stage_message"] == "training candidate model"
    assert status["model_freshness_state"] == "running_catching_up"
    assert status["scheduler_trigger"]["should_start"] is False
    assert status["scheduler_trigger"]["reason"] == "already_running"
    assert health["is_running"] is True
    assert health["status"] == "ok"
    assert health["active_run_id"] == run_id
    assert health["active_run_stage"] == "train"
    assert health["active_run_stage_message"] == "training candidate model"
    assert health["model_freshness_state"] == "running_catching_up"
    assert health["scheduler_trigger"]["should_start"] is False
    assert health["scheduler_trigger"]["reason"] == "already_running"


def test_health_and_status_payload_can_skip_initial_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))

    def _fail_deep_snapshot():
        raise AssertionError("deep snapshot should stay off the normal request path")

    monkeypatch.setattr(
        manager, "_build_deep_snapshot_payloads_sync", _fail_deep_snapshot
    )

    health = manager.health_payload(materialize=False)
    status = manager.status_payload(materialize=False)

    assert health["status"] == "ok"
    assert health["snapshot_state"] == "bootstrapping"
    assert health["scheduler_trigger"]["reason"] == "snapshot_not_ready"
    assert status["status"] == "idle"
    assert status["snapshot_state"] == "bootstrapping"
    assert status["scheduler_trigger"]["reason"] == "snapshot_not_ready"


def test_live_payloads_compact_active_run_model_audit(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-compact-active"
    audit = [
        {"mint": "mint-a", "net_sol": 0.001, "notes": "x" * 1000},
        {"mint": "mint-b", "net_sol": -0.002, "notes": "y" * 1000},
    ]
    manager._active_run_id = run_id

    class _NeverDoneTask:
        def done(self) -> bool:
            return False

    manager._current_task = _NeverDoneTask()
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "running",
            "stage": "dataset",
            "stage_message": "building training dataset",
            "active_model": {
                "trained_at": "2026-04-07T00:00:00Z",
                "raw_shadow_entry_count": 123,
                "executed_prior_audit": audit,
            },
        },
    )

    status = manager.status_payload()
    health = manager.health_payload()
    deep_active = manager._manifest_for_status(
        run_id, manager._read_manifest(run_id), compact=False
    )

    assert status["active_run_stage"] == "dataset"
    assert status["active_run"]["active_model"]["trained_at"] == (
        "2026-04-07T00:00:00Z"
    )
    assert "executed_prior_audit" not in status["active_run"]["active_model"]
    assert health["active_run"]["active_model"]["raw_shadow_entry_count"] == 123
    assert "executed_prior_audit" not in health["active_run"]["active_model"]
    assert deep_active["active_model"]["executed_prior_audit"] == audit


def test_health_payload_deep_reports_active_run_stage(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-deep-health-active"
    manager._active_run_id = run_id

    class _NeverDoneTask:
        def done(self) -> bool:
            return False

    manager._current_task = _NeverDoneTask()
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "running",
            "stage": "dataset",
            "stage_started_at": "2026-04-07T00:00:00Z",
            "stage_updated_at": "2026-04-07T00:00:05Z",
            "stage_message": "building training dataset",
        },
    )

    payload = manager._health_payload_deep_sync()

    assert payload["status"] == "ok"
    assert payload["is_running"] is True
    assert payload["active_run_id"] == run_id
    assert payload["active_run_stage"] == "dataset"
    assert payload["active_run_stage_message"] == "building training dataset"
    assert payload["model_freshness_state"] == "running_catching_up"


def test_status_payload_tolerates_missing_manifest_for_active_run(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager._active_run_id = "run-missing"

    class _NeverDoneTask:
        def done(self) -> bool:
            return False

    manager._current_task = _NeverDoneTask()

    payload = manager.status_payload()

    assert payload["status"] == "running"
    assert payload["active_run_id"] == "run-missing"
    assert payload["active_run"] is None
    assert payload["active_run_stage"] is None


def test_status_payload_does_not_overlay_terminal_active_manifest(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-terminal-active"
    manager._active_run_id = run_id

    class _NeverDoneTask:
        def done(self) -> bool:
            return False

    manager._current_task = _NeverDoneTask()
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "completed",
            "stage": "completed",
            "completed_at": "2026-04-07T00:01:00Z",
        },
    )

    payload = manager.status_payload()

    assert payload["status"] == "idle"
    assert payload["active_run_id"] is None
    assert payload["model_freshness_state"] != "running_catching_up"


def test_run_logged_subprocess_streams_output_before_completion(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    script_path = tmp_path / "writer.py"
    script_path.write_text(
        "\n".join(
            [
                "import sys",
                "import time",
                "print('stdout-start', flush=True)",
                "print('stderr-start', file=sys.stderr, flush=True)",
                "time.sleep(0.5)",
                "print('stdout-end', flush=True)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    stdout_path = tmp_path / "stream.stdout.log"
    stderr_path = tmp_path / "stream.stderr.log"
    result: dict[str, object] = {}

    def _target() -> None:
        result["value"] = manager._run_logged_subprocess(
            cmd=[sys.executable, str(script_path)],
            cwd=tmp_path,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            timeout=5,
        )

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()

    deadline = time.time() + 2.0
    while time.time() < deadline:
        if stdout_path.exists() and "stdout-start" in stdout_path.read_text(
            encoding="utf-8"
        ):
            break
        time.sleep(0.05)
    else:
        raise AssertionError("stdout log did not update before subprocess completion")

    thread.join(timeout=3.0)
    assert thread.is_alive() is False
    assert result["value"][0] == 0
    assert "stdout-end" in stdout_path.read_text(encoding="utf-8")
    assert "stderr-start" in stderr_path.read_text(encoding="utf-8")


def test_run_logged_subprocess_exports_trainer_data_dir(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    script_path = tmp_path / "env_probe.py"
    script_path.write_text(
        "\n".join(
            [
                "import os",
                "print(os.environ.get('SIDECAR_PREDICTIVE_TRAINER_DATA_DIR', ''))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    stdout_path = tmp_path / "env.stdout.log"
    stderr_path = tmp_path / "env.stderr.log"

    returncode, stdout_text, stderr_text = manager._run_logged_subprocess(
        cmd=[sys.executable, str(script_path)],
        cwd=tmp_path,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        timeout=5,
    )

    assert returncode == 0
    assert stderr_text == ""
    assert stdout_text.strip() == str(manager.config.data_dir)
    assert stdout_path.read_text(encoding="utf-8").strip() == str(
        manager.config.data_dir
    )


def test_run_logged_subprocess_exports_runtime_shadow_source(tmp_path: Path):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
    )
    manager = PredictiveTrainerManager(config)
    script_path = tmp_path / "runtime_env_probe.py"
    script_path.write_text(
        "\n".join(
            [
                "import json, os",
                "print(json.dumps({",
                "    'source': os.environ.get('PREDICTIVE_SHADOW_SOURCE'),",
                "    'runtime_db': os.environ.get('REAL_ALGOTRADER_RUNTIME_ANALYTICS_DB'),",
                "    'memmcp_db': os.environ.get('MEMMCP_RUNTIME_ANALYTICS_STORE_PATH'),",
                "}))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    returncode, stdout_text, stderr_text = manager._run_logged_subprocess(
        cmd=[sys.executable, str(script_path)],
        cwd=tmp_path,
        stdout_path=tmp_path / "runtime-env.stdout.log",
        stderr_path=tmp_path / "runtime-env.stderr.log",
        timeout=5,
    )

    assert returncode == 0
    assert stderr_text == ""
    payload = json.loads(stdout_text)
    assert payload == {
        "source": "runtime_analytics",
        "runtime_db": str(runtime_db),
        "memmcp_db": str(runtime_db),
    }


def test_terminate_active_subprocess_stops_logged_subprocess(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    script_path = tmp_path / "sleeper.py"
    script_path.write_text(
        "\n".join(
            [
                "import time",
                "print('started', flush=True)",
                "time.sleep(30)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    stdout_path = tmp_path / "terminate.stdout.log"
    stderr_path = tmp_path / "terminate.stderr.log"
    result: dict[str, object] = {}

    def _target() -> None:
        result["value"] = manager._run_logged_subprocess(
            cmd=[sys.executable, str(script_path)],
            cwd=tmp_path,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            timeout=None,
        )

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    deadline = time.time() + 3.0
    while time.time() < deadline:
        if manager._active_subprocess is not None:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("subprocess did not start")

    manager._terminate_active_subprocess(reason="test")

    thread.join(timeout=3.0)
    assert thread.is_alive() is False
    assert result["value"][0] != 0
    assert manager._active_subprocess is None


def test_archive_shadow_corpus_sync_returns_timeout_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.config = replace(manager.config, shadow_archive_timeout_secs=41)
    manager.config.archive_shadow_script_path.parent.mkdir(parents=True, exist_ok=True)
    manager.config.archive_shadow_script_path.write_text(
        "#!/usr/bin/env python3\n", encoding="utf-8"
    )

    def _fake_run(*args, **kwargs):
        assert kwargs["timeout"] == 41
        raise predictive_trainer.subprocess.TimeoutExpired(
            cmd=args[0],
            timeout=41,
            output="partial stdout",
            stderr="partial stderr",
        )

    monkeypatch.setattr(predictive_trainer.subprocess, "run", _fake_run)

    result = manager._archive_shadow_corpus_sync()

    assert result["ok"] is False
    assert result["reason"] == "archive_command_timeout"
    assert result["timeout_secs"] == 41
    assert result["stdout"] == "partial stdout"
    assert result["stderr"] == "partial stderr"


def test_archive_shadow_corpus_sync_skips_when_disabled(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.config = replace(manager.config, shadow_archive_enabled=False)

    result = manager._archive_shadow_corpus_sync()

    assert result == {"ok": False, "reason": "archive_disabled"}


def test_archive_shadow_corpus_sync_skips_runtime_analytics_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.config = replace(
        manager.config,
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=tmp_path / "runtime_analytics.sqlite",
        shadow_archive_enabled=True,
    )

    def _unexpected_run(*args, **kwargs):
        raise AssertionError("archive subprocess should not run for runtime_analytics")

    monkeypatch.setattr(predictive_trainer.subprocess, "run", _unexpected_run)

    result = manager._archive_shadow_corpus_sync()

    assert result == {"ok": False, "reason": "archive_disabled_for_runtime_analytics"}


def test_maybe_archive_shadow_corpus_sync_skips_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.config = replace(manager.config, shadow_archive_enabled=False)
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 10000)

    def _unexpected_archive() -> dict[str, object]:
        raise AssertionError("archive should not run when disabled")

    monkeypatch.setattr(manager, "_archive_shadow_corpus_sync", _unexpected_archive)

    result = manager._maybe_archive_shadow_corpus_sync(force=True)

    assert result is None
    assert manager._shadow_archive_last_attempt_monotonic is None


def test_maybe_archive_shadow_corpus_sync_skips_runtime_analytics_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.config = replace(
        manager.config,
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=tmp_path / "runtime_analytics.sqlite",
        shadow_archive_enabled=True,
    )

    def _unexpected_archive() -> dict[str, object]:
        raise AssertionError("archive should not run for runtime_analytics")

    monkeypatch.setattr(manager, "_archive_shadow_corpus_sync", _unexpected_archive)

    result = manager._maybe_archive_shadow_corpus_sync(force=True)

    assert result is None
    assert manager._shadow_archive_last_attempt_monotonic is None


@pytest.mark.asyncio
async def test_start_run_seeds_manifest_before_background_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 150)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()
    gate = asyncio.Event()

    async def _fake_run_cycle(*, run_id: str, requested_by: str, auto_promote):
        await gate.wait()

    monkeypatch.setattr(manager, "_run_cycle", _fake_run_cycle)

    result = await manager.start_run(requested_by="manual", auto_promote=None)
    run_id = result["run_id"]
    manifest = manager._read_manifest(run_id)

    assert result["status"] == "started"
    assert manifest["stage"] == "dataset"
    assert manifest["stage_message"] == "queued for dataset build"
    assert manager.config.lock_path.exists() is True

    manager._current_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await manager._current_task


def test_run_cycle_sync_records_stage_progress_and_promotion_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.config.training_path.write_text(
        json.dumps(
            {
                "training": {
                    "rows": 10,
                    "shadow_rows": 10,
                    "executed_rows": 1,
                    "version": "old",
                },
                "validation": {
                    "positive_rows": 6,
                    "negative_rows": 4,
                    "trained_at": "2026-04-07T00:00:00Z",
                },
            }
        ),
        encoding="utf-8",
    )
    manager.config.model_path.write_text(
        json.dumps(
            {
                "version": "old",
                "calibration": {
                    "global_mae_sol": 1.0,
                    "tradeability_head_brier": {"p_positive_after_cost": 0.5},
                },
                "data_quality": {
                    "row_count": 10,
                    "positive_net_sol_count": 6,
                    "negative_net_sol_count": 4,
                },
            }
        ),
        encoding="utf-8",
    )
    manager.config.calibration_path.write_text(
        json.dumps({"rows": 1}), encoding="utf-8"
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 220)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    stage_writes: list[str] = []
    original_write_manifest = manager._write_manifest

    def _capture_manifest(run_id: str, payload: dict[str, object]) -> None:
        stage = str(payload.get("stage") or "")
        if stage:
            stage_writes.append(stage)
        original_write_manifest(run_id, payload)

    monkeypatch.setattr(manager, "_write_manifest", _capture_manifest)

    def _fake_logged_subprocess(*, cmd, cwd, stdout_path, stderr_path, timeout=None):
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text("ok\n", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        script_arg = cmd[2] if len(cmd) > 2 and cmd[1] == "-u" else cmd[1]
        script_name = Path(script_arg).name
        if script_name == "build_mc_dataset.py":
            dataset_dir = stdout_path.parent.parent / "dataset"
            dataset_dir.mkdir(parents=True, exist_ok=True)
            (dataset_dir / "dataset_latest.jsonl").write_text(
                '{"row":1}\n', encoding="utf-8"
            )
            (dataset_dir / "dataset_latest_summary.json").write_text(
                json.dumps(
                    {
                        "rows": 20,
                        "ok": True,
                        "quality_gates": {},
                        "summary": str(dataset_dir / "dataset_latest_summary.json"),
                        "unknown_sleeve_ratio": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            return 0, '{"ok": true}', ""
        if script_name == "train_predictive_entry_model.py":
            assert cmd[cmd.index("--shadow-max-raw-entries") + 1] == "1000"
            output_path = Path(cmd[cmd.index("--output") + 1])
            output_path.write_text(
                json.dumps(
                    {
                        "version": "predictive-entry-v12.2",
                        "trained_at": "2026-04-07T00:10:00Z",
                        "training_window": {
                            "rows": 20,
                            "executed_rows": 5,
                            "shadow_rows": 15,
                        },
                        "data_quality": {
                            "row_count": 20,
                            "positive_net_sol_count": 12,
                            "negative_net_sol_count": 8,
                        },
                        "executed_data_quality": {"row_count": 5},
                        "shadow_data_quality": {"row_count": 15},
                        "calibration": {
                            "global_mae_sol": 0.8,
                            "tradeability_head_brier": {"p_positive_after_cost": 0.2},
                        },
                    }
                ),
                encoding="utf-8",
            )
            return 0, '{"rows": 20}', ""
        if script_name in {
            "update_predictive_next_state_ledger.py",
            "refresh_predictive_calibration.py",
        }:
            Path(cmd[cmd.index("--snapshot") + 1]).write_text(
                json.dumps({"rows": 6}), encoding="utf-8"
            )
            Path(cmd[cmd.index("--ledger") + 1]).write_text(
                '{"row":1}\n', encoding="utf-8"
            )
            return 0, '{"ok": true}', ""
        if script_name == "report_model_eval_pack.py":
            Path(cmd[cmd.index("--out-json") + 1]).write_text(
                json.dumps(
                    {
                        "window": {"n": 20},
                        "calibration_and_sample_sufficiency": {"ok": True},
                        "decision_gaps": {"mean": 0.1},
                    }
                ),
                encoding="utf-8",
            )
            Path(cmd[cmd.index("--out-md") + 1]).write_text("# ok\n", encoding="utf-8")
            return 0, '{"ok": true}', ""
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(manager, "_run_logged_subprocess", _fake_logged_subprocess)
    monkeypatch.setattr(
        manager,
        "_promote_candidate",
        lambda **_kwargs: {"state": "promoted_pending_restart", "forced": False},
    )

    manager._run_cycle_sync(
        run_id="run-progress", requested_by="manual", auto_promote=None
    )

    manifest = manager._read_manifest("run-progress")
    ordered_stages: list[str] = []
    for stage in stage_writes:
        if not ordered_stages or ordered_stages[-1] != stage:
            ordered_stages.append(stage)

    assert ordered_stages == [
        "dataset",
        "train",
        "attest",
        "calibrate",
        "eval",
        "gate",
        "promote",
        "completed",
    ]
    assert manifest["status"] == "completed"
    assert manifest["stage"] == "completed"
    assert manifest["promotion"]["state"] == "promoted_pending_restart"
    assert (manager._run_dir("run-progress") / "promotion.json").exists()
    status_manifest = manager._manifest_for_status("run-progress", manifest)
    assert status_manifest["model_candidate_exists"] is True
    assert status_manifest["training_candidate_exists"] is True
    assert status_manifest["calibration_candidate_exists"] is True
    assert status_manifest["eval_pack_exists"] is True
    assert status_manifest["promotion_record_exists"] is True


def test_run_cycle_sync_marks_failed_stage_on_train_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.config.training_path.write_text(
        json.dumps(
            {
                "training": {
                    "rows": 10,
                    "shadow_rows": 10,
                    "executed_rows": 1,
                    "version": "old",
                },
                "validation": {
                    "positive_rows": 6,
                    "negative_rows": 4,
                    "trained_at": "2026-04-07T00:00:00Z",
                },
            }
        ),
        encoding="utf-8",
    )
    manager.config.model_path.write_text("{}", encoding="utf-8")
    manager.config.calibration_path.write_text(
        json.dumps({"rows": 1}), encoding="utf-8"
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 220)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    def _fake_logged_subprocess(*, cmd, cwd, stdout_path, stderr_path, timeout=None):
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text("ok\n", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        script_arg = cmd[2] if len(cmd) > 2 and cmd[1] == "-u" else cmd[1]
        script_name = Path(script_arg).name
        if script_name == "build_mc_dataset.py":
            dataset_dir = stdout_path.parent.parent / "dataset"
            dataset_dir.mkdir(parents=True, exist_ok=True)
            (dataset_dir / "dataset_latest.jsonl").write_text(
                '{"row":1}\n', encoding="utf-8"
            )
            (dataset_dir / "dataset_latest_summary.json").write_text(
                json.dumps(
                    {
                        "rows": 20,
                        "ok": True,
                        "quality_gates": {},
                        "summary": str(dataset_dir / "dataset_latest_summary.json"),
                        "unknown_sleeve_ratio": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            return 0, '{"ok": true}', ""
        if script_name == "train_predictive_entry_model.py":
            assert cmd[cmd.index("--shadow-max-raw-entries") + 1] == "1000"
            return (
                7,
                '{"kind":"trainer_progress","stage":"shadow_snapshot_start"}\n',
                '{"error":"snapshot failed for test","reason":"shadow_sqlite_snapshot_failed"}\n',
            )
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(manager, "_run_logged_subprocess", _fake_logged_subprocess)

    manager._run_cycle_sync(
        run_id="run-failed", requested_by="manual", auto_promote=None
    )

    manifest = manager._read_manifest("run-failed")
    assert manifest["status"] == "failed"
    assert manifest["stage"] == "failed"
    assert (
        manifest["error"]["message"]
        == "train step failed (7): shadow sqlite snapshot failed: snapshot failed for test"
    )


def test_run_cycle_sync_uses_runtime_shadow_index_for_train_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    runtime_db = tmp_path / "runtime_analytics.sqlite"
    config = replace(
        _make_config(tmp_path),
        shadow_source="runtime_analytics",
        runtime_analytics_db_path=runtime_db,
    )
    manager = PredictiveTrainerManager(config)
    manager.config.training_path.write_text(
        json.dumps(
            {
                "training": {
                    "rows": 10,
                    "shadow_rows": 10,
                    "executed_rows": 1,
                    "version": "old",
                },
                "validation": {
                    "positive_rows": 6,
                    "negative_rows": 4,
                    "trained_at": "2026-04-07T00:00:00Z",
                },
            }
        ),
        encoding="utf-8",
    )
    manager.config.model_path.write_text("{}", encoding="utf-8")
    manager.config.calibration_path.write_text(
        json.dumps({"rows": 1}), encoding="utf-8"
    )
    _write_runtime_shadow_rows(runtime_db, 220)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    def _fake_logged_subprocess(*, cmd, cwd, stdout_path, stderr_path, timeout=None):
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text("ok\n", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        script_arg = cmd[2] if len(cmd) > 2 and cmd[1] == "-u" else cmd[1]
        script_name = Path(script_arg).name
        if script_name == "build_mc_dataset.py":
            dataset_dir = stdout_path.parent.parent / "dataset"
            dataset_dir.mkdir(parents=True, exist_ok=True)
            (dataset_dir / "dataset_latest.jsonl").write_text(
                '{"row":1}\n', encoding="utf-8"
            )
            (dataset_dir / "dataset_latest_summary.json").write_text(
                json.dumps(
                    {
                        "rows": 20,
                        "ok": True,
                        "quality_gates": {},
                        "summary": str(dataset_dir / "dataset_latest_summary.json"),
                        "unknown_sleeve_ratio": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            return 0, '{"ok": true}', ""
        if script_name == "train_predictive_entry_model.py":
            assert cmd[cmd.index("--shadow-index") + 1] == str(runtime_db)
            return 7, "", '{"error":"stop after train command assertion"}'
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(manager, "_run_logged_subprocess", _fake_logged_subprocess)

    manager._run_cycle_sync(
        run_id="run-runtime-source", requested_by="manual", auto_promote=None
    )

    manifest = manager._read_manifest("run-runtime-source")
    assert manifest["status"] == "failed"


def test_run_cycle_sync_can_enable_shadow_outcome_sol_regime_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config = replace(
        _make_config(tmp_path),
        enable_shadow_outcome_sol_regime_features=True,
    )
    manager = PredictiveTrainerManager(config)
    manager.config.training_path.write_text(
        json.dumps(
            {
                "training": {
                    "rows": 10,
                    "shadow_rows": 10,
                    "executed_rows": 1,
                    "version": "old",
                },
                "validation": {
                    "positive_rows": 6,
                    "negative_rows": 4,
                    "trained_at": "2026-04-07T00:00:00Z",
                },
            }
        ),
        encoding="utf-8",
    )
    manager.config.model_path.write_text("{}", encoding="utf-8")
    manager.config.calibration_path.write_text(
        json.dumps({"rows": 1}), encoding="utf-8"
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 220)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()

    def _fake_logged_subprocess(*, cmd, cwd, stdout_path, stderr_path, timeout=None):
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text("ok\n", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        script_arg = cmd[2] if len(cmd) > 2 and cmd[1] == "-u" else cmd[1]
        script_name = Path(script_arg).name
        if script_name == "build_mc_dataset.py":
            dataset_dir = stdout_path.parent.parent / "dataset"
            dataset_dir.mkdir(parents=True, exist_ok=True)
            (dataset_dir / "dataset_latest.jsonl").write_text(
                '{"row":1}\n', encoding="utf-8"
            )
            (dataset_dir / "dataset_latest_summary.json").write_text(
                json.dumps(
                    {
                        "rows": 20,
                        "ok": True,
                        "quality_gates": {},
                        "summary": str(dataset_dir / "dataset_latest_summary.json"),
                        "unknown_sleeve_ratio": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            return 0, '{"ok": true}', ""
        if script_name == "train_predictive_entry_model.py":
            assert "--enable-shadow-outcome-sol-regime-features" in cmd
            return 7, "", '{"error":"stop after train command assertion"}'
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(manager, "_run_logged_subprocess", _fake_logged_subprocess)

    manager._run_cycle_sync(
        run_id="run-sol-regime-features", requested_by="manual", auto_promote=None
    )

    manifest = manager._read_manifest("run-sol-regime-features")
    assert manifest["status"] == "failed"
    assert (
        manifest["config"]["enable_shadow_outcome_sol_regime_features"] is True
    )


@pytest.mark.asyncio
async def test_run_cycle_offloads_sync_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    calls: list[dict[str, object]] = []

    async def _fake_run_sync_on_executor(func, /, *args, **kwargs):
        call = {"func_name": getattr(func, "__name__", ""), "kwargs": kwargs}
        calls.append(call)
        if call["func_name"] == "_maybe_archive_shadow_corpus_sync":
            assert manager._active_run_id is None
            assert manager._current_task is None
            assert not manager.config.lock_path.exists()
        return None

    monkeypatch.setattr(manager, "_run_sync_on_executor", _fake_run_sync_on_executor)

    await manager._run_cycle(
        run_id="run-offload", requested_by="manual", auto_promote=None
    )

    assert [call["func_name"] for call in calls] == [
        "_run_cycle_sync",
        "_maybe_archive_shadow_corpus_sync",
    ]
    assert calls[0]["kwargs"]["run_id"] == "run-offload"
    assert calls[1]["kwargs"]["force"] is True
    assert manager._active_run_id is None
    assert manager._current_task is None


@pytest.mark.asyncio
async def test_shutdown_marks_running_manifest_cancelled(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-shutdown"
    manager._active_run_id = run_id
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "status": "running",
            "started_at": "2026-04-07T00:00:00Z",
        },
    )
    manager.config.lock_path.parent.mkdir(parents=True, exist_ok=True)
    manager.config.lock_path.write_text("{}", encoding="utf-8")
    manager._current_task = asyncio.create_task(asyncio.sleep(3600))

    await manager.shutdown()

    manifest = manager._read_manifest(run_id)
    assert manifest["status"] == "cancelled"
    assert manifest["error"]["type"] == "TrainerShutdown"


def _write_promote_run_fixture(
    manager: PredictiveTrainerManager, run_id: str, promotion: dict[str, object]
) -> Path:
    run_dir = manager._run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model_candidate.json"
    training_path = run_dir / "prelaunch_training_candidate.json"
    calibration_path = run_dir / "calibration_candidate.json"
    ledger_path = run_dir / "next_state_ledger_candidate.jsonl"
    for path in (model_path, training_path, calibration_path):
        path.write_text("{}", encoding="utf-8")
    ledger_path.write_text('{"row":1}\n', encoding="utf-8")
    manager._write_manifest(
        run_id,
        {
            "run_id": run_id,
            "artifacts": {
                "candidate_model": str(model_path),
                "candidate_training": str(training_path),
                "candidate_calibration": str(calibration_path),
                "candidate_ledger": str(ledger_path),
            },
            "promotion": promotion,
        },
    )
    return run_dir


@pytest.mark.asyncio
async def test_promote_run_updates_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 1)
    run_id = "run-123"
    run_dir = _write_promote_run_fixture(
        manager, run_id, {"state": "not_attempted", "gate_result": {"ok": True}}
    )

    monkeypatch.setattr(
        manager,
        "_promote_candidate",
        lambda **kwargs: {"state": "promoted_pending_restart", "forced": True},
    )

    result = await manager.promote_run(run_id, forced=True)
    updated = manager._read_manifest(run_id)
    promotion_record = json.loads(
        (run_dir / "promotion.json").read_text(encoding="utf-8")
    )

    assert result["state"] == "promoted_pending_restart"
    assert updated["promotion"]["state"] == "promoted_pending_restart"
    assert promotion_record["state"] == "promoted_pending_restart"
    assert promotion_record["forced"] is True


@pytest.mark.asyncio
async def test_promote_run_blocks_failed_promotion_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 1)
    run_id = "run-gate-failed"
    run_dir = _write_promote_run_fixture(
        manager,
        run_id,
        {
            "state": "gated_off",
            "gate_result": {
                "ok": False,
                "primary_issue": "global_mae_not_additive",
                "issues": ["global_mae_not_additive"],
            },
        },
    )
    monkeypatch.setattr(
        manager,
        "_promote_candidate",
        lambda **_kwargs: pytest.fail("gate-failed run must not promote"),
    )

    with pytest.raises(
        PromotionGateBlockedError,
        match="promotion_gate_blocked:gate:global_mae_not_additive",
    ):
        await manager.promote_run(run_id, forced=True)

    assert not (run_dir / "promotion.json").exists()


@pytest.mark.asyncio
async def test_promote_run_recomputes_positive_share_blocked_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 1)
    run_id = "run-stale-positive-share"
    _write_promote_run_fixture(
        manager,
        run_id,
        {
            "state": "gated_off",
            "gate_result": {
                "ok": False,
                "primary_issue": "positive_share_collapsed",
                "issues": ["positive_share_collapsed"],
            },
        },
    )
    monkeypatch.setattr(
        manager,
        "_recompute_positive_share_blocked_gate",
        lambda **_kwargs: {
            "ok": True,
            "issues": [],
            "positive_share_collapsed": True,
            "positive_share_collapse_waived": True,
        },
    )
    monkeypatch.setattr(
        manager,
        "_promote_candidate",
        lambda **_kwargs: {"state": "promoted_pending_restart", "forced": True},
    )

    result = await manager.promote_run(run_id, forced=True)
    updated = manager._read_manifest(run_id)

    assert result["state"] == "promoted_pending_restart"
    assert updated["promotion"]["gate_result"]["ok"] is True
    assert updated["promotion"]["gate_recompute_source"] == (
        "manual_promotion_current_evaluator"
    )
    assert updated["promotion"]["state"] == "promoted_pending_restart"


@pytest.mark.asyncio
async def test_promote_run_blocks_missing_promotion_gate(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 1)
    run_id = "run-gate-missing"
    _write_promote_run_fixture(manager, run_id, {"state": "not_attempted"})

    with pytest.raises(
        PromotionGateBlockedError,
        match="promotion_gate_blocked:promotion_gate_missing",
    ):
        await manager.promote_run(run_id, forced=True)


@pytest.mark.asyncio
async def test_promote_run_uses_executor_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 1)
    run_id = "run-executor"
    _write_promote_run_fixture(
        manager, run_id, {"state": "not_attempted", "gate_result": {"ok": True}}
    )

    captured: dict[str, object] = {}

    async def _fake_run_sync_on_executor(func, /, *args, **kwargs):
        captured["func_name"] = getattr(func, "__name__", "")
        return {"state": "promoted_pending_restart", "forced": True}

    monkeypatch.setattr(manager, "_run_sync_on_executor", _fake_run_sync_on_executor)

    result = await manager.promote_run(run_id, forced=True)

    assert captured["func_name"] == "_promote_candidate"
    assert result["state"] == "promoted_pending_restart"


def test_promote_candidate_copies_next_state_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-ledger"
    run_dir = manager._run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model_candidate.json"
    training_path = run_dir / "prelaunch_training_candidate.json"
    calibration_path = run_dir / "calibration_candidate.json"
    ledger_path = run_dir / "next_state_ledger_candidate.jsonl"
    model_path.write_text("{}", encoding="utf-8")
    training_path.write_text("{}", encoding="utf-8")
    calibration_path.write_text("{}", encoding="utf-8")
    ledger_path.write_text('{"row":1}\n', encoding="utf-8")

    monkeypatch.setattr(
        manager,
        "_current_open_positions",
        lambda work_dir: {"ok": True, "open_positions_remaining": 1},
    )
    monkeypatch.setattr(
        manager,
        "_repo_launch_ready",
        lambda: {
            "status_clean": True,
            "branch": "main",
            "head_matches_origin_main": True,
        },
    )

    result = manager._promote_candidate(
        run_id=run_id,
        model_candidate=model_path,
        training_candidate=training_path,
        calibration_candidate=calibration_path,
        ledger_candidate=ledger_path,
        forced=False,
    )

    assert result["state"] == "promoted_pending_restart"
    assert (
        manager.config.next_state_ledger_path.read_text(encoding="utf-8")
        == '{"row":1}\n'
    )


def test_health_payload_clears_stale_repo_not_launch_ready_pending_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.set_guidance_subscriber_count_provider(lambda: 1)
    manager.config.training_path.write_text(
        json.dumps(
            {
                "training": {
                    "rows": 120,
                    "shadow_rows": 110,
                    "raw_shadow_entry_count": 220,
                    "executed_rows": 6,
                    "version": "predictive-entry-v12.2",
                },
                "validation": {
                    "positive_rows": 70,
                    "negative_rows": 50,
                    "trained_at": "2026-04-09T03:36:05Z",
                },
            }
        ),
        encoding="utf-8",
    )
    manager.config.model_path.write_text(
        json.dumps(
            {
                "version": "predictive-entry-v12.2",
                "trained_at": "2026-04-09T03:36:05Z",
                "selected_shadow_row_count": 110,
                "selected_executed_row_count": 6,
                "selected_total_training_rows": 116,
                "executed_prior_audit": [{"mint": "mint-a"}],
            }
        ),
        encoding="utf-8",
    )
    manager.config.calibration_path.write_text(
        json.dumps({"rows": 8}), encoding="utf-8"
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 220)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()
    manager._write_manifest(
        "run-stale-pending",
        {
            "run_id": "run-stale-pending",
            "status": "completed",
            "raw_shadow_entry_count": 220,
            "promotion": {"state": "promoted_pending_restart"},
        },
    )
    manager._pending_restart = {
        "run_id": "run-stale-pending",
        "reason": "repo_not_launch_ready",
        "repo_state": {
            "branch": "main",
            "status_clean": False,
            "tracked_status_clean": False,
            "head_matches_origin_main": True,
            "untracked_count": 12,
            "untracked_examples": ["docs/DEVELOPMENT 2.md"],
        },
    }
    monkeypatch.setattr(
        manager,
        "_repo_launch_ready",
        lambda: {
            "branch": "main",
            "status_clean": True,
            "tracked_status_clean": True,
            "head_matches_origin_main": True,
            "untracked_count": 9,
            "untracked_examples": [
                "docs/DEVELOPMENT 2.md",
                "scripts/build_mc_dataset 2.py",
            ],
        },
    )
    monkeypatch.setattr(
        manager,
        "_current_open_positions",
        lambda _work_dir: {"ok": True, "open_positions_remaining": 0},
    )

    payload = manager.health_payload()

    assert payload["latest_completed_promotion_state"] == "promoted_pending_restart"
    assert payload["effective_promotion_state"] == "promoted_current"
    assert payload["pending_restart"] is None
    assert payload["repo_state"]["status_clean"] is True
    assert payload["repo_state"]["tracked_status_clean"] is True
    assert payload["repo_state"]["untracked_count"] == 9
    assert payload["repo_state"]["untracked_examples"] == [
        "docs/DEVELOPMENT 2.md",
        "scripts/build_mc_dataset 2.py",
    ]
    assert manager._pending_restart is None


def test_health_payload_clears_stale_pending_state_without_pending_restart(
    tmp_path: Path,
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager.set_guidance_subscriber_count_provider(lambda: 1)
    manager.config.training_path.write_text(
        json.dumps(
            {
                "training": {
                    "rows": 120,
                    "shadow_rows": 110,
                    "raw_shadow_entry_count": 220,
                    "executed_rows": 6,
                    "version": "predictive-entry-v12.2",
                },
                "validation": {
                    "positive_rows": 70,
                    "negative_rows": 50,
                    "trained_at": "2026-04-09T03:36:05Z",
                },
            }
        ),
        encoding="utf-8",
    )
    manager.config.model_path.write_text(
        json.dumps(
            {
                "version": "predictive-entry-v12.2",
                "trained_at": "2026-04-09T03:36:05Z",
                "selected_shadow_row_count": 110,
                "raw_shadow_entry_count": 220,
                "selected_executed_row_count": 6,
                "selected_total_training_rows": 116,
            }
        ),
        encoding="utf-8",
    )
    manager.config.calibration_path.write_text(
        json.dumps({"rows": 8}), encoding="utf-8"
    )
    _write_shadow_sqlite_count(manager.config.shadow_sqlite_path, 220)
    manager._shadow_index_stats_cache = manager._refresh_shadow_index_stats_cache_sync()
    manager._write_manifest(
        "run-stale-no-pending",
        {
            "run_id": "run-stale-no-pending",
            "status": "completed",
            "raw_shadow_entry_count": 220,
            "promotion": {"state": "promoted_pending_restart"},
        },
    )
    manager._pending_restart = None

    payload = manager.health_payload()

    assert payload["latest_completed_promotion_state"] == "promoted_pending_restart"
    assert payload["effective_promotion_state"] == "promoted_current"
    assert payload["pending_restart"] is None
    assert manager._pending_restart is None


def test_repo_launch_ready_fetches_origin_main_before_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    calls: list[list[str]] = []

    def _fake_run(cmd, **_kwargs):
        calls.append(list(cmd))
        args = list(cmd[1:])
        stdout_by_args = {
            ("branch", "--show-current"): "main\n",
            ("status", "--short", "--untracked-files=no"): "",
            ("ls-files", "--others", "--exclude-standard"): "scratch.json\n",
            ("rev-parse", "HEAD"): "abc123\n",
            ("rev-parse", "origin/main"): "abc123\n",
        }
        if args == ["fetch", "--quiet", "origin", "main"]:
            return predictive_trainer.subprocess.CompletedProcess(cmd, 0, "", "")
        return predictive_trainer.subprocess.CompletedProcess(
            cmd, 0, stdout_by_args[tuple(args)], ""
        )

    monkeypatch.setattr("src.api.predictive_trainer.subprocess.run", _fake_run)

    repo_state = manager._repo_launch_ready()

    assert calls[0] == ["git", "fetch", "--quiet", "origin", "main"]
    assert repo_state["origin_main_refreshed"] is True
    assert repo_state["git_fetch_status"] == "ok"
    assert repo_state["status_clean"] is True
    assert repo_state["head_matches_origin_main"] is True
    assert repo_state["untracked_count"] == 1


def test_repo_launch_ready_blocks_when_origin_fetch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))

    def _fake_run(cmd, **_kwargs):
        args = list(cmd[1:])
        if args == ["fetch", "--quiet", "origin", "main"]:
            raise predictive_trainer.subprocess.CalledProcessError(128, cmd)
        stdout_by_args = {
            ("branch", "--show-current"): "main\n",
            ("status", "--short", "--untracked-files=no"): "",
            ("ls-files", "--others", "--exclude-standard"): "",
            ("rev-parse", "HEAD"): "abc123\n",
            ("rev-parse", "origin/main"): "abc123\n",
        }
        return predictive_trainer.subprocess.CompletedProcess(
            cmd, 0, stdout_by_args[tuple(args)], ""
        )

    monkeypatch.setattr("src.api.predictive_trainer.subprocess.run", _fake_run)

    repo_state = manager._repo_launch_ready()

    assert repo_state["origin_main_refreshed"] is False
    assert repo_state["git_fetch_status"] == "failed"
    assert repo_state["status_clean"] is False
    assert repo_state["head_matches_origin_main"] is True
    assert manager._is_repo_launch_ready(repo_state) is False


def test_history_payload_reads_jsonl(tmp_path: Path):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager._append_history(
        {"timestamp": "2026-04-05T00:00:00Z", "event": "trainer_run_completed"}
    )

    payload = manager.history_payload(limit=10)

    assert payload["history"]
    assert payload["history"][-1]["event"] == "trainer_run_completed"


def test_promote_candidate_relaunch_uses_wrapper_replace_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-relaunch"
    run_dir = manager._run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model_candidate.json"
    training_path = run_dir / "prelaunch_training_candidate.json"
    calibration_path = run_dir / "calibration_candidate.json"
    for path in (model_path, training_path, calibration_path):
        path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        manager,
        "_current_open_positions",
        lambda work_dir: {"ok": True, "open_positions_remaining": 0},
    )
    monkeypatch.setattr(
        manager,
        "_repo_launch_ready",
        lambda: {
            "status_clean": True,
            "branch": "main",
            "head_matches_origin_main": True,
        },
    )
    monkeypatch.setattr(manager, "_active_deploy_wrapper_pid", lambda: None)
    monkeypatch.setattr(manager, "_active_live_trader_pid", lambda: None)

    captured: dict[str, object] = {}

    class _Process:
        pid = 4242

    def _fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env")
        captured["stdout"] = kwargs.get("stdout")
        captured["stderr"] = kwargs.get("stderr")
        captured["start_new_session"] = kwargs.get("start_new_session")
        return _Process()

    monkeypatch.setattr("src.api.predictive_trainer.subprocess.Popen", _fake_popen)

    result = manager._promote_candidate(
        run_id=run_id,
        model_candidate=model_path,
        training_candidate=training_path,
        calibration_candidate=calibration_path,
        ledger_candidate=run_dir / "missing_ledger.jsonl",
        forced=False,
    )

    assert result["state"] == "promoted_and_relaunch_requested"
    assert result["restart_pid"] == 4242
    assert result["restart_dispatch"] == "detached_wrapper"
    assert captured["cmd"] == [
        str(manager.config.deploy_script_path),
        "--live",
        "--skip-build",
    ]
    assert result["restart_command"] == captured["cmd"]
    assert result["restart_skip_build"] is True
    assert captured["env"]["DEPLOY_WRAPPER_REPLACE_EXISTING"] == "1"
    assert captured["env"]["ALGOTRADER_WALLET"] == str(manager.config.wallet_path)
    assert captured["env"]["SIDECAR_REQUIRE_HEALTH"] == "0"
    assert captured["env"]["SIDECAR_SKIP_POST_LAUNCH_TRAINER_TRIGGER"] == "1"
    assert "REAL_ALGOTRADER_WALLET" not in captured["env"]
    assert captured["start_new_session"] is True


def test_promote_candidate_defers_when_wrapper_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-wrapper-active"
    run_dir = manager._run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model_candidate.json"
    training_path = run_dir / "prelaunch_training_candidate.json"
    calibration_path = run_dir / "calibration_candidate.json"
    for path in (model_path, training_path, calibration_path):
        path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        manager,
        "_current_open_positions",
        lambda _work_dir: {"ok": True, "open_positions_remaining": 0},
    )
    monkeypatch.setattr(
        manager,
        "_repo_launch_ready",
        lambda: {
            "status_clean": True,
            "branch": "main",
            "head_matches_origin_main": True,
        },
    )
    monkeypatch.setattr(manager, "_active_deploy_wrapper_pid", lambda: 7777)
    monkeypatch.setattr(manager, "_active_live_trader_pid", lambda: None)
    monkeypatch.setattr(
        "src.api.predictive_trainer.subprocess.Popen",
        lambda *_args, **_kwargs: pytest.fail(
            "restart wrapper should not spawn when wrapper is active"
        ),
    )

    result = manager._promote_candidate(
        run_id=run_id,
        model_candidate=model_path,
        training_candidate=training_path,
        calibration_candidate=calibration_path,
        ledger_candidate=run_dir / "missing_ledger.jsonl",
        forced=False,
    )

    assert result["state"] == "promoted_pending_restart"
    assert result["active_wrapper_pid"] == 7777
    assert manager._pending_restart == {
        "run_id": run_id,
        "reason": "wrapper_active",
        "wrapper_pid": 7777,
    }


def test_promote_candidate_relaunches_when_live_process_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    run_id = "run-live-active"
    run_dir = manager._run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model_candidate.json"
    training_path = run_dir / "prelaunch_training_candidate.json"
    calibration_path = run_dir / "calibration_candidate.json"
    for path in (model_path, training_path, calibration_path):
        path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        manager,
        "_current_open_positions",
        lambda _work_dir: {"ok": True, "open_positions_remaining": 0},
    )
    monkeypatch.setattr(
        manager,
        "_repo_launch_ready",
        lambda: {
            "status_clean": True,
            "branch": "main",
            "head_matches_origin_main": True,
        },
    )
    monkeypatch.setattr(manager, "_active_deploy_wrapper_pid", lambda: None)
    monkeypatch.setattr(manager, "_active_live_trader_pid", lambda: 8888)

    captured: dict[str, object] = {}

    class _Process:
        pid = 5151

    def _fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env")
        captured["start_new_session"] = kwargs.get("start_new_session")
        return _Process()

    monkeypatch.setattr("src.api.predictive_trainer.subprocess.Popen", _fake_popen)

    result = manager._promote_candidate(
        run_id=run_id,
        model_candidate=model_path,
        training_candidate=training_path,
        calibration_candidate=calibration_path,
        ledger_candidate=run_dir / "missing_ledger.jsonl",
        forced=False,
    )

    assert result["state"] == "promoted_and_relaunch_requested"
    assert result["active_live_pid"] == 8888
    assert result["restart_replaces_active_live"] is True
    assert result["restart_pid"] == 5151
    assert result["restart_dispatch"] == "detached_wrapper"
    assert captured["cmd"] == [
        str(manager.config.deploy_script_path),
        "--live",
        "--skip-build",
    ]
    assert captured["env"]["DEPLOY_WRAPPER_REPLACE_EXISTING"] == "1"
    assert captured["start_new_session"] is True
    assert manager._pending_restart is None


def test_effective_restart_state_keeps_wrapper_active_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager._pending_restart = {
        "run_id": "run-wrapper-pending",
        "reason": "wrapper_active",
        "wrapper_pid": 7777,
    }
    monkeypatch.setattr(
        manager,
        "_current_open_positions",
        lambda _work_dir: {"ok": True, "open_positions_remaining": 0},
    )
    monkeypatch.setattr(
        manager,
        "_repo_launch_ready",
        lambda: {
            "status_clean": True,
            "branch": "main",
            "head_matches_origin_main": True,
        },
    )
    monkeypatch.setattr(
        manager,
        "_pid_matches_command_tokens",
        lambda pid, tokens: pid == 7777 and "deploy_live.sh" in tokens,
    )

    pending_restart, effective_state = manager._effective_restart_state(
        latest_completed_run_id="run-wrapper-pending",
        latest_completed_promotion_state="promoted_pending_restart",
        latest_completed_run_raw_shadow_entry_count=0,
        active_model_raw_shadow_entry_count=0,
        repo_state={
            "status_clean": True,
            "branch": "main",
            "head_matches_origin_main": True,
        },
    )

    assert pending_restart == {
        "run_id": "run-wrapper-pending",
        "reason": "wrapper_active",
        "wrapper_pid": 7777,
    }
    assert effective_state == "pending_restart_wrapper_active"


def test_effective_restart_state_clears_wrapper_pending_when_model_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = PredictiveTrainerManager(_make_config(tmp_path))
    manager._pending_restart = {
        "run_id": "run-wrapper-done",
        "reason": "wrapper_active",
        "wrapper_pid": 7777,
    }
    manager.set_guidance_subscriber_count_provider(lambda: 1)
    monkeypatch.setattr(
        manager,
        "_current_open_positions",
        lambda _work_dir: {"ok": True, "open_positions_remaining": 0},
    )
    monkeypatch.setattr(
        manager,
        "_repo_launch_ready",
        lambda: {
            "status_clean": True,
            "branch": "main",
            "head_matches_origin_main": True,
        },
    )
    monkeypatch.setattr(
        manager, "_pid_matches_command_tokens", lambda _pid, _tokens: False
    )

    pending_restart, effective_state = manager._effective_restart_state(
        latest_completed_run_id="run-wrapper-done",
        latest_completed_promotion_state="promoted_pending_restart",
        latest_completed_run_raw_shadow_entry_count=0,
        active_model_raw_shadow_entry_count=0,
        repo_state={
            "status_clean": True,
            "branch": "main",
            "head_matches_origin_main": True,
        },
    )

    assert pending_restart is None
    assert effective_state == "promoted_current"
