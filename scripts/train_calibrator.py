#!/usr/bin/env python3
"""Train a lightweight calibrator from /feedback logs.

This is intentionally conservative: we start with simple sklearn models that are
fast to train on a laptop.

Artifacts:
- models/saved/calibrator/<timestamp>/calibrator.joblib
- models/saved/calibrator/<timestamp>/manifest.json
- models/saved/calibrator/latest.json when explicitly published
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _finite_float_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out):
        return None
    return out


def _iter_feedback_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    for file in sorted(path.glob("*.jsonl")):
        for line in file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _build_dataset(
    rows: List[Dict[str, Any]], expected_dim: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    X: List[List[float]] = []
    y_cls: List[int] = []
    y_ret: List[float] = []

    used = 0
    skipped = 0

    for row in rows:
        features = row.get("features")
        if not isinstance(features, list) or len(features) != expected_dim:
            skipped += 1
            continue

        realized_return = row.get("realized_return")
        realized_class = row.get("realized_class")

        if realized_return is None and realized_class is None:
            skipped += 1
            continue

        try:
            vec = [float(x) for x in features]
        except (TypeError, ValueError):
            skipped += 1
            continue

        if realized_return is not None:
            try:
                ret = float(realized_return)
            except (TypeError, ValueError):
                skipped += 1
                continue
            cls = 1 if ret > 0 else 0
        else:
            try:
                cls_raw = int(realized_class)
            except (TypeError, ValueError):
                skipped += 1
                continue
            cls = 1 if cls_raw >= 3 else 0
            ret = 0.0

        X.append(vec)
        y_cls.append(cls)
        y_ret.append(ret)
        used += 1

    meta = {"used": used, "skipped": skipped}
    return (
        np.asarray(X, dtype=float),
        np.asarray(y_cls, dtype=int),
        np.asarray(y_ret, dtype=float),
        meta,
    )


def _split_train_holdout(
    X: np.ndarray,
    y_cls: np.ndarray,
    y_ret: np.ndarray,
    *,
    holdout_frac: float,
    min_holdout_samples: int,
    min_train_samples: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    n = int(X.shape[0])
    holdout_frac = max(0.0, min(float(holdout_frac), 0.5))
    min_holdout_samples = max(0, int(min_holdout_samples))
    min_train_samples = max(1, int(min_train_samples))
    holdout_n = int(round(n * holdout_frac))
    if min_holdout_samples > 0:
        holdout_n = max(holdout_n, min_holdout_samples)
    if holdout_frac <= 0.0 or n <= holdout_n or n - holdout_n < min_train_samples:
        holdout_n = 0
    if holdout_n > 0:
        holdout_n = min(max(holdout_n, 1), n - 1)
    train_n = n - holdout_n
    return (
        X[:train_n],
        y_cls[:train_n],
        y_ret[:train_n],
        X[train_n:],
        y_cls[train_n:],
        y_ret[train_n:],
        {"train_rows": train_n, "holdout_rows": holdout_n},
    )


def _mae(model: Any, X: np.ndarray, y: np.ndarray) -> float | None:
    if X.shape[0] == 0:
        return None
    pred = model.predict(X)
    return float(np.mean(np.abs(pred - y)))


def _accuracy(model: Any, X: np.ndarray, y: np.ndarray) -> float | None:
    if X.shape[0] == 0:
        return None
    return float(model.score(X, y))


def _validation_issues(
    *,
    holdout_rows: int,
    holdout_accuracy: float | None,
    holdout_mae: float | None,
    min_holdout_accuracy: float | None,
    max_holdout_mae: float | None,
    require_configured_gate: bool,
) -> List[str]:
    issues: List[str] = []
    if min_holdout_accuracy is None and max_holdout_mae is None:
        if require_configured_gate:
            return ["holdout_gate_unconfigured"]
        return issues
    if holdout_rows <= 0:
        return ["holdout_unavailable"]
    if min_holdout_accuracy is not None and (
        holdout_accuracy is None or holdout_accuracy < min_holdout_accuracy
    ):
        issues.append("holdout_accuracy_below_min")
    if max_holdout_mae is not None and (
        holdout_mae is None or holdout_mae > max_holdout_mae
    ):
        issues.append("holdout_mae_above_max")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Train sidecar calibrator from feedback logs")
    parser.add_argument(
        "--data-dir",
        default="data/feedback",
        help="Directory containing feedback YYYY-MM-DD.jsonl files",
    )
    parser.add_argument(
        "--out-root",
        default="models/saved/calibrator",
        help="Output root for versioned calibrator artifacts",
    )
    parser.add_argument(
        "--schema-version",
        default="v1",
        help="Feature schema version expected in feedback logs",
    )
    parser.add_argument(
        "--expected-dim",
        type=int,
        default=29,
        help="Expected feature vector dimension",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=20,
        help="Minimum samples required to train",
    )
    parser.add_argument(
        "--holdout-frac",
        type=float,
        default=0.2,
        help="Chronological holdout fraction for validation metrics (0 disables)",
    )
    parser.add_argument(
        "--min-holdout-samples",
        type=int,
        default=20,
        help="Minimum chronological holdout rows when holdout is enabled",
    )
    parser.add_argument(
        "--min-holdout-accuracy",
        type=float,
        default=None,
        help="Optional minimum holdout classifier accuracy gate",
    )
    parser.add_argument(
        "--max-holdout-mae",
        type=float,
        default=None,
        help="Optional maximum holdout return-model MAE gate",
    )
    parser.add_argument(
        "--require-holdout-pass",
        action="store_true",
        help="Exit nonzero and do not update latest.json when configured holdout gates fail",
    )
    parser.add_argument(
        "--publish-latest",
        action="store_true",
        help="Update latest.json when holdout gates pass",
    )
    parser.add_argument(
        "--no-update-latest",
        action="store_true",
        help="Write a versioned artifact but do not update latest.json (default)",
    )
    args = parser.parse_args()

    feedback_dir = Path(args.data_dir)
    rows = _iter_feedback_rows(feedback_dir)

    X, y_cls, y_ret, ds_meta = _build_dataset(rows, args.expected_dim)

    if X.shape[0] < args.min_samples:
        print(
            f"Not enough samples to train: have {X.shape[0]}, need {args.min_samples}",
            file=sys.stderr,
        )
        return 2

    min_holdout_accuracy = _finite_float_or_none(args.min_holdout_accuracy)
    max_holdout_mae = _finite_float_or_none(args.max_holdout_mae)
    publish_latest = bool(args.publish_latest and not args.no_update_latest)
    require_holdout_pass_for_exit = bool(args.require_holdout_pass or publish_latest)

    (
        X_train,
        y_cls_train,
        y_ret_train,
        X_holdout,
        y_cls_holdout,
        y_ret_holdout,
        split_meta,
    ) = _split_train_holdout(
        X,
        y_cls,
        y_ret,
        holdout_frac=args.holdout_frac,
        min_holdout_samples=args.min_holdout_samples,
        min_train_samples=args.min_samples,
    )
    if len(set(y_cls_train.tolist())) < 2:
        print(
            "Not enough class diversity in training split to train classifier",
            file=sys.stderr,
        )
        return 2

    # Train simple, fast models.
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    score_model = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    solver="lbfgs",
                ),
            ),
        ]
    )

    return_model = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("reg", Ridge(alpha=1.0)),
        ]
    )

    score_model.fit(X_train, y_cls_train)
    return_model.fit(X_train, y_ret_train)

    train_acc = _accuracy(score_model, X_train, y_cls_train)
    train_mae = _mae(return_model, X_train, y_ret_train)
    holdout_acc = _accuracy(score_model, X_holdout, y_cls_holdout)
    holdout_mae = _mae(return_model, X_holdout, y_ret_holdout)
    validation_issues = _validation_issues(
        holdout_rows=int(split_meta["holdout_rows"]),
        holdout_accuracy=holdout_acc,
        holdout_mae=holdout_mae,
        min_holdout_accuracy=min_holdout_accuracy,
        max_holdout_mae=max_holdout_mae,
        require_configured_gate=require_holdout_pass_for_exit,
    )
    holdout_passed = not validation_issues

    now = datetime.now(UTC)
    trained_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = now.strftime("%Y%m%dT%H%M%SZ")

    out_root = Path(args.out_root)
    artifact_dir = out_root / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": args.schema_version,
        "expected_dim": int(args.expected_dim),
        "trained_at": trained_at,
        "score_model": score_model,
        "return_model": return_model,
    }

    import joblib

    joblib.dump(payload, artifact_dir / "calibrator.joblib")

    manifest = {
        "status": "ok" if holdout_passed else "gated_off",
        "schema_version": args.schema_version,
        "expected_dim": int(args.expected_dim),
        "trained_at": trained_at,
        "dataset": {
            "total_rows": len(rows),
            **ds_meta,
            **split_meta,
        },
        "metrics": {
            "score_model_accuracy_train": train_acc,
            "return_model_mae_train": train_mae,
            "score_model_accuracy_holdout": holdout_acc,
            "return_model_mae_holdout": holdout_mae,
            # Backward-compatible names; these now mean training-split fit, not all-row proof.
            "score_model_accuracy_in_sample": train_acc,
            "return_model_mae_in_sample": train_mae,
        },
        "validation": {
            "holdout_passed": holdout_passed,
            "issues": validation_issues,
            "min_holdout_accuracy": min_holdout_accuracy,
            "max_holdout_mae": max_holdout_mae,
            "require_holdout_pass": require_holdout_pass_for_exit,
            "publish_latest_requested": publish_latest,
        },
    }

    (artifact_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    out_root.mkdir(parents=True, exist_ok=True)
    latest = {
        "artifact_dir": run_id,
        "trained_at": trained_at,
        "schema_version": args.schema_version,
        "expected_dim": int(args.expected_dim),
        "validation": manifest["validation"],
    }
    latest_updated = False
    if publish_latest and holdout_passed:
        (out_root / "latest.json").write_text(
            json.dumps(latest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        latest_updated = True

    ok = holdout_passed or not require_holdout_pass_for_exit
    print(
        json.dumps(
            {
                "ok": ok,
                "artifact_dir": str(artifact_dir),
                "latest_updated": latest_updated,
                "validation": manifest["validation"],
            },
            indent=2,
        )
    )
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
