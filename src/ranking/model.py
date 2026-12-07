"""XGBoost ``XGBRanker`` training, persistence and prediction.

* Rows are grouped by query (``qid``); XGBoost needs each group contiguous, so
  :func:`sort_by_group` orders rows by query id (stable) and :func:`group_sizes` checks
  that every query id forms one contiguous block.
* Labels are graded gains (ESCI E 1.0, S 0.1, C 0.01, I 0.0, unjudged 0.0, or the
  simulated preference target); ``ndcg_exp_gain: false`` makes XGBoost's NDCG use these
  gains linearly, as the evaluation does.
* Early stopping uses a held-out share of **training** queries, never validation.
* A saved model is ``model.json`` (XGBoost native format) plus ``ranker.json``
  (feature names in order, feature set, parameters, training summary, feature
  importance, SHA-256 of the model file). Loading verifies the checksum, and
  :meth:`RankerModel.predict` refuses frames whose columns differ from the training order.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODEL_FILE = "model.json"
META_FILE = "ranker.json"
MODEL_FORMAT = 1
# Metadata key: were Amazon-metadata category features (Phase 1 decision A3) available
# when the model was trained? Written by scripts/train_ranker.py.
METADATA_CATEGORIES_KEY = "metadata_categories"
# Models saved before the key existed were trained by code that always loaded the us
# Amazon-metadata categories (it did not read any on/off setting), so they used them.
LEGACY_METADATA_CATEGORIES = True


class RankerModelError(RuntimeError):
    """A saved ranker is missing, corrupted or incompatible."""


def trained_with_metadata_categories(metadata: Mapping[str, Any]) -> bool:
    """Whether a model (from its metadata) was trained with metadata category features."""
    return bool(metadata.get(METADATA_CATEGORIES_KEY, LEGACY_METADATA_CATEGORIES))


def check_metadata_categories(model: RankerModel, enabled: bool) -> None:
    """Refuse a model whose category-feature setting differs from the current one.

    Scoring such a model would silently change its inputs (category features all
    missing, or present when it never saw them), so it must be retrained instead.
    """
    trained = trained_with_metadata_categories(model.metadata)
    if trained != enabled:
        raise RankerModelError(
            f"{model.feature_set} ranker was trained with metadata categories "
            f"{'on' if trained else 'off'} but they are {'on' if enabled else 'off'} now "
            "(ranking.use_metadata_categories / experiments.metadata_enrichment.enabled); "
            "retrain it with scripts/train_ranker.py or restore the setting"
        )


def sort_by_group(qids: Sequence[int] | np.ndarray) -> np.ndarray:
    """Row order that makes every query id contiguous (stable within a query)."""
    return np.argsort(np.asarray(qids), kind="stable")


def group_sizes(qids: Sequence[int] | np.ndarray) -> np.ndarray:
    """Sizes of the contiguous query groups; raises if a query id appears in two blocks."""
    q = np.asarray(qids)
    if q.size == 0:
        return np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    if len(np.unique(q[starts])) != len(starts):
        raise ValueError("query groups are not contiguous; sort rows by query id first")
    return np.diff(np.r_[starts, q.size])


def split_groups(qids: Sequence[int], fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (train, early-stopping) by query, ``fraction`` of queries held out."""
    q = np.asarray(qids)
    unique = np.unique(q)
    rng = np.random.default_rng([seed, 11])
    held = set(
        rng.choice(unique, size=max(1, round(fraction * len(unique))), replace=False).tolist()
    )
    dev = np.fromiter((x in held for x in q), dtype=bool, count=q.size)
    return ~dev, dev


@dataclass
class RankerModel:
    """A trained XGBRanker with its feature contract."""

    booster: Any  # xgboost.XGBRanker
    feature_names: tuple[str, ...]
    feature_set: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Scores for ``features`` (columns must equal the training feature order)."""
        if tuple(features.columns) != self.feature_names:
            raise RankerModelError(
                f"feature columns {list(features.columns)} do not match the model's "
                f"{list(self.feature_names)}"
            )
        if features.empty:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(
            self.booster.predict(features.to_numpy(dtype=np.float32)), dtype=np.float32
        )

    def save(self, directory: Path) -> Path:
        """Write ``model.json`` + ``ranker.json`` atomically into ``directory``."""
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / f".{MODEL_FILE}.tmp.json"
        self.booster.save_model(tmp)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        tmp.replace(directory / MODEL_FILE)
        meta = {
            **self.metadata,
            "format": MODEL_FORMAT,
            "feature_set": self.feature_set,
            "feature_names": list(self.feature_names),
            "model_sha256": digest,
        }
        meta_tmp = directory / f".{META_FILE}.tmp"
        meta_tmp.write_text(json.dumps(meta, indent=2, default=str), "utf-8")
        meta_tmp.replace(directory / META_FILE)
        self.metadata = meta
        return directory

    @classmethod
    def load(cls, directory: Path) -> RankerModel:
        """Load and verify a saved ranker."""
        import xgboost as xgb

        model_path, meta_path = directory / MODEL_FILE, directory / META_FILE
        if not model_path.is_file() or not meta_path.is_file():
            raise RankerModelError(f"no saved ranker in {directory} (run scripts/train_ranker.py)")
        meta = json.loads(meta_path.read_text("utf-8"))
        if meta.get("format") != MODEL_FORMAT:
            raise RankerModelError(f"unsupported ranker format {meta.get('format')!r}")
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest != meta.get("model_sha256"):
            raise RankerModelError(f"checksum mismatch for {model_path}")
        booster = xgb.XGBRanker()
        booster.load_model(model_path)
        names = tuple(meta["feature_names"])
        if booster.n_features_in_ != len(names):
            raise RankerModelError("saved model and feature list disagree on feature count")
        return cls(booster, names, meta["feature_set"], meta)

    def feature_importance(self, importance_type: str = "total_gain") -> dict[str, float]:
        """Importance per feature name (features never used in a split get 0)."""
        raw = self.booster.get_booster().get_score(importance_type=importance_type)
        total = sum(raw.values()) or 1.0
        by_index = {f"f{i}": n for i, n in enumerate(self.feature_names)}
        out = dict.fromkeys(self.feature_names, 0.0)
        for key, value in raw.items():
            out[by_index.get(key, key)] = round(value / total, 6)
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def train_ranker(
    features: pd.DataFrame,
    labels: np.ndarray,
    qids: np.ndarray,
    *,
    feature_set: str,
    params: Mapping[str, Any],
    seed: int,
    early_stopping_fraction: float,
) -> RankerModel:
    """Fit an XGBRanker with query groups and early stopping on held-out training queries.

    Rows may come in any order; they are sorted by query id here. Groups whose labels
    are all 0 carry no ranking signal and are dropped.
    """
    import xgboost as xgb

    if len(features) != len(labels) or len(labels) != len(qids):
        raise ValueError("features, labels and qids must have the same length")
    qids = np.asarray(qids)
    labels = np.asarray(labels, dtype=np.float32)
    positive = pd.Series(labels).groupby(qids).transform("max").to_numpy() > 0
    order = sort_by_group(qids[positive])
    x = features.loc[positive].iloc[order].to_numpy(dtype=np.float32)
    y = labels[positive][order]
    q = qids[positive][order]
    train_mask, dev_mask = split_groups(q, early_stopping_fraction, seed)
    group_sizes(q[train_mask])  # validates contiguity
    group_sizes(q[dev_mask])
    opts = dict(params)
    early = opts.pop("early_stopping_rounds", None)
    model = xgb.XGBRanker(**opts, random_state=seed, early_stopping_rounds=early)
    start = time.perf_counter()
    model.fit(
        x[train_mask],
        y[train_mask],
        qid=q[train_mask],
        eval_set=[(x[dev_mask], y[dev_mask])],
        eval_qid=[q[dev_mask]],
        verbose=False,
    )
    seconds = time.perf_counter() - start
    history = model.evals_result().get("validation_0", {})
    metric = next(iter(history), None)
    ranker = RankerModel(model, tuple(features.columns), feature_set)
    ranker.metadata = {
        "params": {**opts, "early_stopping_rounds": early, "random_state": seed},
        "training": {
            "rows": int(train_mask.sum()),
            "queries": len(np.unique(q[train_mask])),
            "early_stopping_rows": int(dev_mask.sum()),
            "early_stopping_queries": len(np.unique(q[dev_mask])),
            "dropped_all_zero_queries": int(len(np.unique(qids)) - len(np.unique(q))),
            "best_iteration": int(getattr(model, "best_iteration", opts.get("n_estimators", 0))),
            "early_stopping_metric": metric,
            "early_stopping_best_score": round(float(model.best_score), 6)
            if getattr(model, "best_score", None) is not None
            else None,
            "fit_seconds": round(seconds, 1),
        },
    }
    ranker.metadata["feature_importance_gain"] = ranker.feature_importance()
    return ranker
