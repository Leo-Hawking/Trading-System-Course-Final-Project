"""Model training, evaluation, and scoring.
Two-head model: P(target_before_stop | long) and P(target_before_stop | short).

Entry is edge-based: edge = logit(P_long) - logit(P_short) (log-odds space).
"""
import pickle
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, log_loss, brier_score_loss,
)

from .factors import FACTOR_NAMES

try:
    import lightgbm as lgb
except ImportError:
    lgb = None


DEFAULT_MODEL_TYPE = "offline_lgbm"
SUPPORTED_MODEL_TYPES = ("offline_lgbm", "logistic", "denoised_linear", "auto")
LEGACY_MODEL_ALIASES = {
    "lgbm": DEFAULT_MODEL_TYPE,
}

# ─────────────────────────────────────────────
# Feature preparation
# ─────────────────────────────────────────────

def prepare_features(factor_rows) -> pd.DataFrame:
    """Convert feature rows into a clipped, finite DataFrame with factor columns."""
    if isinstance(factor_rows, pd.DataFrame):
        X = factor_rows.to_numpy(dtype=np.float64, copy=True)
    elif isinstance(factor_rows, np.ndarray):
        X = np.asarray(factor_rows, dtype=np.float64)
    else:
        n = len(factor_rows)
        X = np.zeros((n, len(FACTOR_NAMES)), dtype=np.float64)
        for i, row in enumerate(factor_rows):
            for j, name in enumerate(FACTOR_NAMES):
                X[i, j] = row.get(name, 0.0)

    if X.ndim != 2 or X.shape[1] != len(FACTOR_NAMES):
        raise ValueError(
            f"Expected feature matrix with {len(FACTOR_NAMES)} columns, got shape {X.shape}"
        )

    X = np.clip(X, -10, 10)
    X = np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0)
    return pd.DataFrame(X, columns=FACTOR_NAMES)


def _to_numpy(X) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=np.float64, copy=False)
    return np.asarray(X, dtype=np.float64)


class OfflineLGBMHead:
    """Regularized full-sample LightGBM with validation early stopping."""

    def __init__(
        self,
        num_boost_round: int = 500,
        early_stopping_rounds: int = 300,
        learning_rate: float = 0.03,
        num_leaves: int = 31,
        max_depth: int = 6,
        min_data_in_leaf: int = 20,
        min_sum_hessian_in_leaf: float = 1e-3,
        feature_fraction: float = 0.85,
        bagging_fraction: float = 0.8,
        bagging_freq: int = 1,
        lambda_l1: float = 0.0,
        lambda_l2: float = 1.0,
        min_gain_to_split: float = 0.0,
        random_state: int = 42,
    ):
        if lgb is None:
            raise ImportError("lightgbm is required for model_type='offline_lgbm'")
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_data_in_leaf = min_data_in_leaf
        self.min_sum_hessian_in_leaf = min_sum_hessian_in_leaf
        self.feature_fraction = feature_fraction
        self.bagging_fraction = bagging_fraction
        self.bagging_freq = bagging_freq
        self.lambda_l1 = lambda_l1
        self.lambda_l2 = lambda_l2
        self.min_gain_to_split = min_gain_to_split
        self.random_state = random_state
        self.booster = None
        self._initialized = False

    def _params(self, y: np.ndarray) -> dict:
        positives = float(np.sum(y == 1))
        negatives = float(np.sum(y == 0))
        pos_weight = negatives / max(positives, 1.0)
        pos_weight = float(min(50.0, max(1.0, pos_weight)))
        return {
            "objective": "binary",
            "metric": ["binary_logloss", "auc"],
            "boosting_type": "gbdt",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_data_in_leaf": self.min_data_in_leaf,
            "min_sum_hessian_in_leaf": self.min_sum_hessian_in_leaf,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "lambda_l1": self.lambda_l1,
            "lambda_l2": self.lambda_l2,
            "min_gain_to_split": self.min_gain_to_split,
            "scale_pos_weight": pos_weight,
            "force_col_wise": True,
            "verbosity": -1,
            "seed": self.random_state,
            "feature_fraction_seed": self.random_state,
            "bagging_seed": self.random_state,
            "data_random_seed": self.random_state,
        }

    def fit(self, X, y, X_val=None, y_val=None, sample_weight=None):
        X_np = _to_numpy(X)
        y_np = np.asarray(y, dtype=np.int32)
        if X_np.shape[0] == 0:
            return False
        if len(np.unique(y_np)) < 2:
            return False

        w = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None
        params = self._params(y_np)
        train_set = lgb.Dataset(X_np, label=y_np, weight=w, free_raw_data=False)

        valid_sets = None
        valid_names = None
        callbacks = [lgb.log_evaluation(period=0)]
        if X_val is not None and y_val is not None:
            X_val_np = _to_numpy(X_val)
            y_val_np = np.asarray(y_val, dtype=np.int32)
            val_pos_rate = float(np.mean(y_val_np)) if len(y_val_np) > 0 else 0.0
            if X_val_np.shape[0] >= 50 and len(np.unique(y_val_np)) >= 2 and val_pos_rate >= 0.10:
                # Only use early stopping if validation has enough positives;
                # sparse labels (< 10%) cause AUC to plateau at round 1,
                # making early stopping kill the model prematurely.
                valid_sets = [
                    train_set,
                    lgb.Dataset(X_val_np, label=y_val_np, free_raw_data=False, reference=train_set),
                ]
                valid_names = ["train", "val"]
                callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))
            elif X_val_np.shape[0] >= 50 and len(np.unique(y_val_np)) >= 2:
                # Sparse labels: train with validation monitoring but NO early stopping
                valid_sets = [
                    train_set,
                    lgb.Dataset(X_val_np, label=y_val_np, free_raw_data=False, reference=train_set),
                ]
                valid_names = ["train", "val"]
        else:
            callbacks.append(lgb.log_evaluation(period=0))

        self.booster = lgb.train(
            params=params,
            train_set=train_set,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            keep_training_booster=True,
            callbacks=callbacks,
        )
        self._initialized = self.booster is not None
        return self._initialized

    def predict_proba(self, X):
        X_np = _to_numpy(X)
        if not self._initialized or self.booster is None:
            return np.column_stack([
                np.full(X_np.shape[0], 0.5, dtype=np.float64),
                np.full(X_np.shape[0], 0.5, dtype=np.float64),
            ])
        p1 = np.asarray(self.booster.predict(X_np), dtype=np.float64)
        p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p1, p1])

    def to_state(self) -> dict:
        return {
            "num_boost_round": self.num_boost_round,
            "early_stopping_rounds": self.early_stopping_rounds,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_data_in_leaf": self.min_data_in_leaf,
            "min_sum_hessian_in_leaf": self.min_sum_hessian_in_leaf,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "lambda_l1": self.lambda_l1,
            "lambda_l2": self.lambda_l2,
            "min_gain_to_split": self.min_gain_to_split,
            "random_state": self.random_state,
            "initialized": self._initialized,
            "booster_str": self.booster.model_to_string() if self.booster is not None else None,
        }

    @classmethod
    def from_state(cls, state: dict):
        head = cls(
            num_boost_round=state["num_boost_round"],
            early_stopping_rounds=state["early_stopping_rounds"],
            learning_rate=state["learning_rate"],
            num_leaves=state["num_leaves"],
            max_depth=state["max_depth"],
            min_data_in_leaf=state["min_data_in_leaf"],
            min_sum_hessian_in_leaf=state["min_sum_hessian_in_leaf"],
            feature_fraction=state["feature_fraction"],
            bagging_fraction=state["bagging_fraction"],
            bagging_freq=state["bagging_freq"],
            lambda_l1=state["lambda_l1"],
            lambda_l2=state["lambda_l2"],
            min_gain_to_split=state["min_gain_to_split"],
            random_state=state["random_state"],
        )
        booster_str = state.get("booster_str")
        if booster_str:
            head.booster = lgb.Booster(model_str=booster_str)
            head._initialized = bool(state.get("initialized", True))
        return head


class DenoisedLinearHead:
    """L1-regularized logistic regression with built-in feature selection.

    The L1 penalty drives unimportant feature coefficients to exactly zero,
    effectively denoising the feature set without a separate selection step.
    Much faster than tree models and exports directly to the Numba fast path.
    """

    def __init__(self, C: float = 0.5, max_iter: int = 2000, random_state: int = 42):
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = None
        self._initialized = False

    def fit(self, X, y, X_val=None, y_val=None, sample_weight=None):
        X_np = _to_numpy(X)
        y_np = np.asarray(y, dtype=np.int64)
        if X_np.shape[0] == 0:
            return False
        if len(np.unique(y_np)) < 2:
            return False
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_np)
        self.model = LogisticRegression(
            l1_ratio=1.0,
            C=self.C,
            solver='saga',
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.model.fit(X_scaled, y_np, sample_weight=sample_weight)
        self._initialized = True
        return True

    def predict_proba(self, X):
        X_np = _to_numpy(X)
        if not self._initialized or self.model is None:
            return np.column_stack([
                np.full(X_np.shape[0], 0.5, dtype=np.float64),
                np.full(X_np.shape[0], 0.5, dtype=np.float64),
            ])
        X_scaled = self.scaler.transform(X_np)
        return self.model.predict_proba(X_scaled)

    def export_linear_params(self) -> dict:
        if not self._initialized:
            raise ValueError("DenoisedLinearHead has not been fitted")
        scale = np.asarray(self.scaler.scale_, dtype=np.float64)
        scale = np.where(np.abs(scale) < 1e-12, 1.0, scale)
        return {
            "coef": np.asarray(self.model.coef_[0], dtype=np.float64),
            "intercept": float(self.model.intercept_[0]),
            "mean": np.asarray(self.scaler.mean_, dtype=np.float64),
            "scale": scale,
        }

    def n_selected_features(self) -> int:
        """Number of features with non-zero coefficients."""
        if not self._initialized:
            return 0
        return int(np.sum(np.abs(self.model.coef_[0]) > 1e-10))


# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────

class DualHeadModel:
    """
    Two independent classifiers:
      - long_model: predicts P(target_before_stop | long entry)
      - short_model: predicts P(target_before_stop | short entry)

    Supports a regularized offline LightGBM model (default), an online
    LightGBM model, an online linear model, and a batch logistic baseline.
    """

    def __init__(self, model_type: str = "auto"):
        requested = LEGACY_MODEL_ALIASES.get(model_type, model_type)
        if model_type in LEGACY_MODEL_ALIASES:
            warnings.warn(
                f"model_type='{model_type}' is deprecated; using '{requested}' instead.",
                RuntimeWarning,
                stacklevel=2,
            )
        if requested == "auto":
            self.model_type = DEFAULT_MODEL_TYPE
        else:
            self.model_type = requested
        if self.model_type not in ("offline_lgbm", "logistic", "denoised_linear"):
            raise ValueError(
                f"Unknown model_type: {model_type}. Supported: {SUPPORTED_MODEL_TYPES[:-1]}"
            )
        self.long_model = None
        self.short_model = None
        self._fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_long: np.ndarray,
        y_short: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_long_val: Optional[np.ndarray] = None,
        y_short_val: Optional[np.ndarray] = None,
        sample_weights: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Train both heads. Returns validation metrics if val data provided."""
        # Filter out NaN labels
        mask_long = ~np.isnan(y_long)
        mask_short = ~np.isnan(y_short)

        if self.model_type == "offline_lgbm":
            self.long_model = OfflineLGBMHead(random_state=42)
            self.short_model = OfflineLGBMHead(random_state=84)
        elif self.model_type == "denoised_linear":
            self.long_model = DenoisedLinearHead(random_state=42)
            self.short_model = DenoisedLinearHead(random_state=84)
        elif self.model_type == "logistic":
            self.long_model = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")),
            ])
            self.short_model = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")),
            ])
        # Fit long head
        if mask_long.sum() > 100:
            val_long = None if X_val is None or y_long_val is None else X_val[~np.isnan(y_long_val)]
            val_long_y = None if y_long_val is None else y_long_val[~np.isnan(y_long_val)]
            w_long = sample_weights[mask_long] if sample_weights is not None else None
            self._fit_head(self.long_model, X_train[mask_long], y_long[mask_long], val_long, val_long_y, w_long)
        # Fit short head
        if mask_short.sum() > 100:
            val_short = None if X_val is None or y_short_val is None else X_val[~np.isnan(y_short_val)]
            val_short_y = None if y_short_val is None else y_short_val[~np.isnan(y_short_val)]
            w_short = sample_weights[mask_short] if sample_weights is not None else None
            self._fit_head(self.short_model, X_train[mask_short], y_short[mask_short], val_short, val_short_y, w_short)

        self._fitted = True

        # Validation metrics
        metrics = {}
        if X_val is not None and y_long_val is not None:
            metrics.update(self._eval_head("long", X_val, y_long_val, self.long_model))
        if X_val is not None and y_short_val is not None:
            metrics.update(self._eval_head("short", X_val, y_short_val, self.short_model))
        return metrics

    def _fit_head(self, model, X_train, y_train, X_val=None, y_val=None, sample_weight=None):
        if isinstance(model, (OfflineLGBMHead, DenoisedLinearHead)):
            return model.fit(X_train, y_train, X_val, y_val, sample_weight=sample_weight)
        return model.fit(X_train, y_train)

    def _eval_head(self, name: str, X: np.ndarray, y: np.ndarray, model) -> Dict[str, float]:
        mask = ~np.isnan(y)
        if mask.sum() < 10 or model is None:
            return {}
        X_m, y_m = X[mask], y[mask]
        if len(np.unique(y_m)) < 2:
            return {}
        proba = model.predict_proba(X_m)[:, 1]
        return {
            f"{name}_auc": roc_auc_score(y_m, proba),
            f"{name}_logloss": log_loss(y_m, proba),
            f"{name}_brier": brier_score_loss(y_m, proba),
        }

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (p_long, p_short) arrays."""
        p_long = np.full(X.shape[0], 0.5)
        p_short = np.full(X.shape[0], 0.5)
        if self.long_model is not None and self._fitted:
            try:
                p_long = self.long_model.predict_proba(X)[:, 1]
            except Exception:
                pass
        if self.short_model is not None and self._fitted:
            try:
                p_short = self.short_model.predict_proba(X)[:, 1]
            except Exception:
                pass
        return p_long, p_short

    def predict_single(self, factors: Dict[str, float]) -> Tuple[float, float]:
        """Predict for a single factor dict. Used in live trading."""
        X = prepare_features([factors])
        p_long, p_short = self.predict(X)
        return float(p_long[0]), float(p_short[0])

    def save(self, path: str | Path):
        with open(path, "wb") as f:
            pickle.dump({"long": _serialize_head(self.long_model),
                         "short": _serialize_head(self.short_model),
                         "type": self.model_type, "fitted": self._fitted}, f)

    def load(self, path: str | Path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.long_model = _deserialize_head(d["long"])
        self.short_model = _deserialize_head(d["short"])
        self.model_type = d["type"]
        self._fitted = d["fitted"]

    def export_linear_params(self) -> Optional[dict]:
        """Export scaler/coef/intercept for the Numba simulation path."""
        if not self._fitted or self.long_model is None or self.short_model is None:
            return None
        try:
            return {
                "long": _extract_linear_params(self.long_model),
                "short": _extract_linear_params(self.short_model),
            }
        except ValueError:
            return None


def _extract_linear_params(model) -> dict:
    if isinstance(model, DenoisedLinearHead):
        return model.export_linear_params()
    if isinstance(model, Pipeline):
        scaler = model.named_steps.get("scaler")
        lr = model.named_steps.get("lr")
        if scaler is None or lr is None:
            raise ValueError("Unsupported linear pipeline")
        scale = np.asarray(scaler.scale_, dtype=np.float64)
        scale = np.where(np.abs(scale) < 1e-12, 1.0, scale)
        return {
            "coef": np.asarray(lr.coef_[0], dtype=np.float64),
            "intercept": float(lr.intercept_[0]),
            "mean": np.asarray(scaler.mean_, dtype=np.float64),
            "scale": scale,
        }
    raise ValueError("Model does not expose linear parameters")


def _serialize_head(model):
    if isinstance(model, OfflineLGBMHead):
        return {"kind": "offline_lgbm", "state": model.to_state()}
    # DenoisedLinearHead, Pipeline, etc. — fall back to pickle
    return {"kind": "pickle", "state": model}


def _deserialize_head(payload):
    if isinstance(payload, dict) and "kind" in payload:
        if payload["kind"] == "offline_lgbm":
            return OfflineLGBMHead.from_state(payload["state"])
        if payload["kind"] == "pickle":
            return payload["state"]
    return payload


# ─────────────────────────────────────────────
# Edge computation (replaces old EV formula)
# ─────────────────────────────────────────────

def compute_edge(
    p_long: float,
    p_short: float,
) -> Tuple[float, float]:
    """
    Compute opportunity and directional edge.

    opportunity = P(tbs_long) + P(tbs_short)  — "will something happen?"
    edge = logit(P_long) - logit(P_short)     — directional signal in log-odds
           space, which amplifies the small probability differences that arise
           when both base rates are low (e.g. 2-5%).

    Returns (opportunity, edge).
    """
    opportunity = p_long + p_short
    # Log-odds amplifies directional signal when probabilities are compressed
    # near a low base rate.  e.g. p=0.055 vs 0.035 → prob diff=0.020 but
    # log-odds diff=0.47, a 24× amplification.
    eps = 1e-6
    p_l = np.clip(p_long, eps, 1.0 - eps)
    p_s = np.clip(p_short, eps, 1.0 - eps)
    edge = np.log(p_l / (1.0 - p_l)) - np.log(p_s / (1.0 - p_s))
    return opportunity, edge


# ─────────────────────────────────────────────
# Top-bucket evaluation
# ─────────────────────────────────────────────

def evaluate_top_buckets(
    p_long: np.ndarray,
    p_short: np.ndarray,
    labels: Dict[str, np.ndarray],
    suffix: str = "_2s",
) -> Dict[str, float]:
    """
    Evaluate model quality in the top prediction buckets where trades happen.

    For each bucket (top 1%, 2%, 5%):
      - P(UP_FIRST) and P(DOWN_FIRST) from Y_first_touch
      - TBS win rate (Y_tbs_long / Y_tbs_short)
      - Mean MFE

    Returns dict of metrics.
    """
    edge = p_long - p_short
    ft = labels.get(f"Y_first_touch{suffix}")
    tbs_l = labels.get(f"Y_tbs_long{suffix}")
    tbs_s = labels.get(f"Y_tbs_short{suffix}")
    mfe_l = labels.get(f"MFE_long{suffix}")
    mfe_s = labels.get(f"MFE_short{suffix}")

    if ft is None:
        return {}

    valid = ~np.isnan(ft)
    metrics = {}

    for pct_label, pct in [("top1pct", 99), ("top2pct", 98), ("top5pct", 95)]:
        # Long bucket: highest edge
        threshold_long = np.percentile(edge[valid], pct)
        long_mask = valid & (edge >= threshold_long)
        if long_mask.sum() > 0:
            ft_v = ft[long_mask]
            metrics[f"long_{pct_label}_n"] = float(long_mask.sum())
            metrics[f"long_{pct_label}_P_up_first"] = float((ft_v == 1).mean())
            metrics[f"long_{pct_label}_P_down_first"] = float((ft_v == -1).mean())
            if tbs_l is not None:
                tbs_v = tbs_l[long_mask]
                tbs_valid = ~np.isnan(tbs_v)
                if tbs_valid.sum() > 0:
                    metrics[f"long_{pct_label}_tbs_wr"] = float(tbs_v[tbs_valid].mean())
            if mfe_l is not None:
                mfe_v = mfe_l[long_mask]
                mfe_valid = ~np.isnan(mfe_v)
                if mfe_valid.sum() > 0:
                    metrics[f"long_{pct_label}_mean_mfe"] = float(mfe_v[mfe_valid].mean())

        # Short bucket: lowest edge (most negative)
        threshold_short = np.percentile(edge[valid], 100 - pct)
        short_mask = valid & (edge <= threshold_short)
        if short_mask.sum() > 0:
            ft_v = ft[short_mask]
            metrics[f"short_{pct_label}_n"] = float(short_mask.sum())
            metrics[f"short_{pct_label}_P_down_first"] = float((ft_v == -1).mean())
            metrics[f"short_{pct_label}_P_up_first"] = float((ft_v == 1).mean())
            if tbs_s is not None:
                tbs_v = tbs_s[short_mask]
                tbs_valid = ~np.isnan(tbs_v)
                if tbs_valid.sum() > 0:
                    metrics[f"short_{pct_label}_tbs_wr"] = float(tbs_v[tbs_valid].mean())
            if mfe_s is not None:
                mfe_v = mfe_s[short_mask]
                mfe_valid = ~np.isnan(mfe_v)
                if mfe_valid.sum() > 0:
                    metrics[f"short_{pct_label}_mean_mfe"] = float(mfe_v[mfe_valid].mean())

    return metrics


# ─────────────────────────────────────────────
# Evaluation metrics
# ─────────────────────────────────────────────

def evaluate_factors_vs_labels(
    factor_rows,
    labels: Dict[str, np.ndarray],
    label_name: str = "Y_tbs_long_2s",
) -> Dict[str, float]:
    """
    Evaluate each factor's individual AUC against a given label.
    Returns {factor_name: auc}.
    """
    X = prepare_features(factor_rows)
    y = labels[label_name]
    mask = ~np.isnan(y)
    if mask.sum() < 100:
        return {}
    X_m = X.values[mask] if hasattr(X, 'values') else X[mask]
    y_m = y[mask]
    if len(np.unique(y_m)) < 2:
        return {}

    result = {}
    for j, fname in enumerate(FACTOR_NAMES):
        try:
            auc = roc_auc_score(y_m, X_m[:, j])
            result[fname] = auc
        except ValueError:
            result[fname] = 0.5
    return result
