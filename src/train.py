"""Предсказание вероятности отклика клиента на предложение (Bank Marketing, UCI / OpenML 1461).

Пайплайн: загрузка -> признаки -> сравнение моделей (LogReg / HistGradientBoosting / CatBoost)
-> калибровка -> оценка на отложенном тесте -> сохранение артефактов.
Переобучение одной командой: python src/train.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.frozen import FrozenEstimator
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"

COLUMNS = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
           "contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome"]
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def load() -> tuple[pd.DataFrame, pd.Series]:
    d = fetch_openml(data_id=1461, as_frame=True, parser="liac-arff")
    X = d.data.copy()
    X.columns = COLUMNS
    y = (d.target.astype(str) == "2").astype(int)
    return X, y


def make_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    # duration известна только ПОСЛЕ звонка -> утечка таргета, в прод-модели её быть не может
    X = X.drop(columns=["duration"])
    for c in ["age", "balance", "day", "campaign", "pdays", "previous"]:
        X[c] = X[c].astype(float)
    X["month_num"] = X["month"].astype(str).map(MONTHS)
    X["was_contacted_before"] = (X["pdays"] != -1).astype(int)
    X["pdays"] = X["pdays"].where(X["pdays"] != -1, np.nan)
    X["balance_log"] = np.sign(X["balance"]) * np.log1p(X["balance"].abs())
    X["prev_success"] = (X["poutcome"].astype(str) == "success").astype(int)
    X["contacts_total"] = X["campaign"] + X["previous"]
    return X


def metrics(y, p) -> dict:
    order = np.argsort(-p)
    top10 = order[: len(p) // 10]
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "logloss": round(log_loss(y, p), 4),
        "brier": round(brier_score_loss(y, p), 4),
        "lift_top10": round(y.iloc[top10].mean() / y.mean(), 2),
    }


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    X, y = load()
    X = make_features(X)
    cat_cols = [c for c in X.columns if X[c].dtype.name in ("category", "object")]
    num_cols = [c for c in X.columns if c not in cat_cols]
    for c in cat_cols:
        X[c] = X[c].astype(str)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=SEED)
    print(f"train={len(X_fit)} calib={len(X_cal)} test={len(X_te)}  positive rate={y.mean():.3f}")

    # --- бейзлайн: логистическая регрессия
    pre = ColumnTransformer([
        ("num", make_pipeline(StandardScaler()), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    logreg = make_pipeline(pre, LogisticRegression(max_iter=2000, C=0.5))
    logreg.fit(X_fit.fillna({"pdays": 999}), y_fit)

    # --- HistGradientBoosting (LightGBM-подобный бустинг из sklearn)
    X_fit_h, X_te_h = (d.astype({c: "category" for c in cat_cols}) for d in (X_fit, X_te))
    hgb = HistGradientBoostingClassifier(max_iter=1000, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=40, l2_regularization=1.0,
                                         categorical_features="from_dtype", early_stopping=True,
                                         validation_fraction=0.15, n_iter_no_change=50, random_state=SEED)
    hgb.fit(X_fit_h, y_fit)

    # --- CatBoost: CV на train для честной оценки + подбор числа деревьев
    cv_auc, best_iters = [], []
    for tr_idx, va_idx in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_fit, y_fit):
        m = CatBoostClassifier(iterations=3000, learning_rate=0.05, depth=6, l2_leaf_reg=5,
                               eval_metric="AUC", random_seed=SEED, verbose=0, od_type="Iter", od_wait=150)
        m.fit(X_fit.iloc[tr_idx], y_fit.iloc[tr_idx], cat_features=cat_cols,
              eval_set=(X_fit.iloc[va_idx], y_fit.iloc[va_idx]))
        cv_auc.append(m.get_best_score()["validation"]["AUC"])
        best_iters.append(m.get_best_iteration())
    n_iter = int(np.mean(best_iters) * 1.1)
    print(f"CatBoost CV ROC-AUC: {np.mean(cv_auc):.4f} ± {np.std(cv_auc):.4f}, iters={n_iter}")
    cb = CatBoostClassifier(iterations=n_iter, learning_rate=0.05, depth=6, l2_leaf_reg=5,
                            random_seed=SEED, verbose=0)
    cb.fit(X_fit, y_fit, cat_features=cat_cols)

    # --- калибровка вероятностей на отдельной выборке
    cb_cal = CalibratedClassifierCV(FrozenEstimator(cb), method="isotonic").fit(X_cal, y_cal)

    preds = {
        "LogisticRegression": logreg.predict_proba(X_te.fillna({"pdays": 999}))[:, 1],
        "HistGradientBoosting": hgb.predict_proba(X_te_h)[:, 1],
        "CatBoost": cb.predict_proba(X_te)[:, 1],
        "CatBoost + isotonic": cb_cal.predict_proba(X_te)[:, 1],
    }
    results = {name: metrics(y_te, p) for name, p in preds.items()}
    results["_catboost_cv_auc"] = {"mean": round(float(np.mean(cv_auc)), 4), "std": round(float(np.std(cv_auc)), 4)}
    print(pd.DataFrame({k: v for k, v in results.items() if not k.startswith("_")}).T.to_string())
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    # --- важность признаков
    imp = pd.Series(cb.get_feature_importance(), index=X_fit.columns).sort_values(ascending=False)
    imp.round(2).to_csv(REPORTS / "feature_importance.csv", header=["importance"])

    # --- графики калибровки
    fig, ax = plt.subplots(figsize=(5, 5))
    for name in ["LogisticRegression", "CatBoost", "CatBoost + isotonic"]:
        fr, mp = calibration_curve(y_te, preds[name], n_bins=10, strategy="quantile")
        ax.plot(mp, fr, marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="Предсказанная вероятность", ylabel="Доля откликов", title="Калибровка на тесте")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "calibration.png", dpi=120)

    joblib.dump({"model": cb_cal, "cat_cols": cat_cols, "features": list(X_fit.columns)},
                ARTIFACTS / "model.joblib")
    print("saved:", ARTIFACTS / "model.joblib")


if __name__ == "__main__":
    main()
