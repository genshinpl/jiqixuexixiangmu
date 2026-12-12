"""
消融矩阵、配对 Wilcoxon 检验、单次划分对照、折外残差、GroupKFold。
所有指标在原始 SalePrice 尺度上计算。
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold, RepeatedStratifiedKFold, GroupKFold,
    train_test_split, cross_val_predict,
)
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from preprocessing import build_preprocessor, inverse_transform


def get_models():
    """返回未拟合的模型字典。"""
    return {
        "Ridge": Ridge(alpha=10.0),
        "RF": RandomForestRegressor(
            n_estimators=400, max_depth=20, random_state=42, n_jobs=-1
        ),
        "HGBR": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31, random_state=42
        ),
    }


def make_target_bins(y, q=10):
    """目标分位数箱，用于回归任务的分层划分。"""
    return pd.qcut(y, q=q, labels=False, duplicates="drop")


def _metrics(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def run_ablation(X, y, preprocessor, cv, target_modes=("raw", "log1p")):
    """
    目标变换 × 模型消融。返回逐折指标长表，便于后续配对检验。
    指标统一在原始价格尺度计算。
    """
    y_bins = make_target_bins(y)
    records = []
    for target_mode in target_modes:
        y_fit = np.log1p(y) if target_mode == "log1p" else y.values
        for model_name, reg in get_models().items():
            pipe = Pipeline([("prep", preprocessor), ("reg", reg)])
            for fold, (tr, va) in enumerate(cv.split(X, y_bins)):
                X_tr, X_va = X.iloc[tr], X.iloc[va]
                pipe.fit(X_tr, y_fit[tr] if hasattr(y_fit, "__getitem__") else y_fit)
                pred = pipe.predict(X_va)
                pred = inverse_transform(pred) if target_mode == "log1p" else np.clip(pred, 0, None)
                m = _metrics(y.iloc[va].values, pred)
                m.update({"target": target_mode, "model": model_name, "fold": fold})
                records.append(m)
    return pd.DataFrame(records)


def summarize_ablation(ablation_df):
    """按 target × model 汇总均值与标准差，对应报告表 1。"""
    summary = (
        ablation_df.groupby(["target", "model"])[["rmse", "mae", "r2"]]
        .agg(["mean", "std"])
        .round(3)
    )
    print("\n[表 1] 目标变换 × 模型 交叉验证结果")
    print(summary)
    return summary


def paired_wilcoxon(ablation_df, metric="mae"):
    """
    同一模型下 log1p 与 raw 的逐折配对 Wilcoxon 检验，对应报告表 3。
    需要目标变换在同一 cv 划分上逐折对齐（fold 编号一致）。
    """
    print("\n[表 3] 配对 Wilcoxon 检验（log1p vs raw）")
    rows = []
    for model in ablation_df["model"].unique():
        sub = ablation_df[ablation_df["model"] == model]
        raw = sub[sub["target"] == "raw"].sort_values("fold")[metric].values
        log = sub[sub["target"] == "log1p"].sort_values("fold")[metric].values
        diff = log - raw  # 负值表示 log1p 误差更低
        if np.allclose(diff, 0):
            stat, p = np.nan, 1.0
        else:
            stat, p = wilcoxon(log, raw)
        rows.append({
            "model": model,
            "median_mae_diff_log_minus_raw": round(float(np.median(diff)), 1),
            "wilcoxon_stat": stat,
            "p_value": round(float(p), 4),
            "significant_at_0.05": bool(p < 0.05),
        })
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


def repeated_cv_pairwise(X, y, preprocessor, n_repeats=10, n_splits=5):
    """
    重复分层 CV 下的配对检验（更稳健的版本，对应报告 4.3 节）。
    返回 50 个配对 MAE 差值（log1p - raw），按模型分别输出 Wilcoxon 结果。
    """
    y_bins = make_target_bins(y)
    rcv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=42
    )
    print(f"\n[重复 CV 配对检验] {n_repeats} 次重复 × {n_splits} 折")
    all_rows = []
    for model_name, reg in get_models().items():
        maes = {"raw": [], "log1p": []}
        pipe = Pipeline([("prep", preprocessor), ("reg", reg)])
        for tr, va in rcv.split(X, y_bins):
            for mode in ("raw", "log1p"):
                y_fit = np.log1p(y.values) if mode == "log1p" else y.values
                pipe.fit(X.iloc[tr], y_fit[tr])
                pred = pipe.predict(X.iloc[va])
                pred = inverse_transform(pred) if mode == "log1p" else np.clip(pred, 0, None)
                maes[mode].append(mean_absolute_error(y.iloc[va].values, pred))
        diff = np.array(maes["log1p"]) - np.array(maes["raw"])
        stat, p = wilcoxon(maes["log1p"], maes["raw"])
        all_rows.append({
            "model": model_name,
            "n_pairs": len(diff),
            "median_diff": round(float(np.median(diff)), 1),
            "p_value": round(float(p), 4),
        })
    out = pd.DataFrame(all_rows)
    print(out.to_string(index=False))
    return out


def single_split_vs_cv(X, y, preprocessor, cv):
    """
    单次 80/20 划分 vs 5 折 CV，对应报告表 2。
    这里统一使用 HGBR + log1p，便于对照。
    """
    pipe = Pipeline([
        ("prep", preprocessor),
        ("reg", HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31, random_state=42)),
    ])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipe.fit(X_tr, np.log1p(y_tr))
    pred_single = inverse_transform(pipe.predict(X_te))
    mae_single = mean_absolute_error(y_te, pred_single)

    y_bins = make_target_bins(y)
    cv_maes = []
    for tr, va in cv.split(X, y_bins):
        pipe.fit(X.iloc[tr], np.log1p(y.iloc[tr]))
        pred = inverse_transform(pipe.predict(X.iloc[va]))
        cv_maes.append(mean_absolute_error(y.iloc[va], pred))

    print("\n[表 2] 单次划分 vs 交叉验证（HGBR + log1p）")
    print(f"单次 80/20 划分 MAE: {mae_single:.0f}（验证集 {len(y_te)} 条）")
    print(f"5 折 CV MAE: {np.mean(cv_maes):.0f} ± {np.std(cv_maes):.0f}")
    return {"single_split_mae": mae_single,
            "cv_mae_mean": float(np.mean(cv_maes)),
            "cv_mae_std": float(np.std(cv_maes))}


def oof_residuals(X, y, preprocessor, cv):
    """
    折外预测的残差诊断，返回 DataFrame 供绘图。
    对应报告 6.2 节。
    """
    y_bins = make_target_bins(y)
    pipe = Pipeline([
        ("prep", preprocessor),
        ("reg", HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31, random_state=42)),
    ])
    oof_log = cross_val_predict(pipe, X, np.log1p(y), cv=cv.split(X, y_bins))
    oof_pred = inverse_transform(oof_log)
    resid = y.values - oof_pred
    df = pd.DataFrame({
        "y_true": y.values,
        "y_pred": oof_pred,
        "residual": resid,
        "GrLivArea": X["GrLivArea"].values,
        "OverallQual": X["OverallQual"].values,
    })
    print("\n[折外残差] 残差均值 {:.0f}，残差标准差 {:.0f}".format(
        df["residual"].mean(), df["residual"].std()))
    return df


def group_kfold_check(X, y, preprocessor, n_splits=5):
    """
    以 Neighborhood 为组的 GroupKFold，对应报告表 4。
    """
    pipe = Pipeline([
        ("prep", preprocessor),
        ("reg", HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31, random_state=42)),
    ])
    gkf = GroupKFold(n_splits=n_splits)
    maes = []
    for tr, va in gkf.split(X, y, groups=X["Neighborhood"].values):
        pipe.fit(X.iloc[tr], np.log1p(y.iloc[tr]))
        pred = inverse_transform(pipe.predict(X.iloc[va]))
        maes.append(mean_absolute_error(y.iloc[va], pred))
    print("\n[表 4] GroupKFold（按 Neighborhood）")
    print(f"MAE: {np.mean(maes):.0f} ± {np.std(maes):.0f}")
    return {"group_cv_mae_mean": float(np.mean(maes)),
            "group_cv_mae_std": float(np.std(maes))}


def main(X, y, preprocessor, cv):
    ablation_df = run_ablation(X, y, preprocessor, cv)
    summarize_ablation(ablation_df)
    paired_wilcoxon(ablation_df)
    single_split_vs_cv(X, y, preprocessor, cv)
    resid_df = oof_residuals(X, y, preprocessor, cv)
    group_kfold_check(X, y, preprocessor)
    return {"ablation": ablation_df, "residuals": resid_df}