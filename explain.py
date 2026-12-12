"""
SHAP 三层分析：全局方向、共线交互、SHAP 引导降维（折内无泄漏）。
使用随机森林回归器（TreeExplainer 支持稳定）。
"""

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import mean_absolute_error

from preprocessing import build_preprocessor, inverse_transform
from train_eval import make_target_bins


def fit_rf_and_shap(X, y):
    """
    在完整训练集上拟合 RF（log1p 目标），返回解释器、SHAP 值与变换后特征名。
    注意：此处的 SHAP 用于解释性分析；性能结论仍以交叉验证为准。
    """
    pre = build_preprocessor(X)
    pipe = Pipeline([
        ("prep", pre),
        ("reg", RandomForestRegressor(
            n_estimators=300, max_depth=20, random_state=42, n_jobs=-1)),
    ])
    pipe.fit(X, np.log1p(y))
    prep_fitted = pipe.named_steps["prep"]
    reg = pipe.named_steps["reg"]

    X_trans = prep_fitted.transform(X)
    feature_names = prep_fitted.get_feature_names_out()
    X_trans_df = pd.DataFrame(X_trans, columns=feature_names)

    explainer = shap.TreeExplainer(reg)
    shap_values = explainer.shap_values(X_trans_df)
    return pipe, explainer, X_trans_df, shap_values, feature_names


def global_summary(shap_values, X_trans_df):
    """全局 summary plot（bar + beeswarm），对应报告 5.1 节。"""
    print("\n[SHAP 全局] 平均绝对 SHAP Top-15")
    mean_abs = np.abs(shap_values).mean(axis=0)
    top = pd.Series(mean_abs, index=X_trans_df.columns).sort_values(ascending=False).head(15)
    print(top.round(4).to_string())
    shap.summary_plot(shap_values, X_trans_df, plot_type="bar", show=True)
    shap.summary_plot(shap_values, X_trans_df, show=True)
    return top


def dependence_for(feature_substr, shap_values, X_trans_df, feature_names):
    """
    指定特征的 dependence plot，用于观察阈值效应（对应报告 5.1 节）。
    """
    cols = [c for c in feature_names if feature_substr in c]
    if not cols:
        print(f"[提示] 未找到包含 '{feature_substr}' 的特征列")
        return
    for c in cols[:2]:  # 最多画两列（one-hot 会产生多列）
        idx = list(feature_names).index(c)
        shap.dependence_plot(idx, shap_values, X_trans_df,
                             interaction_index=None, show=True)


def collinearity_interaction(explainer, X_trans_df, feature_a, feature_b, n_sample=800):
    """
    计算共线特征对的平均绝对 SHAP 交互值，对应报告 5.2 节。
    """
    names = list(X_trans_df.columns)
    cols_a = [c for c in names if feature_a in c]
    cols_b = [c for c in names if feature_b in c]
    if not cols_a or not cols_b:
        print(f"[提示] 未找到特征对 {feature_a} / {feature_b}")
        return None
    sample = X_trans_df.sample(min(n_sample, len(X_trans_df)), random_state=42)
    inter = explainer.shap_interaction_values(sample)
    mean_abs = np.abs(inter).mean(axis=0)
    pairs = []
    for ca in cols_a:
        for cb in cols_b:
            if ca == cb:
                continue
            ia, ib = names.index(ca), names.index(cb)
            pairs.append({"pair": f"{ca} × {cb}", "mean_abs_interaction": mean_abs[ia, ib]})
    out = pd.DataFrame(pairs).sort_values("mean_abs_interaction", ascending=False).head(5)
    print(f"\n[SHAP 交互] {feature_a} 与 {feature_b} 的平均绝对交互值 Top-5")
    print(out.to_string(index=False))
    return out


def shap_guided_reduction(X, y, ks=(10, 20, 40), n_splits=5):
    """
    SHAP 引导特征精简：每折内用 RF + TreeExplainer 排序，
    在 Top-k 子矩阵上训练 HGBR 并在验证折评估，对应报告表 5。
    SHAP 排序完全在训练折内完成，验证折不参与选择。
    """
    y_bins = make_target_bins(y)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results = {k: [] for k in list(ks) + ["full"]}

    for tr, va in cv.split(X, y_bins):
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        y_tr_log = np.log1p(y.iloc[tr])

        pre = build_preprocessor(X_tr)
        rf = Pipeline([
            ("prep", pre),
            ("reg", RandomForestRegressor(
                n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)),
        ])
        rf.fit(X_tr, y_tr_log)
        prep_fitted = rf.named_steps["prep"]
        X_tr_trans = prep_fitted.transform(X_tr)
        X_va_trans = prep_fitted.transform(X_va)
        names = prep_fitted.get_feature_names_out()

        explainer = shap.TreeExplainer(rf.named_steps["reg"])
        sv = explainer.shap_values(pd.DataFrame(X_tr_trans, columns=names))
        rank = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)

        def eval_subset(cols):
            hgbr = HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.06, max_leaf_nodes=31, random_state=42)
            hgbr.fit(pd.DataFrame(X_tr_trans, columns=names)[cols], y_tr_log)
            pred_log = hgbr.predict(pd.DataFrame(X_va_trans, columns=names)[cols])
            pred = inverse_transform(pred_log)
            return mean_absolute_error(y.iloc[va].values, pred)

        results["full"].append(eval_subset(names.tolist()))
        for k in ks:
            results[k].append(eval_subset(rank.head(k).index.tolist()))

    print("\n[表 5] SHAP 引导特征精简（折内选择，HGBR + log1p）")
    rows = []
    full_mean = np.mean(results["full"])
    for k, v in results.items():
        rows.append({
            "features": k,
            "mae_mean": round(float(np.mean(v)), 0),
            "mae_std": round(float(np.std(v)), 0),
            "delta_vs_full": round(float(np.mean(v) - full_mean), 0),
        })
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


def main(X, y):
    pipe, explainer, X_trans_df, sv, names = fit_rf_and_shap(X, y)
    top = global_summary(sv, X_trans_df)
    dependence_for("OverallQual", sv, X_trans_df, names)
    dependence_for("GrLivArea", sv, X_trans_df, names)
    collinearity_interaction(explainer, X_trans_df, "GarageCars", "GarageArea")
    collinearity_interaction(explainer, X_trans_df, "TotalBsmtSF", "1stFlrSF")
    reduction = shap_guided_reduction(X, y)
    return {"top_features": top, "shap_reduction": reduction}