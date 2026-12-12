
import matplotlib
matplotlib.use("Agg")  # 服务器环境保存图片用；本地交互可注释掉
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold

from preprocessing import load_data, diagnose_target, build_preprocessor
import train_eval
import explain


def main():
    # 1. 数据层面
    X, y = load_data("data/train.csv")
    diagnose_target(y)
    preprocessor = build_preprocessor(X)

    # 目标分布图
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    y.hist(bins=50, ax=axes[0]); axes[0].set_title("Raw SalePrice")
    import numpy as np
    np.log1p(y).hist(bins=50, ax=axes[1]); axes[1].set_title("log1p(SalePrice)")
    fig.tight_layout(); fig.savefig("target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. 方法层面 + 验证层面
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    out = train_eval.main(X, y, preprocessor, cv)

    # 残差图
    resid = out["residuals"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    axes[0].scatter(resid["y_pred"], resid["residual"], s=8, alpha=0.5)
    axes[0].axhline(0, color="red", lw=0.8)
    axes[0].set_xlabel("OOF predicted SalePrice"); axes[0].set_ylabel("Residual")
    axes[0].set_title("Residual vs Predicted")
    axes[1].scatter(resid["GrLivArea"], resid["residual"], s=8, alpha=0.5)
    axes[1].axhline(0, color="red", lw=0.8)
    axes[1].set_xlabel("GrLivArea"); axes[1].set_title("Residual vs GrLivArea")
    axes[2].scatter(resid["OverallQual"], resid["residual"], s=8, alpha=0.5)
    axes[2].axhline(0, color="red", lw=0.8)
    axes[2].set_xlabel("OverallQual"); axes[2].set_title("Residual vs OverallQual")
    fig.tight_layout(); fig.savefig("residuals.png", dpi=150)
    plt.close(fig)

    # 3. 分析层面
    explain.main(X, y)



if __name__ == "__main__":
    main()