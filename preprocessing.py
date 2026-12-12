"""
数据加载、目标诊断与防泄漏预处理器。
所有插补 / 编码 / 缩放均封装在 ColumnTransformer 内部，
由交叉验证保证只在训练折上 fit。
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

TARGET = "SalePrice"
ID_COL = "Id"

# 依据 Ames 数据文档的语义分组（领域知识，非从数据学习）
NONE_COLS = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "MasVnrType",
]
ZERO_COLS = ["GarageYrBlt", "MasVnrArea"]


def load_data(path="data/train.csv"):
    """加载训练集，返回特征 DataFrame 与目标 Series。"""
    df = pd.read_csv(path)
    X = df.drop(columns=[ID_COL, TARGET]).copy()
    y = df[TARGET].astype(float).copy()
    return X, y


def diagnose_target(y):
    """打印目标分布诊断信息，供报告“数据层面”引用。"""
    print("=" * 60)
    print("[目标诊断]")
    print(f"样本数: {len(y)}")
    print(f"均值: {y.mean():.0f}  中位数: {y.median():.0f}")
    print(f"偏度: {y.skew():.3f}  峰度: {y.kurt():.3f}")
    print(f"最小值: {y.min():.0f}  最大值: {y.max():.0f}")
    print("=" * 60)


def build_preprocessor(X):
    """
    构建防泄漏预处理器。
    - 数值列：中位数插补 + 标准化；零值语义列：常数 0 插补 + 标准化
    - 类别列：'None' 语义列填 'None'，其余填众数；统一 one-hot
    返回未拟合的 ColumnTransformer。
    """
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(include="object").columns.tolist()

    zero_cols = [c for c in num_cols if c in ZERO_COLS]
    median_cols = [c for c in num_cols if c not in ZERO_COLS]
    none_cols = [c for c in cat_cols if c in NONE_COLS]
    mode_cols = [c for c in cat_cols if c not in NONE_COLS]

    num_median_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    num_zero_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ("scaler", StandardScaler()),
    ])
    cat_none_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    cat_mode_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num_median", num_median_pipe, median_cols),
            ("num_zero", num_zero_pipe, zero_cols),
            ("cat_none", cat_none_pipe, none_cols),
            ("cat_mode", cat_mode_pipe, mode_cols),
        ],
        remainder="drop",
    )
    print(f"[预处理器] 数值中位数列 {len(median_cols)}，数值零值列 {len(zero_cols)}，"
          f"类别 None 列 {len(none_cols)}，类别众数列 {len(mode_cols)}")
    return pre


def inverse_transform(y_pred_log):
    """log1p 预测逆变换并截断负值。"""
    return np.clip(np.expm1(y_pred_log), 0, None)