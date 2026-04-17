"""
测井岩相分类图形程序。

这个文件把数据读取、特征匹配、模型训练、模型保存、加载模型预测、
预测结果后处理以及薄层去除等流程集中在一个界面程序中，方便现场或解释人员直接操作。
主要目标是让“训练样本”和“预测曲线”之间的关系透明可控，并把每一步结果清晰展示出来。
"""


from __future__ import annotations

import json
import pickle
import sys
import traceback
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
try:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
except Exception:
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Patch
try:
    from PyQt6.QtCore import QObject, QThread, Qt, pyqtSignal
    from PyQt6.QtWidgets import (
        QApplication,
        QAbstractItemView,
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QInputDialog,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QProgressBar,
        QSpinBox,
        QStackedWidget,
        QSplitter,
        QTabWidget,
        QTableWidget,
        QTableWidgetItem,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
    USING_PYQT6 = True
except ImportError:
    from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal
    from PyQt5.QtWidgets import (
        QApplication,
        QAbstractItemView,
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QInputDialog,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QProgressBar,
        QSpinBox,
        QStackedWidget,
        QSplitter,
        QTabWidget,
        QTableWidget,
        QTableWidgetItem,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
    USING_PYQT6 = False
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, RobustScaler, StandardScaler

try:
    import lasio
except ImportError:
    lasio = None

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
except ImportError:
    SMOTE = None
    ImbPipeline = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None
    nn = None
    F = None
    optim = None
    DataLoader = None
    TensorDataset = None


plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

TEXT_ENCODINGS = ["utf-8-sig", "gb18030", "gbk", "utf-16", "latin1"]
DEPTH_CANDIDATES = ("DEPTH", "DEPT", "深度", "MD")
FACIES_CANDIDATES = ("FACIES", "岩相", "LITH", "LITHOLOGY", "CLASS", "LABEL")
PREVIEW_ROWS = 80
MODEL_FILE_FILTER = "模型文件 (*.lithmodel *.pkl)"
TORCH_AVAILABLE = torch is not None and nn is not None and optim is not None
MODEL_BUNDLE_FORMAT_VERSION = 2

ALGORITHM_OPTIONS = [
    ("naive_bayes", "朴素贝叶斯"),
    ("decision_tree", "决策树"),
    ("random_forest", "随机森林"),
    ("gradient_boosting", "GBDT 提升树"),
    ("knn", "KNN 邻近分类"),
    ("svm", "SVM 支持向量机"),
    ("feedback_nn", "自反馈神经网络"),
    ("cnn_1d", "1D CNN"),
    ("resnet_1d", "1D ResNet"),
    ("unet_1d", "1D UNet"),
]
ALGORITHM_NAME_MAP = dict(ALGORITHM_OPTIONS)
TREE_MODEL_KEYS = {"decision_tree", "random_forest", "gradient_boosting"}
TORCH_MODEL_KEYS = {"feedback_nn", "cnn_1d", "resnet_1d", "unet_1d"}
TUNING_PROFILE_OPTIONS = [
    ("fast", "快速"),
    ("standard", "标准"),
    ("full", "充分"),
]
SCALING_METHOD_OPTIONS = [
    ("zscore", "Z-Score"),
    ("minmax", "Min-Max"),
    ("robust", "Robust"),
]
SCALING_METHOD_NAME_MAP = dict(SCALING_METHOD_OPTIONS)

if USING_PYQT6:
    QT_HORIZONTAL = Qt.Orientation.Horizontal
    QT_VERTICAL = Qt.Orientation.Vertical
    QT_CHECKED = Qt.CheckState.Checked
    QT_UNCHECKED = Qt.CheckState.Unchecked
    QT_USER_ROLE = Qt.ItemDataRole.UserRole
    QT_ITEM_IS_USER_CHECKABLE = Qt.ItemFlag.ItemIsUserCheckable
    DIALOG_ACCEPTED = QDialog.DialogCode.Accepted
    BUTTONBOX_OK = QDialogButtonBox.StandardButton.Ok
    BUTTONBOX_CLOSE = QDialogButtonBox.StandardButton.Close
    BUTTON_ROLE_ACTION = QDialogButtonBox.ButtonRole.ActionRole
    BUTTON_ROLE_ACCEPT = QDialogButtonBox.ButtonRole.AcceptRole
    BUTTON_ROLE_REJECT = QDialogButtonBox.ButtonRole.RejectRole
    AIV_NO_SELECTION = QAbstractItemView.SelectionMode.NoSelection
    AIV_NO_EDIT_TRIGGERS = QAbstractItemView.EditTrigger.NoEditTriggers
    AIV_SELECT_ROWS = QAbstractItemView.SelectionBehavior.SelectRows
else:
    QT_HORIZONTAL = Qt.Horizontal
    QT_VERTICAL = Qt.Vertical
    QT_CHECKED = Qt.Checked
    QT_UNCHECKED = Qt.Unchecked
    QT_USER_ROLE = Qt.UserRole
    QT_ITEM_IS_USER_CHECKABLE = Qt.ItemIsUserCheckable
    DIALOG_ACCEPTED = QDialog.Accepted
    BUTTONBOX_OK = QDialogButtonBox.Ok
    BUTTONBOX_CLOSE = QDialogButtonBox.Close
    BUTTON_ROLE_ACTION = QDialogButtonBox.ActionRole
    BUTTON_ROLE_ACCEPT = QDialogButtonBox.AcceptRole
    BUTTON_ROLE_REJECT = QDialogButtonBox.RejectRole
    AIV_NO_SELECTION = QAbstractItemView.NoSelection
    AIV_NO_EDIT_TRIGGERS = QAbstractItemView.NoEditTriggers
    AIV_SELECT_ROWS = QAbstractItemView.SelectRows


def dialog_exec(dialog: QDialog) -> int:
    return dialog.exec() if USING_PYQT6 else dialog.exec_()


def app_exec(app: QApplication) -> int:
    return app.exec() if USING_PYQT6 else app.exec_()


def normalize_name(name: object) -> str:
    """
    将列名统一转换为便于匹配的标准形式，去掉空格和符号后只保留字母数字，主要用于训练曲线与预测曲线的名称对齐。
    """
    text = str(name).strip().upper()
    return "".join(ch for ch in text if ch.isalnum())


def scaling_method_label(method_key: Optional[str]) -> str:
    """
    把内部标准化方法键转换成界面可读名称，未知值时回退到 Z-Score。
    """
    normalized = str(method_key or "").strip().lower()
    if normalized == "none":
        return "关闭"
    return SCALING_METHOD_NAME_MAP.get(normalized, SCALING_METHOD_NAME_MAP["zscore"])


def format_scaling_text(enabled: bool, method_key: Optional[str]) -> str:
    """
    把“是否标准化 + 标准化方式”组合成统一展示文本，便于摘要区和检查弹窗复用。
    """
    return f"启用 / {scaling_method_label(method_key)}" if enabled else "关闭"


def sanitize_filename_part(text: object) -> str:
    """
    清理文件名中的非法字符，尽量保留中文和字母数字，方便模型文件自动命名。
    """
    sanitized = str(text or "").strip()
    for invalid_char in '<>:"/\\|?*':
        sanitized = sanitized.replace(invalid_char, "_")
    sanitized = "_".join(part for part in sanitized.replace("　", " ").split() if part)
    return sanitized.strip(" ._") or "模型"


def build_mapped_progress_callback(
    start_value: int,
    end_value: int,
    prefix: str,
    emit_func: Callable[[int, str], None],
) -> Callable[[Optional[float], str, bool], None]:
    """
    把子阶段进度映射到总进度区间，训练线程和主线程都复用这套换算逻辑。
    """
    start = int(start_value)
    end = int(end_value)
    width = max(end - start, 0)

    def callback(progress_fraction: Optional[float], message: str, busy: bool = False) -> None:
        full_message = f"{prefix}{message}" if prefix else message
        if busy or progress_fraction is None:
            emit_func(start, f"{full_message}（进行中）")
            return
        fraction = min(max(float(progress_fraction), 0.0), 1.0)
        emit_func(start + int(round(width * fraction)), full_message)

    return callback


def create_feature_scaler(method_key: str):
    """
    根据当前选择的标准化方式创建对应缩放器实例，训练和预测都复用这套工厂逻辑。
    """
    normalized = str(method_key or "").strip().lower()
    if normalized == "zscore":
        return StandardScaler()
    if normalized == "minmax":
        return MinMaxScaler()
    if normalized == "robust":
        return RobustScaler()
    raise ValueError(f"不支持的标准化方式: {method_key}")


def make_unique_columns(columns: Sequence[object]) -> List[str]:
    """
    为重复列名补充唯一后缀，防止同名列在后续处理时发生冲突。
    """
    seen: Dict[str, int] = {}
    unique: List[str] = []
    for raw_name in columns:
        name = str(raw_name).strip() or "UNNAMED"
        count = seen.get(name, 0)
        unique_name = name if count == 0 else f"{name}_{count + 1}"
        unique.append(unique_name)
        seen[name] = count + 1
    return unique


def guess_column(columns: Sequence[str], candidates: Sequence[str], fallback_first: bool = False) -> str:
    """
    按照候选字段名列表自动猜测最可能的列名，用于深度字段和岩相字段的默认识别。
    """
    normalized = {normalize_name(column): column for column in columns}
    for candidate in candidates:
        column = normalized.get(normalize_name(candidate))
        if column:
            return column
    return columns[0] if columns and fallback_first else ""


def infer_numeric_columns(dataframe: pd.DataFrame, sample_size: int = 500) -> List[str]:
    """
    从数据表中筛选出大概率为数值曲线的列，为训练曲线候选列表和预测曲线检查提供基础。
    """
    numeric_columns: List[str] = []
    for column in dataframe.columns:
        sample = dataframe[column].dropna().head(sample_size)
        if sample.empty:
            continue
        numeric_sample = pd.to_numeric(sample, errors="coerce")
        if numeric_sample.notna().mean() >= 0.6:
            numeric_columns.append(column)
    return numeric_columns


def build_normalized_column_map(columns: Sequence[str]) -> Dict[str, List[str]]:
    """
    把列名整理成标准键到原始列名列表的映射，方便做曲线匹配。
    """
    mapping: Dict[str, List[str]] = {}
    for column in columns:
        key = normalize_name(column)
        if not key:
            continue
        mapping.setdefault(key, []).append(column)
    return mapping


def read_delimited_text(path: Path) -> pd.DataFrame:
    """
    尝试用多种编码和分隔方式读取文本数据文件，提升兼容性。
    """
    attempts = []
    read_modes = (
        {"sep": None, "engine": "python"},
        {"sep": ",", "engine": "python"},
        {"sep": "\t", "engine": "python"},
        {"sep": r"\s+", "engine": "python"},
    )

    for encoding in TEXT_ENCODINGS:
        for mode in read_modes:
            try:
                dataframe = pd.read_csv(
                    path,
                    encoding=encoding,
                    on_bad_lines="skip",
                    **mode,
                )
                if dataframe.shape[1] <= 1 and mode["sep"] in (None, ",", "\t"):
                    continue
                if not dataframe.empty or dataframe.shape[1] > 1:
                    return dataframe
            except Exception as exc:
                attempts.append(f"{encoding} / {mode['sep']}: {exc}")

    raise ValueError(f"无法识别文本文件格式: {path.name}\n" + "\n".join(attempts[-4:]))


def read_las_file(path: Path) -> pd.DataFrame:
    """
    读取测井数据文件并整理成统一的数据表结构。
    """
    if lasio is None:
        raise ValueError("当前环境未安装 lasio，无法读取 LAS 文件。")

    las = lasio.read(path)
    dataframe = las.df().reset_index()
    if dataframe.empty:
        raise ValueError(f"{path.name} 没有可读取的曲线数据。")

    dataframe.columns = make_unique_columns(dataframe.columns)
    return dataframe


def read_dataset(path: str) -> pd.DataFrame:
    """
    根据文件类型选择对应读取方式，并返回统一的数据表。
    """
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix in {".xlsx", ".xls"}:
        dataframe = pd.read_excel(file_path)
    elif suffix == ".las":
        dataframe = read_las_file(file_path)
    elif suffix in {".csv", ".txt", ".dat"}:
        dataframe = read_delimited_text(file_path)
    else:
        raise ValueError(f"暂不支持的文件类型: {suffix or '无扩展名'}")

    if dataframe.empty:
        raise ValueError(f"{file_path.name} 中没有可用数据。")

    dataframe = dataframe.copy()
    dataframe.columns = make_unique_columns(dataframe.columns)
    return dataframe


def _curve_order_from_payload(payload: dict) -> List[str]:
    """
    从数据库测井负载中恢复曲线顺序，优先使用保存的顺序字段并自动去重。
    """
    def _is_curve_series(value: object) -> bool:
        return isinstance(value, np.ndarray) or (
            isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
        )

    ordered_names: List[str] = []
    seen: set[str] = set()

    declared_order = payload.get("__curve_order__")
    if isinstance(declared_order, list):
        for raw_name in declared_order:
            curve_name = str(raw_name or "").strip()
            if (
                not curve_name
                or curve_name == "depth"
                or curve_name in seen
                or not _is_curve_series(payload.get(curve_name))
            ):
                continue
            ordered_names.append(curve_name)
            seen.add(curve_name)

    for raw_name in payload.keys():
        curve_name = str(raw_name or "").strip()
        if (
            not curve_name
            or curve_name in {"depth", "__curve_order__", "__units__"}
            or curve_name in seen
            or not _is_curve_series(payload.get(curve_name))
        ):
            continue
        ordered_names.append(curve_name)
        seen.add(curve_name)
    return ordered_names


def build_dataframe_from_well_log_payload(payload: dict) -> pd.DataFrame:
    """
    把数据库中的测井曲线 JSON 负载恢复成表格，尽量保留原始值类型。
    """
    if not isinstance(payload, dict):
        raise ValueError("测井数据格式无效，无法解析曲线内容。")

    curve_order = _curve_order_from_payload(payload)
    def _series_length(value: object) -> int:
        if isinstance(value, np.ndarray):
            return int(value.size)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return len(value)
        return 0

    row_count = max(
        [_series_length(payload.get("depth", []))]
        + [_series_length(payload.get(curve_name, [])) for curve_name in curve_order],
        default=0,
    )
    if row_count <= 0:
        raise ValueError("测井数据中没有可用的深度或曲线样本。")

    def _normalize_column(values: object) -> List[object]:
        if isinstance(values, np.ndarray):
            items = values.tolist()
        elif isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):
            items = list(values)
        else:
            items = []
        if len(items) < row_count:
            items.extend([None] * (row_count - len(items)))
        elif len(items) > row_count:
            items = items[:row_count]
        normalized: List[object] = []
        for value in items:
            if isinstance(value, str):
                stripped = value.strip()
                normalized.append(stripped if stripped else None)
            else:
                normalized.append(value)
        return normalized

    column_names = ["depth"] + curve_order
    unique_column_names = make_unique_columns(column_names)
    data: Dict[str, List[object]] = {}
    for column_name, unique_name in zip(column_names, unique_column_names):
        data[unique_name] = _normalize_column(payload.get(column_name, []))

    dataframe = pd.DataFrame(data)
    if dataframe.empty:
        raise ValueError("测井数据中没有可用样本。")
    return dataframe


def needs_scaling(algorithm_key: str) -> bool:
    """
    判断当前算法是否需要标准化处理，树模型通常不需要，距离类和神经网络一般需要。
    """
    return algorithm_key not in TREE_MODEL_KEYS


def normalize_depth_value(value: int) -> Optional[int]:
    """
    把深度输入值规范成正整数，不合法时返回空值。
    """
    return None if value <= 0 else int(value)


def apply_smote_if_needed(
    x_values: np.ndarray,
    y_values: np.ndarray,
    use_smote: bool,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    在满足条件时执行少数类过采样，缓解类别不平衡问题。
    """
    if not use_smote or SMOTE is None:
        return x_values, y_values, False

    classes, counts = np.unique(y_values, return_counts=True)
    if len(classes) < 2:
        return x_values, y_values, False

    min_class_count = int(counts.min())
    if min_class_count < 2:
        return x_values, y_values, False

    k_neighbors = min(5, min_class_count - 1)
    sampler = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
    x_resampled, y_resampled = sampler.fit_resample(x_values, y_values)
    return x_resampled, y_resampled, True


def transform_features(
    x_fit: pd.DataFrame,
    x_test: Optional[pd.DataFrame],
    scale_required: bool,
    scaling_method: str = "zscore",
) -> tuple[np.ndarray, Optional[np.ndarray], SimpleImputer, Optional[object]]:
    """
    完成缺失值填补和可选标准化，把训练集和测试集特征转换成模型可直接使用的数值矩阵。
    """
    x_fit = x_fit.replace([np.inf, -np.inf], np.nan)
    if x_test is not None:
        x_test = x_test.replace([np.inf, -np.inf], np.nan)

    imputer = SimpleImputer(strategy="median")
    x_fit_imputed = imputer.fit_transform(x_fit)
    x_test_imputed = imputer.transform(x_test) if x_test is not None else None

    scaler = None
    if scale_required:
        scaler = create_feature_scaler(scaling_method)
        x_fit_imputed = scaler.fit_transform(x_fit_imputed)
        if x_test_imputed is not None:
            x_test_imputed = scaler.transform(x_test_imputed)

    return x_fit_imputed, x_test_imputed, imputer, scaler


def create_sklearn_estimator(algorithm_key: str, params: Dict[str, object], random_state: int):
    """
    根据算法标识和参数构造对应的传统机器学习分类器实例。
    """
    if algorithm_key == "naive_bayes":
        return GaussianNB(var_smoothing=float(params["var_smoothing"]))
    if algorithm_key == "decision_tree":
        return DecisionTreeClassifier(
            criterion=str(params["criterion"]),
            max_depth=normalize_depth_value(int(params["max_depth"])),
            min_samples_split=int(params["min_samples_split"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=random_state,
        )
    if algorithm_key == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            criterion=str(params["criterion"]),
            max_depth=normalize_depth_value(int(params["max_depth"])),
            min_samples_split=int(params["min_samples_split"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=random_state,
            n_jobs=-1,
        )
    if algorithm_key == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            min_samples_split=int(params["min_samples_split"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=random_state,
        )
    if algorithm_key == "knn":
        return KNeighborsClassifier(
            n_neighbors=int(params["n_neighbors"]),
            weights=str(params["weights"]),
            leaf_size=int(params["leaf_size"]),
            p=int(params["p"]),
        )
    if algorithm_key == "svm":
        gamma_value = params["gamma"]
        if isinstance(gamma_value, str):
            gamma_value = gamma_value
        return SVC(
            kernel=str(params["kernel"]),
            C=float(params["c_value"]),
            gamma=gamma_value,
            probability=True,
            random_state=random_state,
        )
    raise ValueError(f"未支持的 sklearn 算法: {algorithm_key}")


class FeedbackNeuralNetwork(nn.Module):
    """
    简单的全连接神经网络分类器，用于把多条测井曲线作为向量输入进行岩相分类。
    """
    def __init__(self, input_size: int, hidden_size: int, num_classes: int):
        """
        构建自反馈神经网络的层结构，定义输入维度、隐藏层规模和输出类别数。
        """
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        """
        定义全连接神经网络的前向传播过程。
        """
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


class ConvNet1D(nn.Module):
    """
    一维卷积神经网络分类器，把测井曲线向量视为一维序列进行特征提取。
    """
    def __init__(self, input_size: int, base_channels: int, num_classes: int):
        """
        构建一维卷积网络的卷积层、池化层和分类层。
        """
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(base_channels, base_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(base_channels * 2, num_classes)

    def forward(self, x):
        """
        执行一维卷积网络的前向传播并输出分类分数。
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.features(x)
        x = x.squeeze(-1)
        return self.classifier(x)


class ResidualBlock1D(nn.Module):
    """
    残差块结构，用于增强深层卷积网络的稳定性。
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        """
        初始化残差块中的卷积层、归一化层以及必要的下采样分支。
        """
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = None
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        """
        执行残差块前向传播，把主分支和捷径分支结果相加后输出。
        """
        identity = x
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.shortcut is not None:
            identity = self.shortcut(x)
        out = torch.relu(out + identity)
        return out


class ResNet1DClassifier(nn.Module):
    """
    基于残差结构的一维卷积分类网络，适合特征关系更复杂的测井样本。
    """
    def __init__(self, input_size: int, base_channels: int, num_classes: int):
        """
        构建残差卷积分类网络的主干结构。
        """
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResidualBlock1D(base_channels, base_channels)
        self.layer2 = ResidualBlock1D(base_channels, base_channels * 2, stride=2)
        self.layer3 = ResidualBlock1D(base_channels * 2, base_channels * 2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(base_channels * 2, num_classes)

    def forward(self, x):
        """
        执行残差卷积分类网络的前向传播。
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)


class UNet1DClassifier(nn.Module):
    """
    一维编码解码分类网络，用于提取局部和整体特征。
    """
    def __init__(self, input_size: int, base_channels: int, num_classes: int):
        """
        构建一维编码解码分类网络的各级结构。
        """
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool1d(kernel_size=2, ceil_mode=True)
        self.bottleneck = nn.Sequential(
            nn.Conv1d(base_channels, base_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(base_channels * 3, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(base_channels, num_classes)

    def forward(self, x):
        """
        执行一维编码解码分类网络的前向传播。
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)
        enc = self.enc1(x)
        pooled = self.pool(enc)
        bottleneck = self.bottleneck(pooled)
        upsampled = F.interpolate(bottleneck, size=enc.shape[-1], mode="nearest")
        decoded = self.decoder(torch.cat([upsampled, enc], dim=1))
        pooled_features = decoded.mean(dim=-1)
        return self.classifier(pooled_features)


def create_torch_model(algorithm_key: str, input_dim: int, num_classes: int, params: Dict[str, object]):
    """
    按算法标识创建对应的神经网络模型实例。
    """
    if not TORCH_AVAILABLE:
        raise ValueError("当前环境未安装 PyTorch，无法使用神经网络算法。")

    if algorithm_key == "feedback_nn":
        return FeedbackNeuralNetwork(
            input_size=input_dim,
            hidden_size=int(params["hidden_size"]),
            num_classes=num_classes,
        )
    if algorithm_key == "cnn_1d":
        return ConvNet1D(
            input_size=input_dim,
            base_channels=int(params["base_channels"]),
            num_classes=num_classes,
        )
    if algorithm_key == "resnet_1d":
        return ResNet1DClassifier(
            input_size=input_dim,
            base_channels=int(params["base_channels"]),
            num_classes=num_classes,
        )
    if algorithm_key == "unet_1d":
        return UNet1DClassifier(
            input_size=input_dim,
            base_channels=int(params["base_channels"]),
            num_classes=num_classes,
        )
    raise ValueError(f"未支持的神经网络算法: {algorithm_key}")


def train_torch_model(
    model: nn.Module,
    x_values: np.ndarray,
    y_values: np.ndarray,
    params: Dict[str, object],
    random_state: int,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
) -> tuple[nn.Module, List[float]]:
    """
    执行神经网络训练循环，并在训练过程中返回每轮损失供进度显示或调试使用。
    """
    torch.manual_seed(random_state)
    dataset = TensorDataset(
        torch.tensor(x_values, dtype=torch.float32),
        torch.tensor(y_values, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=int(params["batch_size"]), shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=float(params["learning_rate"]))
    criterion = nn.CrossEntropyLoss()
    losses: List[float] = []

    total_epochs = int(params["epochs"])
    for epoch in range(total_epochs):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
        average_loss = running_loss / max(len(loader), 1)
        losses.append(average_loss)
        if progress_callback is not None:
            progress_callback(epoch + 1, total_epochs, average_loss)

    return model, losses


def predict_torch_model(model: nn.Module, x_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    使用神经网络模型进行推理，返回预测类别编码及各类别概率。
    """
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x_values, dtype=torch.float32))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    predictions = probabilities.argmax(axis=1)
    return predictions, probabilities


class MatplotlibCanvas(FigureCanvas):
    """
    在界面中显示图形和提示信息的画布封装。
    """
    def __init__(self) -> None:
        """
        初始化图形画布，供评估图和预测图共用。
        """
        self.figure = Figure(figsize=(6, 4), dpi=100)
        super().__init__(self.figure)

    def draw_message(self, message: str) -> None:
        """
        在画布中央显示一段提示信息，用来替代暂无结果时的空白图区。
        """
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        axes.axis("off")
        axes.text(0.5, 0.5, message, ha="center", va="center", fontsize=12)
        self.draw_idle()


class TrainingWorker(QObject):
    """
    后台训练工作对象：负责在独立线程中执行训练，并通过信号把进度和结果回传到界面线程。
    """

    progress_changed = pyqtSignal(object, str)
    result_ready = pyqtSignal(object)
    error_occurred = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, runner: Callable[[dict, Callable[[int, str], None]], dict], request: dict) -> None:
        super().__init__()
        self.runner = runner
        self.request = request

    def run(self) -> None:
        """
        在线程中执行训练主流程；无论成功失败都保证发出 finished 信号清理线程资源。
        """
        try:
            result = self.runner(self.request, lambda value, message: self.progress_changed.emit(value, message))
            self.result_ready.emit(result)
        except Exception as exc:
            error_text = str(exc).strip() or repr(exc)
            trace_text = traceback.format_exc()
            self.error_occurred.emit(f"{error_text}\n\n{trace_text}")
        finally:
            self.finished.emit()


class LithologyBayesWindow(QMainWindow):
    """
    程序主窗口，负责管理界面控件、数据状态、训练流程、预测流程和结果展示。
    """
    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        list_dataset_options_callback: Optional[Callable[[int], List[dict]]] = None,
        load_dataset_callback: Optional[Callable[[int], dict]] = None,
        default_output_dir: Optional[str | Path] = None,
    ) -> None:
        """
        初始化主窗口的核心状态变量，并完成界面搭建和默认视图重置。
        """
        super().__init__(parent)
        self.sample_df: Optional[pd.DataFrame] = None
        self.curve_df: Optional[pd.DataFrame] = None
        self.sample_numeric_columns: List[str] = []
        self.curve_numeric_columns: List[str] = []
        self.current_project_id: Optional[int] = None
        self.current_project_name: str = ""
        self.sample_dataset_option: Optional[dict] = None
        self.curve_dataset_option: Optional[dict] = None
        self.list_dataset_options_callback = list_dataset_options_callback
        self.load_dataset_callback = load_dataset_callback
        self.default_output_dir = Path(default_output_dir) if default_output_dir else None
        self.feature_key_memory: set[str] = set()
        self.training_ambiguous_features: List[str] = []
        self.match_diagnostics: Dict[str, List[str]] = self._empty_match_diagnostics()
        self.prediction_df: Optional[pd.DataFrame] = None
        self.base_prediction_df: Optional[pd.DataFrame] = None
        self.thin_layer_detail_df: Optional[pd.DataFrame] = None
        self.last_prediction_specs: List[dict] = []
        self.final_model = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.trained_model_bundle: Optional[dict] = None
        self.loaded_model_bundle: Optional[dict] = None
        self.loaded_model_path: str = ""
        self.algorithm_param_widgets: Dict[str, Dict[str, QWidget]] = {}
        self.training_started_at: Optional[float] = None
        self.training_progress_value: int = 0
        self.training_thread: Optional[QThread] = None
        self.training_worker: Optional[TrainingWorker] = None

        self._base_window_title = "测井岩相预测"
        self.setWindowTitle(self._base_window_title)
        self.resize(1500, 920)
        self._build_ui()
        self._reset_result_views()
        self._update_window_title()
        self._update_dataset_button_state()

    def _empty_match_diagnostics(self) -> Dict[str, List[str]]:
        """
        返回一份空的曲线匹配诊断结构，统一记录缺失曲线、歧义曲线和匹配成功曲线。
        """
        return {
            "matched": [],
            "model_only": [],
            "prediction_only": [],
            "ambiguous_model": [],
            "ambiguous_prediction": [],
        }

    def _build_ui(self) -> None:
        """
        构建主窗口整体布局，把左侧控制区和右侧结果页签组合起来。
        """
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        root_layout = QVBoxLayout(central_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        splitter = QSplitter(QT_HORIZONTAL)
        root_layout.addWidget(splitter, 1)

        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_layout.setContentsMargins(8, 8, 8, 8)

        control_layout.addWidget(self._build_file_group())
        control_layout.addWidget(self._build_field_group())
        control_layout.addWidget(self._build_feature_group())
        control_layout.addWidget(self._build_parameter_group())
        control_layout.addStretch(1)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(8, 8, 8, 8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_data_tab(), "数据预览")
        self.tabs.addTab(self._build_evaluation_tab(), "分类评估")
        self.tabs.addTab(self._build_prediction_tab(), "预测结果")
        right_layout.addWidget(self.tabs)

        splitter.addWidget(control_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([420, 1080])

        self.training_progress_bar = QProgressBar()
        self.training_progress_bar.setRange(0, 100)
        self.training_progress_bar.setValue(0)
        self.training_progress_bar.setTextVisible(True)
        self.training_progress_bar.setFormat("训练进度: 未开始")
        self.training_progress_bar.setMinimumHeight(32)
        root_layout.addWidget(self.training_progress_bar)

        self.statusBar().showMessage("请先在主程序中选择工区，再从数据库选择训练样本和预测曲线。")

    def _build_file_group(self) -> QGroupBox:
        """
        创建数据库数据源选择区域，提供训练样本和预测曲线两个入口。
        """
        group = QGroupBox("数据源")
        layout = QGridLayout(group)

        self.sample_path_edit = QLineEdit()
        self.sample_path_edit.setReadOnly(True)
        self.sample_path_edit.setPlaceholderText("请先选择训练样本测井数据")
        self.sample_button = QPushButton("选择训练样本")
        self.sample_button.clicked.connect(self.select_sample_dataset)

        self.curve_path_edit = QLineEdit()
        self.curve_path_edit.setReadOnly(True)
        self.curve_path_edit.setPlaceholderText("请先选择预测曲线测井数据")
        self.curve_button = QPushButton("选择预测曲线")
        self.curve_button.clicked.connect(self.select_curve_dataset)

        layout.addWidget(QLabel("训练样本测井"), 0, 0)
        layout.addWidget(self.sample_path_edit, 0, 1)
        layout.addWidget(self.sample_button, 0, 2)

        layout.addWidget(QLabel("预测曲线测井"), 1, 0)
        layout.addWidget(self.curve_path_edit, 1, 1)
        layout.addWidget(self.curve_button, 1, 2)
        return group

    def _update_window_title(self) -> None:
        if self.current_project_name:
            self.setWindowTitle(f"{self._base_window_title} - {self.current_project_name}")
        else:
            self.setWindowTitle(self._base_window_title)

    def _update_dataset_button_state(self) -> None:
        has_project = self.current_project_id is not None
        has_provider = self.list_dataset_options_callback is not None and self.load_dataset_callback is not None
        enabled = bool(has_project and has_provider)
        self.sample_button.setEnabled(enabled)
        self.curve_button.setEnabled(enabled)

    def set_project_context(self, project_id: Optional[int], project_name: str = "") -> None:
        resolved_project_id = int(project_id) if project_id is not None else None
        project_changed = resolved_project_id != self.current_project_id
        self.current_project_id = resolved_project_id
        self.current_project_name = str(project_name or "").strip()
        self._update_window_title()
        self._update_dataset_button_state()
        if project_changed:
            self._reset_loaded_sources_for_project_change()
        elif self.current_project_name:
            self.statusBar().showMessage(f"当前工区: {self.current_project_name}。请从数据库选择训练样本和预测曲线。")

    def show_and_activate(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()

    def _reset_loaded_sources_for_project_change(self) -> None:
        self.sample_df = None
        self.curve_df = None
        self.sample_numeric_columns = []
        self.curve_numeric_columns = []
        self.sample_dataset_option = None
        self.curve_dataset_option = None
        self.sample_path_edit.clear()
        self.curve_path_edit.clear()
        self.sample_depth_combo.clear()
        self.sample_facies_combo.clear()
        self.curve_depth_combo.clear()
        self.feature_key_memory.clear()
        self.training_ambiguous_features = []
        self.match_diagnostics = self._empty_match_diagnostics()
        self.feature_list.blockSignals(True)
        self.feature_list.clear()
        self.feature_list.blockSignals(False)
        self._invalidate_trained_model(reset_views=True)
        self._clear_prediction_state(keep_loaded_model=False, reset_canvas=True)
        self._refresh_previews()
        if self.current_project_name:
            self.statusBar().showMessage(f"已切换到工区: {self.current_project_name}。请重新选择训练样本和预测曲线。")

    def _available_dataset_options(self) -> List[dict]:
        if self.current_project_id is None or self.list_dataset_options_callback is None:
            return []
        try:
            options = self.list_dataset_options_callback(int(self.current_project_id))
        except Exception as exc:
            QMessageBox.critical(self, "读取失败", str(exc))
            return []
        return [dict(option) for option in options or []]

    def _dataset_display_name(self, dataset_option: Optional[dict]) -> str:
        if not isinstance(dataset_option, dict):
            return ""
        for key in ("display_name", "label", "dataset_label", "name"):
            text = str(dataset_option.get(key) or "").strip()
            if text:
                return text
        dataset_name = str(dataset_option.get("dataset_name") or "").strip()
        well_name = str(dataset_option.get("well_name") or "").strip()
        if well_name and dataset_name:
            return f"{well_name} / {dataset_name}"
        return dataset_name or well_name

    def _select_database_dataset(self, role_label: str, current_option: Optional[dict]) -> Optional[dict]:
        if self.current_project_id is None:
            QMessageBox.information(self, "缺少工区", "请先回到主程序，在资源树中选择一个工区。")
            return None
        options = self._available_dataset_options()
        if not options:
            QMessageBox.information(self, "没有测井数据", "当前工区下没有可用的测井数据。")
            return None

        labels = [self._dataset_display_name(option) or f"测井数据 {option.get('dataset_id', '')}" for option in options]
        current_dataset_id = int(current_option.get("dataset_id")) if isinstance(current_option, dict) and current_option.get("dataset_id") is not None else None
        current_index = 0
        if current_dataset_id is not None:
            for index, option in enumerate(options):
                if int(option.get("dataset_id") or -1) == current_dataset_id:
                    current_index = index
                    break

        selected_label, confirmed = QInputDialog.getItem(
            self,
            f"选择{role_label}",
            f"{role_label}数据集",
            labels,
            current_index,
            False,
        )
        if not confirmed or not str(selected_label).strip():
            return None
        selected_index = labels.index(str(selected_label))
        return dict(options[selected_index])

    def _build_field_group(self) -> QGroupBox:
        """
        创建字段设置区域，用于选择深度字段和岩相字段。
        """
        group = QGroupBox("字段设置")
        layout = QFormLayout(group)

        self.sample_depth_combo = QComboBox()
        self.sample_depth_combo.currentIndexChanged.connect(self._update_feature_list)

        self.sample_facies_combo = QComboBox()
        self.sample_facies_combo.currentIndexChanged.connect(self._update_feature_list)

        self.curve_depth_combo = QComboBox()
        self.curve_depth_combo.currentIndexChanged.connect(self._update_feature_list)

        layout.addRow("训练样本深度字段", self.sample_depth_combo)
        layout.addRow("训练样本岩相字段", self.sample_facies_combo)
        layout.addRow("预测曲线深度字段", self.curve_depth_combo)
        return group

    def _build_feature_group(self) -> QGroupBox:
        """
        创建训练曲线勾选区域，让用户决定哪些曲线参与训练。
        """
        group = QGroupBox("训练曲线选择")
        layout = QVBoxLayout(group)

        self.feature_hint_label = QLabel("请先选择数据库中的训练样本。")
        self.feature_list = QListWidget()
        self.feature_list.setSelectionMode(AIV_NO_SELECTION)
        self.feature_list.itemChanged.connect(self._on_feature_item_changed)

        button_row = QHBoxLayout()
        self.select_all_button = QPushButton("全选")
        self.select_all_button.clicked.connect(self.select_all_features)
        self.clear_all_button = QPushButton("清空")
        self.clear_all_button.clicked.connect(self.clear_all_features)
        button_row.addWidget(self.select_all_button)
        button_row.addWidget(self.clear_all_button)

        layout.addWidget(self.feature_hint_label)
        layout.addWidget(self.feature_list, 1)
        layout.addLayout(button_row)
        return group

    def _build_parameter_group(self) -> QGroupBox:
        """
        创建算法参数与执行区域，集中放置算法选择、调优、预测和导出按钮。
        """
        group = QGroupBox("模型参数与执行")
        layout = QFormLayout(group)

        self.algorithm_combo = QComboBox()
        for key, name in ALGORITHM_OPTIONS:
            self.algorithm_combo.addItem(name, key)
        self.algorithm_combo.currentIndexChanged.connect(self._on_algorithm_changed)

        self.test_size_spin = QSpinBox()
        self.test_size_spin.setRange(10, 50)
        self.test_size_spin.setValue(30)
        self.test_size_spin.setSuffix(" %")
        self.test_size_spin.valueChanged.connect(self._on_algorithm_parameter_changed)

        self.random_state_spin = QSpinBox()
        self.random_state_spin.setRange(0, 99999)
        self.random_state_spin.setValue(42)
        self.random_state_spin.valueChanged.connect(self._on_algorithm_parameter_changed)

        self.use_smote_checkbox = QCheckBox("样本不平衡时启用 SMOTE")
        self.use_smote_checkbox.setChecked(True)
        self.use_smote_checkbox.setEnabled(SMOTE is not None)
        if SMOTE is None:
            self.use_smote_checkbox.setToolTip("当前环境未安装 imbalanced-learn，无法启用 SMOTE。")
        self.use_smote_checkbox.stateChanged.connect(self._on_algorithm_parameter_changed)

        self.feature_scaling_checkbox = QCheckBox("曲线标准化")
        self.feature_scaling_checkbox.setChecked(needs_scaling("naive_bayes"))
        self.feature_scaling_checkbox.setToolTip("训练和预测前是否对曲线做标准化；预测时当前设置必须与模型训练时保持一致。")
        self.feature_scaling_checkbox.stateChanged.connect(self._update_feature_scaling_state)
        self.feature_scaling_checkbox.stateChanged.connect(self._on_algorithm_parameter_changed)

        self.feature_scaling_method_combo = QComboBox()
        for key, label in SCALING_METHOD_OPTIONS:
            self.feature_scaling_method_combo.addItem(label, key)
        self.feature_scaling_method_combo.setCurrentIndex(0)
        self.feature_scaling_method_combo.setToolTip("选择曲线标准化方式：Z-Score / Min-Max / Robust。")
        self.feature_scaling_method_combo.currentIndexChanged.connect(self._on_algorithm_parameter_changed)

        self.auto_tune_checkbox = QCheckBox("参数自动调优")
        self.auto_tune_checkbox.setChecked(False)
        self.auto_tune_checkbox.stateChanged.connect(self._update_auto_tune_state)
        self.auto_tune_checkbox.stateChanged.connect(self._on_algorithm_parameter_changed)

        self.auto_tune_profile_combo = QComboBox()
        for key, label in TUNING_PROFILE_OPTIONS:
            self.auto_tune_profile_combo.addItem(label, key)
        self.auto_tune_profile_combo.setCurrentIndex(1)
        self.auto_tune_profile_combo.currentIndexChanged.connect(self._on_algorithm_parameter_changed)

        self.auto_tune_cv_spin = QSpinBox()
        self.auto_tune_cv_spin.setRange(2, 10)
        self.auto_tune_cv_spin.setValue(3)
        self.auto_tune_cv_spin.valueChanged.connect(self._on_algorithm_parameter_changed)

        self.thin_layer_spin = QDoubleSpinBox()
        self.thin_layer_spin.setRange(0.0, 100000.0)
        self.thin_layer_spin.setDecimals(2)
        self.thin_layer_spin.setSingleStep(0.1)
        self.thin_layer_spin.setValue(0.0)
        self.thin_layer_spin.setToolTip("0 表示不启用薄层去除；有深度字段时按深度厚度判断，否则按样本点数判断。")
        self.thin_layer_spin.valueChanged.connect(self._on_prediction_postprocess_changed)

        self.algorithm_desc_label = QLabel()
        self.algorithm_desc_label.setWordWrap(True)

        self.algorithm_param_stack = QStackedWidget()
        self._build_algorithm_parameter_panels()

        self.model_info_edit = QLineEdit()
        self.model_info_edit.setReadOnly(True)
        self.model_info_edit.setPlaceholderText("未训练 / 未加载模型")

        self.model_detail_button = QPushButton("模型详情")
        self.model_detail_button.setEnabled(False)
        self.model_detail_button.clicked.connect(self.show_model_details)

        self.run_button = QPushButton("训练模型")
        self.run_button.clicked.connect(self.run_classification)

        self.save_model_button = QPushButton("保存模型")
        self.save_model_button.setEnabled(False)
        self.save_model_button.clicked.connect(self.save_model)

        self.predict_button = QPushButton("选择模型并预测")
        self.predict_button.clicked.connect(self.predict_with_saved_model)

        self.export_button = QPushButton("导出分类结果")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_predictions)

        self.thin_layer_detail_button = QPushButton("薄层明细")
        self.thin_layer_detail_button.setEnabled(False)
        self.thin_layer_detail_button.clicked.connect(self.show_thin_layer_details)

        train_row = QWidget()
        train_layout = QHBoxLayout(train_row)
        train_layout.setContentsMargins(0, 0, 0, 0)
        train_layout.addWidget(self.run_button)
        train_layout.addWidget(self.save_model_button)

        predict_row = QWidget()
        predict_layout = QHBoxLayout(predict_row)
        predict_layout.setContentsMargins(0, 0, 0, 0)
        predict_layout.addWidget(self.predict_button)
        predict_layout.addWidget(self.export_button)
        predict_layout.addWidget(self.thin_layer_detail_button)

        layout.addRow("分类算法", self.algorithm_combo)
        layout.addRow("测试集比例", self.test_size_spin)
        layout.addRow("随机种子", self.random_state_spin)
        layout.addRow("", self.use_smote_checkbox)
        layout.addRow("", self.feature_scaling_checkbox)
        layout.addRow("标准化方式", self.feature_scaling_method_combo)
        layout.addRow("", self.auto_tune_checkbox)
        layout.addRow("调优档位", self.auto_tune_profile_combo)
        layout.addRow("调优交叉验证折数", self.auto_tune_cv_spin)
        layout.addRow("薄层去除值", self.thin_layer_spin)
        layout.addRow("算法说明", self.algorithm_desc_label)
        layout.addRow("算法参数", self.algorithm_param_stack)
        layout.addRow("当前模型", self.model_info_edit)
        layout.addRow("", self.model_detail_button)
        layout.addRow(train_row)
        layout.addRow(predict_row)
        self._update_feature_scaling_state()
        self._on_algorithm_changed()
        return group

    def _algorithm_definitions(self) -> Dict[str, dict]:
        """
        集中定义每种算法的说明文字和可调参数元数据，供界面动态生成参数控件。
        """
        return {
            "naive_bayes": {
                "description": "来自 beys.py 的朴素贝叶斯，适合快速建立基线模型。",
                "params": {
                    "var_smoothing": {
                        "type": "double",
                        "label": "方差平滑",
                        "default": 1e-9,
                        "min": 1e-12,
                        "max": 1.0,
                        "decimals": 10,
                        "step": 1e-5,
                    }
                },
            },
            "decision_tree": {
                "description": "来自 DecisionTreeClassifiy.py，可解释性强，适合快速分析规则。",
                "params": {
                    "criterion": {"type": "choice", "label": "划分准则", "choices": [("gini", "gini"), ("entropy", "entropy"), ("log_loss", "log_loss")]},
                    "max_depth": {"type": "int", "label": "最大深度(0=不限)", "default": 10, "min": 0, "max": 200},
                    "min_samples_split": {"type": "int", "label": "最小分裂样本", "default": 2, "min": 2, "max": 100},
                    "min_samples_leaf": {"type": "int", "label": "最小叶节点样本", "default": 1, "min": 1, "max": 100},
                },
            },
            "random_forest": {
                "description": "来自 RandomForestClassify.py，鲁棒性较好，通常是测井分类的稳健选择。",
                "params": {
                    "criterion": {"type": "choice", "label": "划分准则", "choices": [("gini", "gini"), ("entropy", "entropy"), ("log_loss", "log_loss")]},
                    "n_estimators": {"type": "int", "label": "树数量", "default": 200, "min": 10, "max": 1000},
                    "max_depth": {"type": "int", "label": "最大深度(0=不限)", "default": 20, "min": 0, "max": 200},
                    "min_samples_split": {"type": "int", "label": "最小分裂样本", "default": 2, "min": 2, "max": 100},
                    "min_samples_leaf": {"type": "int", "label": "最小叶节点样本", "default": 1, "min": 1, "max": 100},
                },
            },
            "gradient_boosting": {
                "description": "来自 GBDT，适合处理非线性关系，参数调节后表现通常较好。",
                "params": {
                    "n_estimators": {"type": "int", "label": "提升轮数", "default": 150, "min": 10, "max": 1000},
                    "learning_rate": {"type": "double", "label": "学习率", "default": 0.1, "min": 0.001, "max": 1.0, "decimals": 4, "step": 0.01},
                    "max_depth": {"type": "int", "label": "树深度", "default": 3, "min": 1, "max": 20},
                    "min_samples_split": {"type": "int", "label": "最小分裂样本", "default": 2, "min": 2, "max": 100},
                    "min_samples_leaf": {"type": "int", "label": "最小叶节点样本", "default": 1, "min": 1, "max": 100},
                },
            },
            "knn": {
                "description": "来自 KNC.py，参数较少，适合邻近相似性明显的样本。",
                "params": {
                    "n_neighbors": {"type": "int", "label": "邻居数量", "default": 5, "min": 1, "max": 100},
                    "weights": {"type": "choice", "label": "权重方式", "choices": [("uniform", "uniform"), ("distance", "distance")]},
                    "leaf_size": {"type": "int", "label": "叶大小", "default": 30, "min": 1, "max": 200},
                    "p": {"type": "choice", "label": "距离范数", "choices": [(1, "曼哈顿"), (2, "欧氏")]},
                },
            },
            "svm": {
                "description": "来自 svm.py，适合边界复杂的数据集，但训练速度相对较慢。",
                "params": {
                    "kernel": {"type": "choice", "label": "核函数", "choices": [("linear", "linear"), ("poly", "poly"), ("rbf", "rbf"), ("sigmoid", "sigmoid")]},
                    "c_value": {"type": "double", "label": "C", "default": 1.0, "min": 0.001, "max": 1000.0, "decimals": 4, "step": 0.1},
                    "gamma": {"type": "choice", "label": "gamma", "choices": [("scale", "scale"), ("auto", "auto")]},
                },
            },
            "feedback_nn": {
                "description": "来自 自反馈神经网络.py，适合尝试简单全连接神经网络。",
                "params": {
                    "hidden_size": {"type": "int", "label": "隐藏层节点", "default": 32, "min": 4, "max": 512},
                    "learning_rate": {"type": "double", "label": "学习率", "default": 0.01, "min": 0.0001, "max": 1.0, "decimals": 4, "step": 0.001},
                    "epochs": {"type": "int", "label": "训练轮数", "default": 80, "min": 1, "max": 5000},
                    "batch_size": {"type": "int", "label": "批量大小", "default": 32, "min": 1, "max": 1024},
                },
            },
            "cnn_1d": {
                "description": "来自 CNN.py，把测井曲线向量当作一维序列进行卷积分类。",
                "params": {
                    "base_channels": {"type": "int", "label": "卷积通道", "default": 16, "min": 4, "max": 256},
                    "learning_rate": {"type": "double", "label": "学习率", "default": 0.001, "min": 0.0001, "max": 1.0, "decimals": 4, "step": 0.001},
                    "epochs": {"type": "int", "label": "训练轮数", "default": 60, "min": 1, "max": 1000},
                    "batch_size": {"type": "int", "label": "批量大小", "default": 32, "min": 1, "max": 1024},
                },
            },
            "resnet_1d": {
                "description": "来自 ResNet.py，适合特征较多、模式较复杂的样本。",
                "params": {
                    "base_channels": {"type": "int", "label": "基础通道", "default": 32, "min": 8, "max": 256},
                    "learning_rate": {"type": "double", "label": "学习率", "default": 0.001, "min": 0.0001, "max": 1.0, "decimals": 4, "step": 0.001},
                    "epochs": {"type": "int", "label": "训练轮数", "default": 80, "min": 1, "max": 1000},
                    "batch_size": {"type": "int", "label": "批量大小", "default": 32, "min": 1, "max": 1024},
                },
            },
            "unet_1d": {
                "description": "参考 Unet.py 改造成的一维分类网络，适合实验性对比。",
                "params": {
                    "base_channels": {"type": "int", "label": "基础通道", "default": 16, "min": 4, "max": 256},
                    "learning_rate": {"type": "double", "label": "学习率", "default": 0.001, "min": 0.0001, "max": 1.0, "decimals": 4, "step": 0.001},
                    "epochs": {"type": "int", "label": "训练轮数", "default": 60, "min": 1, "max": 1000},
                    "batch_size": {"type": "int", "label": "批量大小", "default": 32, "min": 1, "max": 1024},
                },
            },
        }

    def _build_algorithm_parameter_panels(self) -> None:
        """
        根据算法定义批量生成参数面板，并放入堆叠控件中切换显示。
        """
        self.algorithm_param_widgets.clear()
        for key, config in self._algorithm_definitions().items():
            page = QWidget()
            page_layout = QFormLayout(page)
            widget_map: Dict[str, QWidget] = {}
            for param_key, param_def in config["params"].items():
                control = self._create_param_widget(param_def)
                if isinstance(control, QSpinBox):
                    control.valueChanged.connect(self._on_algorithm_parameter_changed)
                elif isinstance(control, QDoubleSpinBox):
                    control.valueChanged.connect(self._on_algorithm_parameter_changed)
                elif isinstance(control, QComboBox):
                    control.currentIndexChanged.connect(self._on_algorithm_parameter_changed)
                widget_map[param_key] = control
                page_layout.addRow(param_def["label"], control)
            if not widget_map:
                page_layout.addRow(QLabel("该算法暂无可调参数。"))
            self.algorithm_param_widgets[key] = widget_map
            self.algorithm_param_stack.addWidget(page)

    def _create_param_widget(self, definition: dict) -> QWidget:
        """
        根据参数定义动态创建对应的输入控件，例如整数框、浮点框或下拉框。
        """
        if definition["type"] == "int":
            widget = QSpinBox()
            widget.setRange(int(definition["min"]), int(definition["max"]))
            widget.setValue(int(definition["default"]))
            return widget

        if definition["type"] == "double":
            widget = QDoubleSpinBox()
            widget.setDecimals(int(definition.get("decimals", 4)))
            widget.setRange(float(definition["min"]), float(definition["max"]))
            widget.setSingleStep(float(definition.get("step", 0.1)))
            widget.setValue(float(definition["default"]))
            return widget

        if definition["type"] == "choice":
            widget = QComboBox()
            for value, label in definition["choices"]:
                widget.addItem(str(label), value)
            return widget

        raise ValueError(f"未知参数控件类型: {definition['type']}")

    def _current_algorithm_key(self) -> str:
        """
        读取当前下拉框中选中的算法标识。
        """
        return str(self.algorithm_combo.currentData())

    def _current_algorithm_name(self) -> str:
        """
        读取当前算法的中文显示名称。
        """
        return ALGORITHM_NAME_MAP.get(self._current_algorithm_key(), "未知算法")

    def _current_algorithm_params(self) -> Dict[str, object]:
        """
        把当前算法面板中的参数值收集成字典，供训练或调优阶段直接使用。
        """
        params: Dict[str, object] = {}
        for key, widget in self.algorithm_param_widgets.get(self._current_algorithm_key(), {}).items():
            if isinstance(widget, QSpinBox):
                params[key] = int(widget.value())
            elif isinstance(widget, QDoubleSpinBox):
                params[key] = float(widget.value())
            elif isinstance(widget, QComboBox):
                params[key] = widget.currentData()
        return params

    def _current_tuning_profile(self) -> str:
        """
        读取当前选中的自动调优档位。
        """
        return str(self.auto_tune_profile_combo.currentData())

    def _sklearn_tuning_grid(
        self,
        algorithm_key: str,
        base_params: Dict[str, object],
        tuning_profile: str,
    ) -> Dict[str, List[object]]:
        """
        为传统机器学习算法按调优档位生成参数网格。
        """
        if algorithm_key == "naive_bayes":
            if tuning_profile == "fast":
                return {"var_smoothing": [1e-9, 1e-7]}
            if tuning_profile == "full":
                return {"var_smoothing": [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7]}
            return {"var_smoothing": [1e-11, 1e-9, 1e-7]}
        if algorithm_key == "decision_tree":
            if tuning_profile == "fast":
                return {
                    "criterion": ["gini", "entropy"],
                    "max_depth": [None, 10, 20],
                    "min_samples_split": [2, 5],
                    "min_samples_leaf": [1, 2],
                }
            if tuning_profile == "full":
                return {
                    "criterion": ["gini", "entropy", "log_loss"],
                    "max_depth": [None, 5, 10, 20, 30, 50],
                    "min_samples_split": [2, 5, 10, 20],
                    "min_samples_leaf": [1, 2, 4, 8],
                }
            return {
                "criterion": ["gini", "entropy"],
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            }
        if algorithm_key == "random_forest":
            if tuning_profile == "fast":
                return {
                    "criterion": ["gini", "entropy"],
                    "n_estimators": [100, 200],
                    "max_depth": [None, 20],
                    "min_samples_split": [2, 5],
                    "min_samples_leaf": [1, 2],
                }
            if tuning_profile == "full":
                return {
                    "criterion": ["gini", "entropy", "log_loss"],
                    "n_estimators": [100, 200, 300, 500],
                    "max_depth": [None, 10, 20, 30],
                    "min_samples_split": [2, 5, 10],
                    "min_samples_leaf": [1, 2, 4],
                }
            return {
                "criterion": ["gini", "entropy"],
                "n_estimators": [100, 200, 300],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
            }
        if algorithm_key == "gradient_boosting":
            if tuning_profile == "fast":
                return {
                    "n_estimators": [100, 150],
                    "learning_rate": [0.05, 0.1],
                    "max_depth": [2, 3],
                    "min_samples_split": [2, 8],
                    "min_samples_leaf": [1, 2],
                }
            if tuning_profile == "full":
                return {
                    "n_estimators": [80, 120, 160, 200, 300],
                    "learning_rate": [0.03, 0.05, 0.1, 0.2],
                    "max_depth": [2, 3, 5, 7],
                    "min_samples_split": [2, 4, 8, 16],
                    "min_samples_leaf": [1, 2, 4],
                }
            return {
                "n_estimators": [100, 150, 200],
                "learning_rate": [0.05, 0.1, 0.2],
                "max_depth": [2, 3, 5],
                "min_samples_split": [2, 8],
                "min_samples_leaf": [1, 2],
            }
        if algorithm_key == "knn":
            if tuning_profile == "fast":
                return {
                    "n_neighbors": [3, 5, 9],
                    "weights": ["uniform", "distance"],
                    "leaf_size": [20, 30],
                    "p": [1, 2],
                }
            if tuning_profile == "full":
                return {
                    "n_neighbors": [3, 5, 7, 9, 15, 21],
                    "weights": ["uniform", "distance"],
                    "leaf_size": [10, 20, 30, 50],
                    "p": [1, 2],
                }
            return {
                "n_neighbors": [3, 5, 9, 15],
                "weights": ["uniform", "distance"],
                "leaf_size": [20, 30, 50],
                "p": [1, 2],
            }
        if algorithm_key == "svm":
            if tuning_profile == "fast":
                return {
                    "kernel": ["linear", "rbf"],
                    "C": [0.1, 1.0, 10.0],
                    "gamma": ["scale", "auto"],
                }
            if tuning_profile == "full":
                return {
                    "kernel": ["linear", "rbf", "poly", "sigmoid"],
                    "C": [0.01, 0.1, 1.0, 10.0, 100.0],
                    "gamma": ["scale", "auto"],
                }
            return {
                "kernel": ["linear", "rbf", "poly"],
                "C": [0.1, 1.0, 10.0],
                "gamma": ["scale", "auto"],
            }
        return {}

    def _torch_tuning_candidates(
        self,
        algorithm_key: str,
        base_params: Dict[str, object],
        tuning_profile: str,
    ) -> List[Dict[str, object]]:
        """
        为神经网络算法按调优档位生成候选参数组合。
        """
        candidates: List[Dict[str, object]] = [dict(base_params)]
        if algorithm_key == "feedback_nn":
            smaller = dict(base_params)
            smaller["hidden_size"] = max(4, int(base_params["hidden_size"]) // 2)
            smaller["learning_rate"] = max(0.0001, float(base_params["learning_rate"]) / 2.0)
            larger = dict(base_params)
            larger["hidden_size"] = min(512, int(base_params["hidden_size"]) * 2)
            larger["learning_rate"] = min(1.0, float(base_params["learning_rate"]) * 2.0)
            candidates.extend([smaller, larger])
            if tuning_profile == "full":
                deeper = dict(base_params)
                deeper["hidden_size"] = min(512, max(16, int(base_params["hidden_size"]) * 3))
                deeper["learning_rate"] = max(0.0001, float(base_params["learning_rate"]))
                candidates.append(deeper)
        else:
            smaller = dict(base_params)
            smaller["base_channels"] = max(4, int(base_params["base_channels"]) // 2)
            smaller["learning_rate"] = max(0.0001, float(base_params["learning_rate"]) / 2.0)
            larger = dict(base_params)
            larger["base_channels"] = min(256, int(base_params["base_channels"]) * 2)
            larger["learning_rate"] = min(1.0, float(base_params["learning_rate"]) * 2.0)
            candidates.extend([smaller, larger])
            if tuning_profile == "full":
                wide = dict(base_params)
                wide["base_channels"] = min(256, max(8, int(base_params["base_channels"]) * 3))
                wide["learning_rate"] = max(0.0001, float(base_params["learning_rate"]))
                candidates.append(wide)

        if tuning_profile == "fast":
            candidates = candidates[:2]

        unique_candidates: List[Dict[str, object]] = []
        seen: set[tuple] = set()
        for candidate in candidates:
            reduced = dict(candidate)
            if "epochs" in reduced:
                epoch_cap = 10 if tuning_profile == "fast" else 30 if tuning_profile == "standard" else 50
                reduced["epochs"] = min(int(reduced["epochs"]), epoch_cap)
            key = tuple(sorted(reduced.items()))
            if key not in seen:
                seen.add(key)
                unique_candidates.append(reduced)
        return unique_candidates

    def _normalize_sklearn_candidate_params(
        self,
        algorithm_key: str,
        candidate_params: Dict[str, object],
        base_params: Dict[str, object],
    ) -> Dict[str, object]:
        """
        把 sklearn 参数网格中的候选值转换成界面内部统一使用的参数格式。
        """
        normalized = dict(base_params)
        for key, value in candidate_params.items():
            mapped_key = "c_value" if algorithm_key == "svm" and key == "C" else key
            if mapped_key == "max_depth" and value is None:
                normalized[mapped_key] = 0
            else:
                normalized[mapped_key] = value
        return normalized

    def _fit_sklearn_estimator_with_progress(
        self,
        algorithm_key: str,
        params: Dict[str, object],
        x_fit_model: np.ndarray,
        y_fit_model: np.ndarray,
        random_state: int,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ):
        """
        对传统机器学习模型执行拟合，并在可迭代算法上尽量提供更真实的训练进度。
        """
        def report(progress_fraction: float, message: str) -> None:
            if progress_callback is not None:
                progress_callback(progress_fraction, message)

        if algorithm_key == "random_forest":
            total_estimators = max(int(params["n_estimators"]), 1)
            checkpoint_count = min(total_estimators, 20)
            checkpoints = sorted(
                {
                    max(1, int(round(total_estimators * index / checkpoint_count)))
                    for index in range(1, checkpoint_count + 1)
                }
            )
            estimator = RandomForestClassifier(
                n_estimators=1,
                criterion=str(params["criterion"]),
                max_depth=normalize_depth_value(int(params["max_depth"])),
                min_samples_split=int(params["min_samples_split"]),
                min_samples_leaf=int(params["min_samples_leaf"]),
                random_state=random_state,
                n_jobs=-1,
                warm_start=True,
            )
            for current_estimators in checkpoints:
                estimator.set_params(n_estimators=current_estimators)
                estimator.fit(x_fit_model, y_fit_model)
                report(
                    current_estimators / total_estimators,
                    f"正在训练随机森林：{current_estimators}/{total_estimators} 棵树",
                )
            return estimator

        if algorithm_key == "gradient_boosting":
            total_estimators = max(int(params["n_estimators"]), 1)
            checkpoint_count = min(total_estimators, 20)
            checkpoints = sorted(
                {
                    max(1, int(round(total_estimators * index / checkpoint_count)))
                    for index in range(1, checkpoint_count + 1)
                }
            )
            estimator = GradientBoostingClassifier(
                n_estimators=1,
                learning_rate=float(params["learning_rate"]),
                max_depth=int(params["max_depth"]),
                min_samples_split=int(params["min_samples_split"]),
                min_samples_leaf=int(params["min_samples_leaf"]),
                random_state=random_state,
                warm_start=True,
            )
            for current_estimators in checkpoints:
                estimator.set_params(n_estimators=current_estimators)
                estimator.fit(x_fit_model, y_fit_model)
                report(
                    current_estimators / total_estimators,
                    f"正在训练 GBDT：{current_estimators}/{total_estimators} 轮提升",
                )
            return estimator

        report(0.10, "正在初始化模型。")
        estimator = create_sklearn_estimator(algorithm_key, params, random_state)
        report(0.35, "正在执行模型拟合。")
        estimator.fit(x_fit_model, y_fit_model)
        report(0.95, "模型拟合完成，正在整理结果。")
        return estimator

    def _auto_tune_algorithm(
        self,
        algorithm_key: str,
        base_params: Dict[str, object],
        x_fit_model: np.ndarray,
        y_fit_model: np.ndarray,
        random_state: int,
        tuning_profile: str,
        tune_cv: int,
        progress_callback: Optional[Callable[[Optional[float], str, bool], None]] = None,
    ) -> tuple[Dict[str, object], Dict[str, object]]:
        """
        根据算法类型执行自动调优，并返回最佳参数和调优过程说明。
        """
        tuning_info: Dict[str, object] = {
            "enabled": True,
            "performed": False,
            "method": "",
            "best_score": None,
            "candidate_count": 0,
            "note": "",
            "profile": tuning_profile,
        }

        def report(progress_fraction: Optional[float], message: str, busy: bool = False) -> None:
            """
            把调优阶段的进度和提示文字上报到界面。
            """
            if progress_callback is not None:
                progress_callback(progress_fraction, message, busy)

        if algorithm_key in TORCH_MODEL_KEYS:
            if len(np.unique(y_fit_model)) < 2 or len(y_fit_model) < 8:
                tuning_info["note"] = "样本量过小，跳过神经网络自动调优。"
                return dict(base_params), tuning_info

            val_size = max(1, int(round(len(y_fit_model) * 0.2)))
            try:
                x_train_tune, x_val_tune, y_train_tune, y_val_tune = train_test_split(
                    x_fit_model,
                    y_fit_model,
                    test_size=val_size,
                    random_state=random_state,
                    stratify=y_fit_model,
                )
            except ValueError:
                tuning_info["note"] = "类别样本不足，跳过神经网络自动调优。"
                return dict(base_params), tuning_info

            candidates = self._torch_tuning_candidates(algorithm_key, base_params, tuning_profile)
            tuning_info["candidate_count"] = len(candidates)
            best_score = -1.0
            best_params = dict(base_params)
            report(0.05, "正在准备神经网络调优候选。")
            total_candidates = max(len(candidates), 1)
            for index, candidate in enumerate(candidates, start=1):
                candidate_start = (index - 1) / total_candidates
                candidate_end = index / total_candidates
                model = create_torch_model(
                    algorithm_key=algorithm_key,
                    input_dim=x_train_tune.shape[1],
                    num_classes=len(np.unique(y_fit_model)),
                    params=candidate,
                )
                model, _ = train_torch_model(
                    model=model,
                    x_values=x_train_tune,
                    y_values=y_train_tune,
                    params=candidate,
                    random_state=random_state,
                    progress_callback=lambda epoch, total_epochs, loss, idx=index, total=total_candidates, start=candidate_start, end=candidate_end: report(
                        0.10 + ((start + (epoch / max(total_epochs, 1)) * (end - start)) * 0.75),
                        f"自动调优候选 {idx}/{total}，第 {epoch}/{total_epochs} 轮，loss={loss:.4f}",
                    ),
                )
                predictions, _ = predict_torch_model(model, x_val_tune)
                score = float(accuracy_score(y_val_tune, predictions))
                report(
                    0.10 + (candidate_end * 0.75),
                    f"自动调优候选 {index}/{total_candidates} 完成，验证准确率={score:.4f}",
                )
                if score > best_score:
                    best_score = score
                    best_params = dict(candidate)

            tuning_info["performed"] = True
            tuning_info["method"] = f"holdout-search({tuning_profile})"
            tuning_info["best_score"] = round(best_score, 6)
            report(1.0, "自动调优完成。")
            return best_params, tuning_info

        min_class_count = int(np.bincount(y_fit_model).min()) if len(y_fit_model) else 0
        profile_cv = {"fast": 2, "standard": 3, "full": 5}.get(tuning_profile, 3)
        effective_cv = min(int(tune_cv), int(profile_cv), min_class_count)
        if effective_cv < 2:
            tuning_info["note"] = "类别样本不足，跳过交叉验证自动调优。"
            return dict(base_params), tuning_info

        param_grid = self._sklearn_tuning_grid(algorithm_key, base_params, tuning_profile)
        if not param_grid:
            tuning_info["note"] = "当前算法没有可调优参数网格。"
            return dict(base_params), tuning_info

        candidate_params_list = list(ParameterGrid(param_grid))
        if not candidate_params_list:
            tuning_info["note"] = "当前算法没有有效的候选参数组合。"
            return dict(base_params), tuning_info

        report(0.03, f"正在准备 {len(candidate_params_list)} 组交叉验证候选。")
        splitter = StratifiedKFold(n_splits=effective_cv, shuffle=True, random_state=random_state)
        total_steps = max(len(candidate_params_list) * effective_cv, 1)
        best_score = -1.0
        best_params = dict(base_params)

        for candidate_index, raw_candidate in enumerate(candidate_params_list, start=1):
            candidate_params = self._normalize_sklearn_candidate_params(algorithm_key, raw_candidate, base_params)
            fold_scores: List[float] = []
            for fold_index, (train_index, valid_index) in enumerate(splitter.split(x_fit_model, y_fit_model), start=1):
                estimator = create_sklearn_estimator(algorithm_key, candidate_params, random_state)
                estimator.fit(x_fit_model[train_index], y_fit_model[train_index])
                predictions = estimator.predict(x_fit_model[valid_index])
                score = float(accuracy_score(y_fit_model[valid_index], predictions))
                fold_scores.append(score)
                completed_steps = ((candidate_index - 1) * effective_cv) + fold_index
                report(
                    0.08 + 0.84 * (completed_steps / total_steps),
                    f"自动调优候选 {candidate_index}/{len(candidate_params_list)}，折 {fold_index}/{effective_cv}，准确率={score:.4f}",
                )

            mean_score = float(np.mean(fold_scores)) if fold_scores else float("-inf")
            report(
                0.08 + 0.84 * (candidate_index / len(candidate_params_list)),
                f"自动调优候选 {candidate_index}/{len(candidate_params_list)} 完成，平均准确率={mean_score:.4f}",
            )
            if mean_score > best_score:
                best_score = mean_score
                best_params = dict(candidate_params)

        tuning_info["performed"] = True
        tuning_info["method"] = f"grid-search-cv({effective_cv},{tuning_profile})"
        tuning_info["best_score"] = round(float(best_score), 6)
        tuning_info["candidate_count"] = len(candidate_params_list)
        report(1.0, "自动调优完成。")
        return best_params, tuning_info

    def _on_algorithm_changed(self) -> None:
        """
        算法切换时更新说明文字、参数面板和训练状态。
        """
        algorithm_key = self._current_algorithm_key()
        page_index = list(self._algorithm_definitions().keys()).index(algorithm_key)
        self.algorithm_param_stack.setCurrentIndex(page_index)
        description = self._algorithm_definitions()[algorithm_key]["description"]
        description += f" 建议曲线标准化：{'开启' if needs_scaling(algorithm_key) else '关闭'}。"
        if algorithm_key in TORCH_MODEL_KEYS and not TORCH_AVAILABLE:
            description += " 当前环境未安装 PyTorch，此算法不可训练。"
        self.algorithm_desc_label.setText(description)
        self._update_auto_tune_state()
        self._update_feature_scaling_state()
        if self.trained_model_bundle is not None or self.final_model is not None:
            self._invalidate_trained_model(reset_views=True)

    def _on_algorithm_parameter_changed(self, *_args) -> None:
        """
        参数变化时使已训练模型失效，避免旧模型和新参数不一致。
        """
        if self.trained_model_bundle is not None or self.final_model is not None:
            self._invalidate_trained_model(reset_views=True)
        else:
            self._refresh_summary()

    def _update_auto_tune_state(self, *_args) -> None:
        """
        根据自动调优勾选状态决定相关控件是否可编辑。
        """
        enabled = self.auto_tune_checkbox.isChecked()
        self.auto_tune_profile_combo.setEnabled(enabled)
        self.auto_tune_cv_spin.setEnabled(enabled)

    def _update_feature_scaling_state(self, *_args) -> None:
        """
        根据“曲线标准化”勾选状态切换标准化方式下拉框的可用性。
        """
        self.feature_scaling_method_combo.setEnabled(self.feature_scaling_checkbox.isChecked())

    def _current_thin_layer_threshold(self) -> float:
        """
        读取当前薄层去除阈值。
        """
        return float(self.thin_layer_spin.value())

    def _use_feature_scaling(self) -> bool:
        """
        读取当前界面中“曲线标准化”选项的勾选状态。
        """
        return self.feature_scaling_checkbox.isChecked()

    def _current_feature_scaling_method(self) -> str:
        """
        读取当前界面选择的标准化方式；未设置时默认回退到 Z-Score。
        """
        method = self.feature_scaling_method_combo.currentData()
        return str(method or "zscore")

    def _bundle_feature_scaling_method(self, model_bundle: dict) -> str:
        """
        从模型包中读取标准化方式；旧模型则根据 scaler 类型自动推断，保持兼容。
        """
        raw_method = str(model_bundle.get("feature_scaling_method", "") or "").strip().lower()
        if raw_method in SCALING_METHOD_NAME_MAP:
            return raw_method

        scaler = model_bundle.get("scaler")
        if isinstance(scaler, MinMaxScaler):
            return "minmax"
        if isinstance(scaler, RobustScaler):
            return "robust"
        if scaler is not None:
            return "zscore"
        if bool(model_bundle.get("feature_scaling_enabled")):
            return "zscore"
        return "none"

    def _bundle_uses_feature_scaling(self, model_bundle: dict) -> bool:
        """
        从模型包中读取标准化设置；旧模型则根据是否保存了 scaler 进行兼容推断。
        """
        return self._bundle_feature_scaling_method(model_bundle) != "none"

    def _default_model_output_dir(self) -> Path:
        """
        推断模型默认保存目录，优先使用主程序传入的工作目录。
        """
        if self.default_output_dir is not None and self.default_output_dir.exists():
            return self.default_output_dir
        if self.loaded_model_path:
            loaded_path = Path(self.loaded_model_path)
            if loaded_path.parent.exists():
                return loaded_path.parent
        return Path.cwd()

    def _next_model_version(self, directory: Path, prefix: str, suffix: str) -> int:
        """
        根据同目录已存在文件推断下一个顺序版本号，避免人工覆盖历史模型。
        """
        max_version = 0
        pattern = f"{prefix}_v*{suffix}"
        for file_path in directory.glob(pattern):
            stem = file_path.stem
            version_text = stem.removeprefix(f"{prefix}_v")
            if version_text.isdigit():
                max_version = max(max_version, int(version_text))
        return max_version + 1

    def _build_model_save_path(self, target_directory: Path, suffix: str, custom_stem: str = "") -> Path:
        """
        生成包含算法名称、日期和顺序版本号的模型保存路径。
        """
        target_directory.mkdir(parents=True, exist_ok=True)
        algorithm_name = sanitize_filename_part(
            (self.trained_model_bundle or {}).get("model_name") or self._current_algorithm_name()
        )
        date_text = datetime.now().strftime("%Y%m%d")
        auto_prefix = f"{algorithm_name}_{date_text}"
        custom_prefix = sanitize_filename_part(custom_stem) if custom_stem else ""
        if "_v" in custom_prefix:
            prefix_without_version, version_text = custom_prefix.rsplit("_v", 1)
            if version_text.isdigit():
                custom_prefix = prefix_without_version
        if custom_prefix and auto_prefix not in custom_prefix:
            prefix = f"{custom_prefix}_{auto_prefix}"
        else:
            prefix = custom_prefix or auto_prefix
        version = self._next_model_version(target_directory, prefix, suffix)
        return target_directory / f"{prefix}_v{version:03d}{suffix}"

    def _suggest_model_save_path(self) -> Path:
        """
        为保存对话框生成默认文件名，减少手工输入并保持命名统一。
        """
        return self._build_model_save_path(self._default_model_output_dir(), ".lithmodel")

    def _validate_and_prepare_model_bundle(self, model_bundle: object) -> tuple[Optional[dict], List[str]]:
        """
        对模型包做统一结构校验，并为旧版本模型补齐兼容字段。
        """
        if not isinstance(model_bundle, dict):
            return None, ["选择的文件不是有效的岩相分类模型。"]

        bundle = dict(model_bundle)
        errors: List[str] = []
        algorithm_key = str(bundle.get("algorithm_key", "") or "").strip()
        if not algorithm_key:
            errors.append("模型缺少 algorithm_key。")
        elif algorithm_key not in ALGORITHM_NAME_MAP:
            errors.append(f"模型算法标识无效: {algorithm_key}")

        bundle.setdefault("model_name", ALGORITHM_NAME_MAP.get(algorithm_key, "未知模型"))
        bundle.setdefault("model_format_version", MODEL_BUNDLE_FORMAT_VERSION)
        bundle.setdefault("created_at", "未知")
        bundle.setdefault("algorithm_params", {})
        bundle.setdefault("tuning_info", {})
        bundle.setdefault("smote_used", False)

        training_features = list(bundle.get("training_features", []) or [])
        feature_keys = list(bundle.get("feature_keys", []) or [])
        if not feature_keys and training_features:
            feature_keys = [normalize_name(name) for name in training_features]
        if not training_features and feature_keys:
            training_features = feature_keys[:]
        bundle["training_features"] = training_features
        bundle["feature_keys"] = feature_keys
        if not feature_keys:
            errors.append("模型缺少训练曲线键(feature_keys)。")
        if len(training_features) != len(feature_keys):
            errors.append("模型中的 training_features 与 feature_keys 数量不一致。")

        if "label_encoder" not in bundle or bundle.get("label_encoder") is None:
            errors.append("模型缺少标签编码器(label_encoder)。")
        if "imputer" not in bundle or bundle.get("imputer") is None:
            errors.append("模型缺少缺失值填补器(imputer)。")

        model_kind = str(bundle.get("model_kind", "") or "").strip().lower()
        if not model_kind:
            model_kind = "torch" if "model_state_dict" in bundle else "sklearn"
            bundle["model_kind"] = model_kind
        if model_kind == "torch":
            if not TORCH_AVAILABLE:
                errors.append("当前环境未安装 PyTorch，无法加载神经网络模型。")
            if "model_state_dict" not in bundle:
                errors.append("神经网络模型缺少权重信息(model_state_dict)。")
            if "input_dim" not in bundle or "num_classes" not in bundle:
                errors.append("神经网络模型缺少输入维度或类别数信息。")
        elif model_kind == "sklearn":
            if "model" not in bundle or bundle.get("model") is None:
                errors.append("传统模型缺少已训练模型对象(model)。")
        else:
            errors.append(f"模型类型无效: {model_kind}")

        bundle["feature_scaling_method"] = self._bundle_feature_scaling_method(bundle)
        bundle["feature_scaling_enabled"] = self._bundle_uses_feature_scaling(bundle)
        bundle.setdefault("classes", [str(item) for item in getattr(bundle.get("label_encoder"), "classes_", [])])
        return (bundle if not errors else None), errors

    def _set_training_controls_enabled(self, enabled: bool) -> None:
        """
        在训练过程中统一锁定或恢复界面控件，防止用户中途改动状态。
        """
        self.run_button.setEnabled(enabled)
        self.predict_button.setEnabled(enabled)
        self.sample_button.setEnabled(enabled)
        self.curve_button.setEnabled(enabled)
        self.algorithm_combo.setEnabled(enabled)
        self.feature_list.setEnabled(enabled)
        self.test_size_spin.setEnabled(enabled)
        self.random_state_spin.setEnabled(enabled)
        self.use_smote_checkbox.setEnabled(enabled and SMOTE is not None)
        self.feature_scaling_checkbox.setEnabled(enabled)
        self.feature_scaling_method_combo.setEnabled(enabled and self.feature_scaling_checkbox.isChecked())
        self.auto_tune_checkbox.setEnabled(enabled)
        self.auto_tune_profile_combo.setEnabled(enabled and self.auto_tune_checkbox.isChecked())
        self.auto_tune_cv_spin.setEnabled(enabled and self.auto_tune_checkbox.isChecked())
        self.algorithm_param_stack.setEnabled(enabled)
        self.save_model_button.setEnabled(enabled and self.trained_model_bundle is not None)
        self.model_detail_button.setEnabled(
            enabled and (self.trained_model_bundle is not None or self.loaded_model_bundle is not None)
        )

    def _format_duration_text(self, seconds: Optional[float]) -> str:
        """
        把秒数格式化为便于显示的时分秒文本。
        """
        if seconds is None:
            return "--:--"
        seconds_int = max(int(round(float(seconds))), 0)
        hours, remainder = divmod(seconds_int, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _start_training_progress(self) -> None:
        """
        记录训练开始时间，为耗时统计和预计剩余时间计算做准备。
        """
        self.training_started_at = perf_counter()

    def _set_training_progress(self, value: Optional[int], message: str) -> None:
        """
        刷新训练进度条文本和状态栏信息，同时显示已耗时和预计剩余时间。
        """
        elapsed_seconds = None if self.training_started_at is None else max(perf_counter() - self.training_started_at, 0.0)
        elapsed_text = self._format_duration_text(elapsed_seconds)
        progress_value = self.training_progress_value if value is None else max(0, min(100, int(value)))
        self.training_progress_value = progress_value
        self.training_progress_bar.setRange(0, 100)
        self.training_progress_bar.setValue(progress_value)
        if elapsed_seconds is not None and 0 < progress_value < 100:
            estimated_total = elapsed_seconds / (progress_value / 100.0)
            remaining_seconds = max(estimated_total - elapsed_seconds, 0.0)
        elif progress_value >= 100:
            remaining_seconds = 0.0
        else:
            remaining_seconds = None
        remaining_text = self._format_duration_text(remaining_seconds)
        if value is None:
            format_text = (
                f"训练进度: {message} ({progress_value}%) | 已耗时 {elapsed_text} | 预计剩余 {remaining_text}"
            )
        else:
            format_text = (
                f"训练进度: {message} ({progress_value}%) | 已耗时 {elapsed_text} | 预计剩余 {remaining_text}"
            )
        self.training_progress_bar.setFormat(format_text)
        self.statusBar().showMessage(format_text)
        QApplication.processEvents()

    def _reset_training_progress(self) -> None:
        """
        把训练进度条恢复到未开始状态。
        """
        self.training_started_at = None
        self.training_progress_value = 0
        self.training_progress_bar.setRange(0, 100)
        self.training_progress_bar.setValue(0)
        self.training_progress_bar.setFormat("训练进度: 未开始")

    def _make_training_progress_callback(
        self,
        start_value: int,
        end_value: int,
        prefix: str,
    ) -> Callable[[Optional[float], str, bool], None]:
        """
        构造一个分段进度回调，把子阶段进度映射到总进度条区间中。
        """
        return build_mapped_progress_callback(start_value, end_value, prefix, self._set_training_progress)

    def _is_training_running(self) -> bool:
        """
        判断当前是否已有后台训练任务在执行，避免重复启动多个训练线程。
        """
        return self.training_thread is not None and self.training_thread.isRunning()

    def _collect_training_request(self) -> Optional[dict]:
        """
        在主线程里完成训练前校验，并把训练所需数据快照整理成后台线程可安全使用的请求对象。
        """
        if self._is_training_running():
            QMessageBox.information(self, "训练进行中", "当前已有训练任务在后台运行，请等待其完成。")
            return None

        if self.sample_df is None:
            QMessageBox.warning(self, "缺少样本", "请先选择训练样本测井数据。")
            return None

        facies_column = self.sample_facies_combo.currentText()
        if not facies_column:
            QMessageBox.warning(self, "字段未设置", "请先选择训练样本岩相字段。")
            return None

        candidate_specs = self._candidate_feature_specs()
        if not candidate_specs:
            QMessageBox.warning(
                self,
                "没有可用曲线",
                "训练样本中没有可用于训练的有效数值曲线，请检查字段设置后再试。",
            )
            return None

        selected_specs = self.selected_feature_specs()
        if not selected_specs:
            QMessageBox.warning(self, "曲线未选择", "请至少勾选一条训练曲线。")
            return None

        algorithm_key = self._current_algorithm_key()
        if algorithm_key in TORCH_MODEL_KEYS and not TORCH_AVAILABLE:
            QMessageBox.warning(self, "环境缺失", "当前环境未安装 PyTorch，无法训练该神经网络算法。")
            return None

        return {
            "sample_df": self.sample_df.copy(),
            "selected_specs": [dict(spec) for spec in selected_specs],
            "facies_column": facies_column,
            "algorithm_key": algorithm_key,
            "algorithm_name": self._current_algorithm_name(),
            "algorithm_params": dict(self._current_algorithm_params()),
            "auto_tune_enabled": self.auto_tune_checkbox.isChecked(),
            "use_smote": self.use_smote_checkbox.isChecked(),
            "feature_scaling_enabled": self._use_feature_scaling(),
            "feature_scaling_method": self._current_feature_scaling_method(),
            "tuning_profile": self._current_tuning_profile(),
            "tune_cv": self.auto_tune_cv_spin.value(),
            "random_state": self.random_state_spin.value(),
            "test_size": self.test_size_spin.value() / 100.0,
            "sample_path": self.sample_path_edit.text(),
            "sample_depth_column": self.sample_depth_combo.currentText(),
        }

    def _start_training_worker(self, request: dict) -> None:
        """
        启动后台训练线程，并把进度、结果和异常统一回传到主线程。
        """
        self._set_training_controls_enabled(False)
        self._start_training_progress()
        self._set_training_progress(0, "正在检查训练数据。")
        self.report_text.clear()
        self.evaluation_canvas.draw_message("模型训练中，请稍候...\n训练过程已移至后台线程。")
        self.tabs.setCurrentIndex(1)

        self.training_thread = QThread(self)
        self.training_worker = TrainingWorker(self._execute_training_request, request)
        self.training_worker.moveToThread(self.training_thread)

        self.training_thread.started.connect(self.training_worker.run)
        self.training_worker.progress_changed.connect(self._on_training_worker_progress)
        self.training_worker.result_ready.connect(self._on_training_worker_result)
        self.training_worker.error_occurred.connect(self._on_training_worker_error)
        self.training_worker.finished.connect(self.training_thread.quit)
        self.training_worker.finished.connect(self.training_worker.deleteLater)
        self.training_thread.finished.connect(self.training_thread.deleteLater)
        self.training_thread.finished.connect(self._on_training_worker_finished)
        self.training_thread.start()

    def _execute_training_request(self, request: dict, progress_callback: Callable[[int, str], None]) -> dict:
        """
        在后台线程中执行完整训练流程，并把需要显示的结果整理成纯数据对象返回主线程。
        """
        train_df = request["sample_df"].copy()
        selected_specs = [dict(spec) for spec in request["selected_specs"]]
        facies_column = str(request["facies_column"])
        algorithm_key = str(request["algorithm_key"])
        algorithm_name = str(request["algorithm_name"])
        algorithm_params = dict(request["algorithm_params"])
        auto_tune_enabled = bool(request["auto_tune_enabled"])
        use_smote = bool(request["use_smote"])
        feature_scaling_enabled = bool(request["feature_scaling_enabled"])
        feature_scaling_method = str(request["feature_scaling_method"])
        tuning_profile = str(request["tuning_profile"])
        tune_cv = int(request["tune_cv"])
        random_state = int(request["random_state"])
        test_size = float(request["test_size"])

        sample_feature_columns = [spec["sample"] for spec in selected_specs]
        common_feature_keys = [spec["key"] for spec in selected_specs]

        progress_callback(8, "正在整理训练样本与曲线。")
        x_train = train_df[sample_feature_columns].apply(pd.to_numeric, errors="coerce")
        x_train = x_train.replace([np.inf, -np.inf], np.nan)
        x_train.columns = common_feature_keys
        y_train = train_df[facies_column].astype(str).str.strip()
        valid_label_mask = y_train.ne("") & y_train.ne("nan")
        x_train = x_train.loc[valid_label_mask]
        y_train = y_train.loc[valid_label_mask]

        valid_feature_mask = x_train.notna().any(axis=1)
        dropped_rows = int((~valid_feature_mask).sum())
        x_train = x_train.loc[valid_feature_mask]
        y_train = y_train.loc[valid_feature_mask]

        if len(x_train) < 4:
            raise ValueError("可用于训练的有效样本太少，至少需要 4 行。")
        if y_train.nunique() < 2:
            raise ValueError("样本中至少需要两个岩相类别。")

        progress_callback(15, "正在编码岩相标签。")
        label_encoder = LabelEncoder()
        encoded_labels = pd.Series(label_encoder.fit_transform(y_train), index=y_train.index)
        encoded_array = encoded_labels.to_numpy(dtype=int)

        can_split = len(x_train) >= 8 and encoded_labels.value_counts().min() >= 2
        evaluation_accuracy: Optional[float] = None
        confusion_matrix_data: Optional[np.ndarray] = None
        confusion_labels: List[str] = [str(label) for label in label_encoder.classes_]
        evaluation_message = ""

        progress_callback(20, "正在划分训练集与测试集。")
        if can_split:
            x_fit, x_test, y_fit, y_test = train_test_split(
                x_train,
                encoded_array,
                test_size=test_size,
                random_state=random_state,
                stratify=encoded_array,
            )
        else:
            x_fit = x_train
            y_fit = encoded_array
            x_test = None
            y_test = None

        eval_model, eval_imputer, eval_scaler, smote_used, best_params, tuning_info = self._fit_selected_algorithm(
            algorithm_key=algorithm_key,
            algorithm_params=algorithm_params,
            x_fit=x_fit,
            y_fit=np.asarray(y_fit, dtype=int),
            random_state=random_state,
            auto_tune=auto_tune_enabled,
            use_smote=use_smote,
            feature_scaling_enabled=feature_scaling_enabled,
            feature_scaling_method=feature_scaling_method,
            tuning_profile=tuning_profile,
            tune_cv=tune_cv,
            progress_callback=build_mapped_progress_callback(22, 68, "评估模型：", progress_callback),
        )

        report_lines = [
            f"{algorithm_name} 岩相分类",
            "==============================",
            f"训练样本数: {len(x_train)}",
            f"岩相类别数: {len(label_encoder.classes_)}",
            f"分类算法: {algorithm_name}",
            f"算法参数: {best_params}",
            f"自动调优: {'启用' if auto_tune_enabled else '关闭'}",
            f"曲线标准化: {format_scaling_text(feature_scaling_enabled, feature_scaling_method)}",
            f"调优档位: {dict(TUNING_PROFILE_OPTIONS).get(tuning_profile, tuning_profile)}",
            f"使用曲线: {', '.join(spec['display'] for spec in selected_specs)}",
            f"SMOTE: {'启用' if smote_used else '未启用'}",
        ]
        if dropped_rows:
            report_lines.append(f"因曲线值全部缺失被剔除的样本行数: {dropped_rows}")
        if tuning_info.get("enabled"):
            report_lines.append(
                f"调优结果: {'已执行' if tuning_info.get('performed') else '已跳过'}  "
                f"方式={tuning_info.get('method') or '无'}  "
                f"最佳分数={tuning_info.get('best_score')}"
            )
            if tuning_info.get("note"):
                report_lines.append(f"调优备注: {tuning_info.get('note')}")

        progress_callback(72, "正在生成评估结果。")
        if x_test is not None and y_test is not None:
            x_test_ready = eval_imputer.transform(x_test)
            if eval_scaler is not None:
                x_test_ready = eval_scaler.transform(x_test_ready)
            evaluation_bundle = {
                "model_kind": "torch" if algorithm_key in TORCH_MODEL_KEYS else "sklearn",
                "algorithm_key": algorithm_key,
                "algorithm_params": best_params,
                "model": eval_model if algorithm_key not in TORCH_MODEL_KEYS else None,
                "model_state_dict": eval_model.state_dict() if algorithm_key in TORCH_MODEL_KEYS else None,
                "input_dim": x_test_ready.shape[1],
                "num_classes": len(label_encoder.classes_),
            }
            y_pred, _ = self._predict_codes_and_probabilities(evaluation_bundle, x_test_ready)
            accuracy = accuracy_score(y_test, y_pred)
            evaluation_accuracy = float(accuracy)
            report_lines.extend(
                [
                    f"测试集样本数: {len(x_test)}",
                    f"准确率: {accuracy:.4f}",
                    "",
                    classification_report(
                        y_test,
                        y_pred,
                        labels=np.arange(len(confusion_labels)),
                        target_names=confusion_labels,
                        zero_division=0,
                    ),
                ]
            )
            confusion_matrix_data = confusion_matrix(y_test, y_pred, labels=np.arange(len(confusion_labels)))
        else:
            report_lines.extend(
                [
                    "",
                    "当前样本量较小，已直接使用全部样本训练模型，未单独划分测试集。",
                ]
            )
            evaluation_message = "样本量不足以稳定划分测试集。\n已完成模型训练，可继续对预测曲线执行分类。"

        final_model, imputer, scaler, _, final_params, _ = self._fit_selected_algorithm(
            algorithm_key=algorithm_key,
            algorithm_params=best_params,
            x_fit=x_train,
            y_fit=encoded_array,
            random_state=random_state,
            auto_tune=False,
            use_smote=use_smote,
            feature_scaling_enabled=feature_scaling_enabled,
            feature_scaling_method=feature_scaling_method,
            tuning_profile=tuning_profile,
            tune_cv=tune_cv,
            progress_callback=build_mapped_progress_callback(75, 96, "最终模型：", progress_callback),
        )

        progress_callback(98, "正在整理模型信息。")
        trained_model_bundle = self._build_trained_model_bundle(
            selected_specs=selected_specs,
            facies_column=facies_column,
            smote_used=smote_used,
            feature_scaling_enabled=feature_scaling_enabled,
            feature_scaling_method=feature_scaling_method,
            algorithm_key=algorithm_key,
            algorithm_params=final_params,
            tuning_info=tuning_info,
            model_name=algorithm_name,
            train_file=str(request["sample_path"]),
            sample_depth_column=str(request["sample_depth_column"]),
            label_encoder=label_encoder,
            final_model=final_model,
            imputer=imputer,
            scaler=scaler,
            training_samples=len(x_train),
            class_count=len(label_encoder.classes_),
            test_samples=len(x_test) if x_test is not None else None,
            evaluation_accuracy=evaluation_accuracy,
            tuning_profile=tuning_profile,
            tune_cv=tune_cv,
        )

        return {
            "final_model": final_model,
            "label_encoder": label_encoder,
            "trained_model_bundle": trained_model_bundle,
            "report_text": "\n".join(report_lines),
            "confusion_matrix": confusion_matrix_data,
            "confusion_labels": confusion_labels,
            "evaluation_accuracy": evaluation_accuracy,
            "evaluation_message": evaluation_message,
            "status_message": "模型训练完成，可保存模型或开始预测。",
        }

    def _on_training_worker_progress(self, value: object, message: str) -> None:
        """
        接收后台线程发回的训练进度，并在主线程中刷新进度条。
        """
        self._set_training_progress(None if value is None else int(value), message)

    def _on_training_worker_result(self, result: object) -> None:
        """
        接收后台训练结果并回填到界面与内存状态中。
        """
        result_data = dict(result or {})
        self.final_model = result_data.get("final_model")
        self.label_encoder = result_data.get("label_encoder")
        self.trained_model_bundle = result_data.get("trained_model_bundle")
        self.report_text.setPlainText(str(result_data.get("report_text", "")))

        confusion_matrix_data = result_data.get("confusion_matrix")
        if confusion_matrix_data is not None and result_data.get("evaluation_accuracy") is not None:
            self._draw_confusion_matrix(
                np.asarray(confusion_matrix_data),
                list(result_data.get("confusion_labels", [])),
                float(result_data.get("evaluation_accuracy")),
            )
        else:
            self.evaluation_canvas.draw_message(
                str(result_data.get("evaluation_message") or "训练完成，但暂无可显示的评估图。")
            )

        self._update_model_info_edit()
        self._refresh_summary()
        self.tabs.setCurrentIndex(1)
        self._set_training_progress(100, str(result_data.get("status_message") or "模型训练完成。"))

    def _on_training_worker_error(self, error_text: str) -> None:
        """
        处理后台训练异常，并在主线程中向用户展示错误原因。
        """
        self._set_training_progress(0, "训练失败。")
        QMessageBox.critical(self, "训练失败", error_text)

    def _on_training_worker_finished(self) -> None:
        """
        在线程退出后释放引用并恢复界面控件状态。
        """
        self.training_worker = None
        self.training_thread = None
        self._set_training_controls_enabled(True)
    def _build_data_tab(self) -> QWidget:
        """
        构建“数据预览”页签，显示样本摘要、训练样本预览和预测曲线预览。
        """
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setMinimumHeight(180)

        sample_group = QGroupBox("训练样本预览")
        sample_layout = QVBoxLayout(sample_group)
        self.sample_preview_table = self._create_table_widget()
        sample_layout.addWidget(self.sample_preview_table)

        curve_group = QGroupBox("预测曲线预览")
        curve_layout = QVBoxLayout(curve_group)
        self.curve_preview_table = self._create_table_widget()
        curve_layout.addWidget(self.curve_preview_table)

        preview_splitter = QSplitter(QT_VERTICAL)
        preview_splitter.addWidget(sample_group)
        preview_splitter.addWidget(curve_group)
        preview_splitter.setSizes([340, 340])

        layout.addWidget(self.summary_text)
        layout.addWidget(preview_splitter, 1)
        return tab

    def _build_evaluation_tab(self) -> QWidget:
        """
        构建“分类评估”页签，显示训练报告和混淆矩阵。
        """
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.report_text = QTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setMinimumHeight(240)

        self.evaluation_canvas = MatplotlibCanvas()
        layout.addWidget(self.report_text)
        layout.addWidget(self.evaluation_canvas, 1)
        return tab

    def _build_prediction_tab(self) -> QWidget:
        """
        构建“预测结果”页签，显示预测表格和岩相剖面图。
        """
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.prediction_preview_table = self._create_table_widget()
        self.prediction_canvas = MatplotlibCanvas()

        splitter = QSplitter(QT_VERTICAL)
        preview_group = QGroupBox("分类结果预览")
        preview_layout = QVBoxLayout(preview_group)
        preview_layout.addWidget(self.prediction_preview_table)

        plot_group = QGroupBox("岩相预测剖面")
        plot_layout = QVBoxLayout(plot_group)
        plot_layout.addWidget(self.prediction_canvas)

        splitter.addWidget(preview_group)
        splitter.addWidget(plot_group)
        splitter.setSizes([360, 320])

        layout.addWidget(splitter)
        return tab

    def _create_table_widget(self) -> QTableWidget:
        """
        创建统一风格的只读表格控件，供多个区域复用。
        """
        table = QTableWidget()
        table.setEditTriggers(AIV_NO_EDIT_TRIGGERS)
        table.setSelectionBehavior(AIV_SELECT_ROWS)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setStretchLastSection(True)
        return table

    def _load_dataset_dataframe(self, dataset_option: dict) -> pd.DataFrame:
        if self.load_dataset_callback is None:
            raise ValueError("主程序尚未提供测井数据库读取接口。")
        dataset_id = int(dataset_option.get("dataset_id") or 0)
        if dataset_id <= 0:
            raise ValueError("测井数据集编号无效。")
        payload = self.load_dataset_callback(dataset_id)
        if not isinstance(payload, dict):
            raise ValueError("测井数据集内容无效。")
        curves_payload = payload.get("curves_payload")
        return build_dataframe_from_well_log_payload(curves_payload if isinstance(curves_payload, dict) else {})

    def select_sample_dataset(self) -> None:
        """
        从主程序数据库中选择训练样本测井并加载。
        """
        dataset_option = self._select_database_dataset("训练样本", self.sample_dataset_option)
        if dataset_option is None:
            return

        try:
            dataframe = self._load_dataset_dataframe(dataset_option)
        except Exception as exc:
            QMessageBox.critical(self, "加载失败", str(exc))
            return

        display_name = self._dataset_display_name(dataset_option)
        self.sample_df = dataframe
        self.sample_dataset_option = dict(dataset_option)
        self.sample_numeric_columns = infer_numeric_columns(dataframe)
        self.sample_path_edit.setText(display_name)
        self._populate_sample_combos()
        self._update_feature_list()
        self._invalidate_trained_model(reset_views=True)
        self._refresh_previews()
        self.statusBar().showMessage(f"已载入训练样本: {display_name}")

    def select_curve_dataset(self) -> None:
        """
        从主程序数据库中选择预测曲线测井并加载。
        """
        dataset_option = self._select_database_dataset("预测曲线", self.curve_dataset_option)
        if dataset_option is None:
            return

        try:
            dataframe = self._load_dataset_dataframe(dataset_option)
        except Exception as exc:
            QMessageBox.critical(self, "加载失败", str(exc))
            return

        display_name = self._dataset_display_name(dataset_option)
        self.curve_df = dataframe
        self.curve_dataset_option = dict(dataset_option)
        self.curve_numeric_columns = infer_numeric_columns(dataframe)
        self.curve_path_edit.setText(display_name)
        self._populate_curve_combos()
        self._clear_prediction_state(keep_loaded_model=True, reset_canvas=True)
        self._refresh_model_match_preview()
        self._refresh_previews()
        self.statusBar().showMessage(f"已载入预测曲线: {display_name}")

    def _populate_sample_combos(self) -> None:
        """
        根据训练样本表中的列名刷新样本深度字段和岩相字段下拉框。
        """
        columns = list(self.sample_df.columns) if self.sample_df is not None else []
        self._populate_combo(self.sample_depth_combo, columns, DEPTH_CANDIDATES, allow_empty=True)
        self._populate_combo(self.sample_facies_combo, columns, FACIES_CANDIDATES, allow_empty=False)

    def _populate_curve_combos(self) -> None:
        """
        根据预测曲线表中的列名刷新预测深度字段下拉框。
        """
        columns = list(self.curve_df.columns) if self.curve_df is not None else []
        self._populate_combo(self.curve_depth_combo, columns, DEPTH_CANDIDATES, allow_empty=True)

    def _populate_combo(
        self,
        combo: QComboBox,
        columns: Sequence[str],
        candidates: Sequence[str],
        allow_empty: bool,
    ) -> None:
        """
        向下拉框中填充候选列名，并尽量保留原选择或自动猜测默认项。
        """
        current_text = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        if allow_empty:
            combo.addItem("")
        for column in columns:
            combo.addItem(column)

        target = current_text if current_text in columns else guess_column(columns, candidates, fallback_first=not allow_empty)
        if target:
            combo.setCurrentText(target)
        combo.blockSignals(False)

    def _candidate_feature_specs(self) -> List[dict]:
        """
        从训练样本中整理出可作为训练输入的数值曲线候选清单。
        """
        if self.sample_df is None:
            self.training_ambiguous_features = []
            self.match_diagnostics = self._empty_match_diagnostics()
            return []

        sample_depth = self.sample_depth_combo.currentText()
        facies_column = self.sample_facies_combo.currentText()
        sample_candidates = [column for column in self.sample_numeric_columns if column not in {sample_depth, facies_column}]

        sample_lookup = build_normalized_column_map(sample_candidates)
        specs: List[dict] = []
        ambiguous_features: List[str] = []
        for key in sorted(sample_lookup):
            sample_columns = sample_lookup[key]
            if len(sample_columns) == 1:
                sample_column = sample_columns[0]
                specs.append(
                    {
                        "key": key,
                        "sample": sample_column,
                        "display": sample_column,
                    }
                )
            else:
                ambiguous_features.extend(sample_columns)

        self.training_ambiguous_features = ambiguous_features
        return specs

    def _update_feature_list(self) -> None:
        """
        刷新左侧训练曲线勾选列表，并维持之前的勾选状态。
        """
        specs = self._candidate_feature_specs()
        previously_checked = set(self.feature_key_memory) or {spec["key"] for spec in specs}

        self.feature_list.blockSignals(True)
        self.feature_list.clear()
        for spec in specs:
            item = QListWidgetItem(spec["display"])
            item.setFlags(item.flags() | QT_ITEM_IS_USER_CHECKABLE)
            item.setData(QT_USER_ROLE, spec)
            item.setCheckState(QT_CHECKED if spec["key"] in previously_checked else QT_UNCHECKED)
            self.feature_list.addItem(item)
        self.feature_list.blockSignals(False)

        self.feature_key_memory = {spec["key"] for spec in self.selected_feature_specs()}
        self._update_feature_hint(specs)
        if self.trained_model_bundle is not None or self.final_model is not None:
            self._invalidate_trained_model(reset_views=True)
        else:
            self._refresh_summary()

    def _update_feature_hint(self, specs: Sequence[dict]) -> None:
        """
        更新训练曲线区域的提示文字，告诉用户识别到多少曲线以及是否存在歧义。
        """
        if self.sample_df is None:
            self.feature_hint_label.setText("请先选择训练样本测井数据。")
            return

        selected_count = len(self.selected_feature_specs())
        hint_parts = [f"训练样本中识别到 {len(specs)} 条可训练数值曲线，当前已勾选 {selected_count} 条。"]
        if self.training_ambiguous_features:
            hint_parts.append(f"有 {len(self.training_ambiguous_features)} 条同名歧义曲线已排除")
        self.feature_hint_label.setText("  ".join(hint_parts))

    def _on_feature_item_changed(self, _item: QListWidgetItem) -> None:
        """
        训练曲线勾选状态变化时更新缓存并使旧模型失效。
        """
        self.feature_key_memory = {spec["key"] for spec in self.selected_feature_specs()}
        self._update_feature_hint(self._candidate_feature_specs())
        if self.trained_model_bundle is not None or self.final_model is not None:
            self._invalidate_trained_model(reset_views=True)
        else:
            self._refresh_summary()

    def selected_feature_specs(self) -> List[dict]:
        """
        返回当前被勾选用于训练的曲线清单。
        """
        specs: List[dict] = []
        for row in range(self.feature_list.count()):
            item = self.feature_list.item(row)
            if item.checkState() == QT_CHECKED:
                specs.append(item.data(QT_USER_ROLE))
        return specs

    def select_all_features(self) -> None:
        """
        将所有可训练曲线一次性全部勾选。
        """
        self.feature_list.blockSignals(True)
        for row in range(self.feature_list.count()):
            self.feature_list.item(row).setCheckState(QT_CHECKED)
        self.feature_list.blockSignals(False)
        self._on_feature_item_changed(None)

    def clear_all_features(self) -> None:
        """
        取消所有训练曲线勾选。
        """
        self.feature_list.blockSignals(True)
        for row in range(self.feature_list.count()):
            self.feature_list.item(row).setCheckState(QT_UNCHECKED)
        self.feature_list.blockSignals(False)
        self._on_feature_item_changed(None)

    def _refresh_previews(self) -> None:
        """
        同步刷新训练样本和预测曲线预览表以及摘要信息。
        """
        self._set_table_dataframe(self.sample_preview_table, self.sample_df)
        self._set_table_dataframe(self.curve_preview_table, self.curve_df)
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        """
        重建摘要区文字，把当前数据状态、算法状态和预测状态集中展示出来。
        """
        selected_features = self.selected_feature_specs()
        lines = [
            "数据概览",
            "==============================",
        ]

        if self.sample_df is not None:
            lines.extend(
                [
                    f"训练样本数据: {self.sample_path_edit.text() or '未选择'}",
                    f"训练样本规模: {self.sample_df.shape[0]} 行 x {self.sample_df.shape[1]} 列",
                    f"训练样本深度字段: {self.sample_depth_combo.currentText() or '未选择'}",
                    f"训练样本岩相字段: {self.sample_facies_combo.currentText() or '未选择'}",
                    "",
                ]
            )
        else:
            lines.extend(["训练样本数据: 未选择", ""])

        if self.curve_df is not None:
            lines.extend(
                [
                    f"预测曲线数据: {self.curve_path_edit.text() or '未选择'}",
                    f"预测曲线规模: {self.curve_df.shape[0]} 行 x {self.curve_df.shape[1]} 列",
                    f"预测曲线深度字段: {self.curve_depth_combo.currentText() or '未选择'}",
                    "",
                ]
            )
        else:
            lines.extend(["预测曲线数据: 未选择", ""])

        lines.append(f"当前训练曲线数: {len(self._candidate_feature_specs())}")
        lines.append(f"当前选择算法: {self._current_algorithm_name()}")
        lines.append(
            f"自动调优设置: {'开启' if self.auto_tune_checkbox.isChecked() else '关闭'}"
            + (f" / {dict(TUNING_PROFILE_OPTIONS).get(self._current_tuning_profile(), self._current_tuning_profile())}" if self.auto_tune_checkbox.isChecked() else "")
        )
        lines.append(
            f"曲线标准化: {format_scaling_text(self._use_feature_scaling(), self._current_feature_scaling_method())}"
        )
        lines.append(f"薄层去除值: {self._current_thin_layer_threshold():.2f}")
        if self.training_ambiguous_features:
            lines.append("训练样本中同名歧义曲线: " + ", ".join(self.training_ambiguous_features[:12]))
        lines.append("")

        if self.trained_model_bundle is not None:
            lines.append(
                f"内存中的已训练模型: {self.trained_model_bundle['model_name']}，共 {len(self.trained_model_bundle['training_features'])} 条训练曲线"
            )
            lines.append(f"训练模型自动调优: {'是' if self.trained_model_bundle.get('auto_tuned') else '否'}")
            lines.append(
                "训练模型曲线标准化: "
                + format_scaling_text(
                    self._bundle_uses_feature_scaling(self.trained_model_bundle),
                    self._bundle_feature_scaling_method(self.trained_model_bundle),
                )
            )
        if self.loaded_model_bundle is not None:
            model_name = Path(self.loaded_model_path).name if self.loaded_model_path else "未命名模型"
            lines.append(f"当前已加载预测模型: {model_name}")
            lines.append(f"模型要求曲线数: {len(self.loaded_model_bundle.get('training_features', []))}")
            lines.append(f"加载模型自动调优: {'是' if self.loaded_model_bundle.get('auto_tuned') else '否'}")
            lines.append(
                "加载模型曲线标准化: "
                + format_scaling_text(
                    self._bundle_uses_feature_scaling(self.loaded_model_bundle),
                    self._bundle_feature_scaling_method(self.loaded_model_bundle),
                )
            )
            if self._bundle_uses_feature_scaling(self.loaded_model_bundle) != self._use_feature_scaling():
                lines.append("当前标准化设置与已加载模型不一致，预测前需要调整一致。")
            elif self._bundle_uses_feature_scaling(self.loaded_model_bundle) and (
                self._bundle_feature_scaling_method(self.loaded_model_bundle) != self._current_feature_scaling_method()
            ):
                lines.append("当前标准化方式与已加载模型不一致，预测前需要调整一致。")
            if self.curve_df is not None:
                lines.append(f"模型与预测曲线匹配成功数: {len(self.match_diagnostics['matched'])}")
                if self.match_diagnostics["model_only"]:
                    lines.append("仅模型存在: " + ", ".join(self.match_diagnostics["model_only"][:12]))
                if self.match_diagnostics["prediction_only"]:
                    lines.append("仅预测曲线存在: " + ", ".join(self.match_diagnostics["prediction_only"][:12]))
                if self.match_diagnostics["ambiguous_model"] or self.match_diagnostics["ambiguous_prediction"]:
                    lines.append(
                        "存在同名歧义，未自动匹配: "
                        + ", ".join((self.match_diagnostics["ambiguous_model"] + self.match_diagnostics["ambiguous_prediction"])[:12])
                    )
        if self.prediction_df is not None and "薄层调整" in self.prediction_df.columns:
            adjusted_count = int(pd.to_numeric(self.prediction_df["薄层调整"], errors="coerce").fillna(0).astype(int).sum())
            lines.append(f"薄层去除调整样本数: {adjusted_count}")
            if self.thin_layer_detail_df is not None:
                lines.append(f"薄层归并记录数: {len(self.thin_layer_detail_df)}")
            lines.append("")

        if selected_features:
            selected_text = ", ".join(spec["display"] for spec in selected_features)
        else:
            selected_text = "未选择"
        lines.append(f"用于训练的曲线: {selected_text}")
        self.summary_text.setPlainText("\n".join(lines))

    def _set_table_dataframe(self, table: QTableWidget, dataframe: Optional[pd.DataFrame]) -> None:
        """
        把数据表前若干行填充到界面表格中显示。
        """
        if dataframe is None or dataframe.empty:
            table.clear()
            table.setRowCount(0)
            table.setColumnCount(0)
            return

        preview = dataframe.head(PREVIEW_ROWS).copy()
        table.setRowCount(len(preview))
        table.setColumnCount(len(preview.columns))
        table.setHorizontalHeaderLabels([str(column) for column in preview.columns])

        for row_index, (_, row) in enumerate(preview.iterrows()):
            for column_index, value in enumerate(row):
                text = "" if pd.isna(value) else str(value)
                table.setItem(row_index, column_index, QTableWidgetItem(text))
        table.resizeColumnsToContents()

    def _update_model_info_edit(self) -> None:
        """
        根据当前模型状态刷新顶部模型信息文本。
        """
        if self.trained_model_bundle is not None and self.loaded_model_bundle is not None:
            model_name = Path(self.loaded_model_path).name if self.loaded_model_path else "已加载模型"
            feature_count = len(self.trained_model_bundle.get("training_features", []))
            self.model_info_edit.setText(f"已训练未保存({feature_count}条) / 已加载:{model_name}")
            self.model_detail_button.setEnabled(True)
            return

        if self.loaded_model_bundle is not None:
            model_name = Path(self.loaded_model_path).name if self.loaded_model_path else "已加载模型"
            self.model_info_edit.setText(model_name)
            self.model_detail_button.setEnabled(True)
            return

        if self.trained_model_bundle is not None:
            feature_count = len(self.trained_model_bundle.get("training_features", []))
            self.model_info_edit.setText(f"{self.trained_model_bundle['model_name']} 未保存 ({feature_count} 条曲线)")
            self.model_detail_button.setEnabled(True)
            return

        self.model_info_edit.clear()
        self.model_detail_button.setEnabled(False)

    def _active_model_bundle_and_source(self) -> tuple[Optional[dict], str]:
        """
        确定当前“模型详情”应展示哪个模型，以及其来源路径。
        """
        if self.loaded_model_bundle is not None:
            return self.loaded_model_bundle, self.loaded_model_path
        if self.trained_model_bundle is not None:
            return self.trained_model_bundle, ""
        return None, ""

    def _format_model_details(self, model_bundle: dict, source_path: str) -> str:
        """
        把模型元数据整理成可直接显示的多行文本。
        """
        lines = [
            "模型信息详情",
            "==============================",
            f"模型名称: {model_bundle.get('model_name', '未知')}",
            f"算法标识: {model_bundle.get('algorithm_key', '未知')}",
            f"模型格式版本: {model_bundle.get('model_format_version', '未知')}",
            f"训练时间: {model_bundle.get('created_at', '未知')}",
            f"模型类型: {'神经网络' if model_bundle.get('model_kind') == 'torch' else '传统机器学习'}",
            f"是否自动调优: {'是' if model_bundle.get('auto_tuned') else '否'}",
            f"调优档位: {dict(TUNING_PROFILE_OPTIONS).get(model_bundle.get('auto_tune_profile'), model_bundle.get('auto_tune_profile', '未知'))}",
            f"调优交叉验证折数: {model_bundle.get('auto_tune_cv', '未知')}",
            f"SMOTE: {'启用' if model_bundle.get('smote_used') else '未启用'}",
            "曲线标准化: "
            + format_scaling_text(
                self._bundle_uses_feature_scaling(model_bundle),
                self._bundle_feature_scaling_method(model_bundle),
            ),
            f"训练样本来源: {model_bundle.get('train_file', '未知')}",
            f"岩相字段: {model_bundle.get('facies_column', '未知')}",
            f"深度字段: {model_bundle.get('sample_depth_column', '未知')}",
            f"训练样本数: {model_bundle.get('training_samples', '未知')}",
            f"类别数: {model_bundle.get('class_count', '未知')}",
            f"测试集样本数: {model_bundle.get('test_samples', '未知')}",
            f"评估准确率: {model_bundle.get('evaluation_accuracy', '未知')}",
            "",
            "最终参数",
            "------------------------------",
            str(model_bundle.get("algorithm_params", {})),
            "",
            "训练曲线",
            "------------------------------",
            ", ".join(model_bundle.get("training_features", [])) or "无",
            "",
            "类别标签",
            "------------------------------",
            ", ".join(model_bundle.get("classes", [])) or "无",
        ]

        tuning_info = model_bundle.get("tuning_info")
        if tuning_info:
            lines.extend(
                [
                    "",
                    "自动调优信息",
                    "------------------------------",
                    f"调优方式: {tuning_info.get('method', '未知')}",
                    f"是否实际执行: {'是' if tuning_info.get('performed') else '否'}",
                    f"最佳分数: {tuning_info.get('best_score', '未知')}",
                    f"候选数量: {tuning_info.get('candidate_count', '未知')}",
                    f"备注: {tuning_info.get('note', '')}",
                ]
            )

        if source_path:
            lines.extend(
                [
                    "",
                    "模型文件路径",
                    "------------------------------",
                    source_path,
                ]
            )

        return "\n".join(lines)

    def _model_details_payload(self, model_bundle: dict, source_path: str) -> dict:
        """
        把模型关键信息整理为可导出的结构化字典。
        """
        return {
            "model_name": model_bundle.get("model_name", "未知"),
            "algorithm_key": model_bundle.get("algorithm_key", "未知"),
            "algorithm_label": ALGORITHM_NAME_MAP.get(model_bundle.get("algorithm_key", ""), model_bundle.get("model_name", "未知")),
            "model_format_version": model_bundle.get("model_format_version", ""),
            "created_at": model_bundle.get("created_at", "未知"),
            "model_kind": model_bundle.get("model_kind", "未知"),
            "auto_tuned": bool(model_bundle.get("auto_tuned")),
            "auto_tune_profile": model_bundle.get("auto_tune_profile", ""),
            "auto_tune_profile_label": dict(TUNING_PROFILE_OPTIONS).get(model_bundle.get("auto_tune_profile"), model_bundle.get("auto_tune_profile", "")),
            "auto_tune_cv": model_bundle.get("auto_tune_cv", ""),
            "smote_used": bool(model_bundle.get("smote_used")),
            "feature_scaling_enabled": self._bundle_uses_feature_scaling(model_bundle),
            "feature_scaling_method": self._bundle_feature_scaling_method(model_bundle),
            "feature_scaling_method_label": scaling_method_label(self._bundle_feature_scaling_method(model_bundle)),
            "train_file": model_bundle.get("train_file", ""),
            "source_model_file": source_path,
            "facies_column": model_bundle.get("facies_column", ""),
            "sample_depth_column": model_bundle.get("sample_depth_column", ""),
            "training_samples": model_bundle.get("training_samples", ""),
            "class_count": model_bundle.get("class_count", ""),
            "test_samples": model_bundle.get("test_samples", ""),
            "evaluation_accuracy": model_bundle.get("evaluation_accuracy", ""),
            "algorithm_params": model_bundle.get("algorithm_params", {}),
            "training_features": list(model_bundle.get("training_features", [])),
            "feature_keys": list(model_bundle.get("feature_keys", [])),
            "classes": list(model_bundle.get("classes", [])),
            "tuning_info": model_bundle.get("tuning_info", {}),
        }

    def _export_model_details_text(self, model_bundle: dict, source_path: str) -> None:
        """
        把模型详情导出为文本文件。
        """
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出模型详情为 TXT",
            "模型信息详情.txt",
            "Text 文件 (*.txt)",
        )
        if not path:
            return

        output_path = Path(path)
        if output_path.suffix.lower() != ".txt":
            output_path = output_path.with_suffix(".txt")

        try:
            output_path.write_text(self._format_model_details(model_bundle, source_path), encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return

        QMessageBox.information(self, "导出成功", f"模型详情已导出到:\n{output_path}")

    def _export_model_details_json(self, model_bundle: dict, source_path: str) -> None:
        """
        把模型详情导出为结构化数据文件。
        """
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出模型详情为 JSON",
            "模型信息详情.json",
            "JSON 文件 (*.json)",
        )
        if not path:
            return

        output_path = Path(path)
        if output_path.suffix.lower() != ".json":
            output_path = output_path.with_suffix(".json")

        try:
            payload = self._model_details_payload(model_bundle, source_path)
            output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return

        QMessageBox.information(self, "导出成功", f"模型详情已导出到:\n{output_path}")

    def show_model_details(self) -> None:
        """
        弹出模型详情窗口并提供导出操作。
        """
        model_bundle, source_path = self._active_model_bundle_and_source()
        if model_bundle is None:
            QMessageBox.information(self, "没有模型", "当前没有可查看的模型信息。")
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("模型信息详情")
        dialog.resize(720, 560)
        layout = QVBoxLayout(dialog)

        details_edit = QTextEdit()
        details_edit.setReadOnly(True)
        details_edit.setPlainText(self._format_model_details(model_bundle, source_path))
        layout.addWidget(details_edit)

        button_box = QDialogButtonBox(BUTTONBOX_OK)
        export_txt_button = button_box.addButton("导出为 TXT", BUTTON_ROLE_ACTION)
        export_json_button = button_box.addButton("导出为 JSON", BUTTON_ROLE_ACTION)
        export_txt_button.clicked.connect(lambda: self._export_model_details_text(model_bundle, source_path))
        export_json_button.clicked.connect(lambda: self._export_model_details_json(model_bundle, source_path))
        button_box.accepted.connect(dialog.accept)
        layout.addWidget(button_box)

        dialog_exec(dialog)

    def _invalidate_trained_model(self, reset_views: bool) -> None:
        """
        在训练条件变化后清空内存中的训练模型和评估结果。
        """
        self.final_model = None
        self.label_encoder = None
        self.trained_model_bundle = None
        self.save_model_button.setEnabled(False)
        if reset_views:
            self._reset_training_views()
        self._update_model_info_edit()
        self._refresh_summary()

    def _clear_prediction_state(self, keep_loaded_model: bool, reset_canvas: bool) -> None:
        """
        清空预测结果、薄层明细和已显示的预测剖面。
        """
        self.prediction_df = None
        self.base_prediction_df = None
        self.thin_layer_detail_df = None
        self.last_prediction_specs = []
        self.export_button.setEnabled(False)
        self.thin_layer_detail_button.setEnabled(False)
        self._set_table_dataframe(self.prediction_preview_table, None)
        self.match_diagnostics = self._empty_match_diagnostics()
        if not keep_loaded_model:
            self.loaded_model_bundle = None
            self.loaded_model_path = ""
        if reset_canvas:
            self._reset_prediction_views()
        self._update_model_info_edit()
        self._refresh_summary()

    def _on_prediction_postprocess_changed(self, *_args) -> None:
        """
        薄层去除参数变化时，基于现有预测结果即时重新执行后处理。
        """
        self._refresh_summary()
        if self.loaded_model_bundle is None or self.base_prediction_df is None or not self.last_prediction_specs:
            return
        try:
            self._apply_prediction_postprocess_and_refresh(self.loaded_model_bundle, update_status=True)
        except Exception as exc:
            QMessageBox.warning(self, "薄层去除失败", str(exc))

    def _refresh_model_match_preview(self) -> None:
        """
        在已有模型和预测曲线时刷新匹配诊断信息。
        """
        if self.loaded_model_bundle is None or self.curve_df is None:
            self.match_diagnostics = self._empty_match_diagnostics()
            self._refresh_summary()
            return

        _, diagnostics = self._match_model_features_to_curve(self.loaded_model_bundle)
        self.match_diagnostics = diagnostics
        self._refresh_summary()

    def _build_trained_model_bundle(
        self,
        selected_specs: Sequence[dict],
        facies_column: str,
        smote_used: bool,
        feature_scaling_enabled: bool,
        feature_scaling_method: str,
        algorithm_key: str,
        algorithm_params: Dict[str, object],
        tuning_info: Dict[str, object],
        model_name: str,
        train_file: str,
        sample_depth_column: str,
        label_encoder: LabelEncoder,
        final_model: object,
        imputer: SimpleImputer,
        scaler: Optional[object],
        training_samples: int,
        class_count: int,
        test_samples: Optional[int],
        evaluation_accuracy: Optional[float],
        tuning_profile: str,
        tune_cv: int,
    ) -> dict:
        """
        把训练好的模型、预处理器和元信息打包成可保存的模型对象。
        """
        bundle = {
            "model_format_version": MODEL_BUNDLE_FORMAT_VERSION,
            "algorithm_key": algorithm_key,
            "model_name": model_name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "train_file": train_file,
            "facies_column": facies_column,
            "sample_depth_column": sample_depth_column,
            "training_features": [spec["sample"] for spec in selected_specs],
            "feature_keys": [spec["key"] for spec in selected_specs],
            "algorithm_params": algorithm_params,
            "auto_tuned": bool(tuning_info.get("performed")),
            "auto_tune_profile": tuning_profile,
            "auto_tune_cv": tune_cv,
            "tuning_info": tuning_info,
            "feature_scaling_enabled": bool(feature_scaling_enabled),
            "feature_scaling_method": feature_scaling_method if feature_scaling_enabled else "none",
            "classes": [str(item) for item in label_encoder.classes_],
            "training_samples": training_samples,
            "class_count": class_count,
            "test_samples": test_samples if test_samples is not None else "未划分",
            "evaluation_accuracy": round(float(evaluation_accuracy), 6) if evaluation_accuracy is not None else "未评估",
            "label_encoder": label_encoder,
            "imputer": imputer,
            "scaler": scaler,
            "smote_used": smote_used,
        }
        if algorithm_key in TORCH_MODEL_KEYS:
            bundle["model_kind"] = "torch"
            bundle["model_state_dict"] = final_model.state_dict()
            bundle["input_dim"] = len(selected_specs)
            bundle["num_classes"] = len(label_encoder.classes_)
        else:
            bundle["model_kind"] = "sklearn"
            bundle["model"] = final_model
        return bundle

    def _restore_model_from_bundle(self, model_bundle: dict):
        """
        从模型包中恢复可直接推理的模型对象。
        """
        if model_bundle.get("model_kind") == "torch":
            model = create_torch_model(
                algorithm_key=model_bundle["algorithm_key"],
                input_dim=int(model_bundle["input_dim"]),
                num_classes=int(model_bundle["num_classes"]),
                params=model_bundle["algorithm_params"],
            )
            model.load_state_dict(model_bundle["model_state_dict"])
            model.eval()
            return model
        return model_bundle["model"]

    def _fit_selected_algorithm(
        self,
        algorithm_key: str,
        algorithm_params: Dict[str, object],
        x_fit: pd.DataFrame,
        y_fit: np.ndarray,
        random_state: int,
        auto_tune: bool,
        use_smote: bool,
        feature_scaling_enabled: bool,
        feature_scaling_method: str,
        tuning_profile: str,
        tune_cv: int,
        progress_callback: Optional[Callable[[Optional[float], str, bool], None]] = None,
    ) -> tuple[object, SimpleImputer, Optional[object], bool, Dict[str, object], Dict[str, object]]:
        """
        执行一次完整拟合流程，包括预处理、调优和训练。
        """
        def report(progress_fraction: Optional[float], message: str, busy: bool = False) -> None:
            """
            把训练阶段的进度和状态传递给外部进度条。
            """
            if progress_callback is not None:
                progress_callback(progress_fraction, message, busy)

        # 先把原始特征整理成模型可直接使用的数值矩阵，并记住填补器与标准化器，
        # 这样预测阶段才能对外部曲线使用完全一致的预处理方式。
        report(0.05, "正在进行缺失值处理与标准化准备。")
        x_fit_ready, _, imputer, scaler = transform_features(
            x_fit=x_fit,
            x_test=None,
            scale_required=feature_scaling_enabled,
            scaling_method=feature_scaling_method,
        )
        report(0.18, "特征预处理完成。")
        x_fit_model, y_fit_model, smote_used = apply_smote_if_needed(
            x_fit_ready,
            y_fit,
            use_smote,
            random_state,
        )
        report(0.28, "训练样本预处理完成。")
        # `effective_params` 是真正参与训练的参数副本；
        # 如果自动调优开启，后面会把它替换成最优参数。
        effective_params = dict(algorithm_params)
        tuning_info = {
            "enabled": bool(auto_tune),
            "performed": False,
            "method": "",
            "best_score": None,
            "candidate_count": 0,
            "note": "",
        }

        if auto_tune:
            report(0.32, "开始自动调优。")
            effective_params, tuning_info = self._auto_tune_algorithm(
                algorithm_key=algorithm_key,
                base_params=effective_params,
                x_fit_model=x_fit_model,
                y_fit_model=y_fit_model,
                random_state=random_state,
                tuning_profile=tuning_profile,
                tune_cv=tune_cv,
                progress_callback=lambda fraction, message, busy=False: report(
                    None if busy or fraction is None else 0.32 + 0.38 * fraction,
                    message,
                    busy=busy,
                ),
            )
            report(0.72, "自动调优阶段完成。")
        else:
            report(0.40, "未启用自动调优，直接训练模型。")

        if algorithm_key in TORCH_MODEL_KEYS:
            # 神经网络分支需要显式构造网络并执行多轮训练。
            report(0.78, "正在训练神经网络模型。")
            model = create_torch_model(
                algorithm_key=algorithm_key,
                input_dim=x_fit_model.shape[1],
                num_classes=len(np.unique(y_fit)),
                params=effective_params,
            )
            model, _ = train_torch_model(
                model=model,
                x_values=x_fit_model,
                y_values=y_fit_model,
                params=effective_params,
                random_state=random_state,
                progress_callback=lambda epoch, total_epochs, loss: report(
                    0.78 + 0.20 * (epoch / max(total_epochs, 1)),
                    f"正在训练神经网络模型，第 {epoch}/{total_epochs} 轮，loss={loss:.4f}",
                ),
            )
            report(1.0, "模型训练完成。")
            return model, imputer, scaler, smote_used, effective_params, tuning_info

        # 传统机器学习分支优先按可迭代方式更新进度，无法细分时也保持有限百分比显示。
        report(0.78, "正在准备传统机器学习模型。")
        estimator = self._fit_sklearn_estimator_with_progress(
            algorithm_key=algorithm_key,
            params=effective_params,
            x_fit_model=x_fit_model,
            y_fit_model=y_fit_model,
            random_state=random_state,
            progress_callback=lambda fraction, message: report(0.78 + 0.20 * fraction, message),
        )
        report(1.0, "模型训练完成。")
        return estimator, imputer, scaler, smote_used, effective_params, tuning_info

    def _match_model_features_to_curve(self, model_bundle: dict) -> tuple[List[dict], Dict[str, List[str]]]:
        """
        把模型要求的训练曲线与当前预测曲线做一一匹配，并生成诊断信息。
        """
        diagnostics = self._empty_match_diagnostics()
        if self.curve_df is None:
            return [], diagnostics

        curve_depth = self.curve_depth_combo.currentText()
        curve_candidates = [column for column in self.curve_numeric_columns if column != curve_depth]
        curve_lookup = build_normalized_column_map(curve_candidates)
        feature_keys = list(model_bundle.get("feature_keys", []))
        training_features = list(model_bundle.get("training_features", []))

        specs: List[dict] = []
        for index, key in enumerate(feature_keys):
            train_name = training_features[index] if index < len(training_features) else key
            curve_columns = curve_lookup.get(key, [])
            if len(curve_columns) == 1:
                curve_name = curve_columns[0]
                specs.append(
                    {
                        "key": key,
                        "model": train_name,
                        "curve": curve_name,
                        "display": train_name if train_name == curve_name else f"{train_name} <-> {curve_name}",
                    }
                )
                diagnostics["matched"].append(specs[-1]["display"])
            elif not curve_columns:
                diagnostics["model_only"].append(train_name)
            else:
                diagnostics["ambiguous_model"].append(train_name)
                diagnostics["ambiguous_prediction"].extend(curve_columns)

        model_keys = set(feature_keys)
        for column in curve_candidates:
            if normalize_name(column) not in model_keys:
                diagnostics["prediction_only"].append(column)

        diagnostics["prediction_only"] = sorted(set(diagnostics["prediction_only"]))
        diagnostics["ambiguous_prediction"] = sorted(set(diagnostics["ambiguous_prediction"]))
        return specs, diagnostics

    def _predict_codes_and_probabilities(self, model_bundle: dict, x_values: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """
        使用当前模型进行预测，统一返回类别编码和概率。
        """
        model = self._restore_model_from_bundle(model_bundle)
        if model_bundle.get("model_kind") == "torch":
            predictions, probabilities = predict_torch_model(model, x_values)
            return predictions, probabilities

        predictions = model.predict(x_values)
        probabilities = model.predict_proba(x_values) if hasattr(model, "predict_proba") else None
        return predictions, probabilities

    def _build_prediction_feature_frame(self, matched_specs: Sequence[dict]) -> tuple[pd.DataFrame, List[str]]:
        """
        从预测曲线表中抽取模型所需特征列，并统一成训练时的特征键顺序。
        """
        if self.curve_df is None:
            raise ValueError("当前没有可用的预测曲线数据。")

        curve_feature_columns = [spec["curve"] for spec in matched_specs]
        common_feature_keys = [spec["key"] for spec in matched_specs]
        x_predict = self.curve_df[curve_feature_columns].apply(pd.to_numeric, errors="coerce")
        x_predict = x_predict.replace([np.inf, -np.inf], np.nan)
        x_predict.columns = common_feature_keys
        return x_predict, common_feature_keys

    def _depth_step_for_thin_layer(self, depth_values: Optional[np.ndarray]) -> float:
        """
        估算深度采样步长，用于把单点薄层转换为厚度。
        """
        if depth_values is None or len(depth_values) < 2:
            return 1.0
        diffs = np.abs(np.diff(depth_values.astype(float)))
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        if diffs.size == 0:
            return 1.0
        return float(np.median(diffs))

    def _segment_measure(
        self,
        start: int,
        end: int,
        depth_values: Optional[np.ndarray],
        depth_step: float,
    ) -> float:
        """
        计算一个连续岩相段的厚度或点数，用于判断其是否属于薄层。
        """
        if depth_values is None or len(depth_values) == 0:
            return float(end - start + 1)
        if start == end:
            return float(depth_step)
        segment_depth = depth_values[start : end + 1]
        return float(abs(float(segment_depth[-1]) - float(segment_depth[0])) + depth_step)

    def _collect_label_segments(self, labels: np.ndarray) -> List[tuple[int, int, str]]:
        """
        把连续相同岩相标签切分成若干连续段。
        """
        segments: List[tuple[int, int, str]] = []
        if len(labels) == 0:
            return segments

        start = 0
        current_label = str(labels[0])
        for index in range(1, len(labels)):
            next_label = str(labels[index])
            if next_label != current_label:
                segments.append((start, index - 1, current_label))
                start = index
                current_label = next_label
        segments.append((start, len(labels) - 1, current_label))
        return segments

    def _neighbor_similarity_decision(
        self,
        features: np.ndarray,
        segments: Sequence[tuple[int, int, str]],
        segment_index: int,
    ) -> dict:
        """
        比较薄层与上下相邻层的特征距离，决定归并方向。
        """
        current_start, current_end, _ = segments[segment_index]
        current_vector = features[current_start : current_end + 1].mean(axis=0)

        prev_segment = segments[segment_index - 1] if segment_index > 0 else None
        next_segment = segments[segment_index + 1] if segment_index + 1 < len(segments) else None

        if prev_segment is None and next_segment is None:
            return {
                "target_label": None,
                "top_label": "",
                "bottom_label": "",
                "top_distance": None,
                "bottom_distance": None,
                "reason": "无相邻层，无法归并。",
            }
        if prev_segment is None:
            return {
                "target_label": next_segment[2],
                "top_label": "",
                "bottom_label": next_segment[2],
                "top_distance": None,
                "bottom_distance": None,
                "reason": "仅存在底层，相邻归并到底层。",
            }
        if next_segment is None:
            return {
                "target_label": prev_segment[2],
                "top_label": prev_segment[2],
                "bottom_label": "",
                "top_distance": None,
                "bottom_distance": None,
                "reason": "仅存在顶层，相邻归并到顶层。",
            }
        if prev_segment[2] == next_segment[2]:
            return {
                "target_label": prev_segment[2],
                "top_label": prev_segment[2],
                "bottom_label": next_segment[2],
                "top_distance": 0.0,
                "bottom_distance": 0.0,
                "reason": "顶层与底层类别一致，直接归并。",
            }

        prev_vector = features[prev_segment[0] : prev_segment[1] + 1].mean(axis=0)
        next_vector = features[next_segment[0] : next_segment[1] + 1].mean(axis=0)
        prev_distance = float(np.linalg.norm(current_vector - prev_vector))
        next_distance = float(np.linalg.norm(current_vector - next_vector))
        target_label = prev_segment[2] if prev_distance <= next_distance else next_segment[2]
        reason = "更接近顶层曲线特征。" if prev_distance <= next_distance else "更接近底层曲线特征。"
        return {
            "target_label": target_label,
            "top_label": prev_segment[2],
            "bottom_label": next_segment[2],
            "top_distance": prev_distance,
            "bottom_distance": next_distance,
            "reason": reason,
        }

    def _apply_thin_layer_removal(
        self,
        model_bundle: dict,
        matched_specs: Sequence[dict],
        base_result_df: pd.DataFrame,
    ) -> tuple[pd.Series, int, pd.DataFrame]:
        """
        执行薄层去除后处理，同时生成每一次薄层归并的明细记录。
        """
        threshold = self._current_thin_layer_threshold()
        if threshold <= 0:
            # 阈值为 0 时不做任何后处理，直接返回原始预测结果。
            raw_labels = base_result_df.get("原始预测岩相", pd.Series(index=base_result_df.index, dtype=object))
            return raw_labels.copy(), 0, pd.DataFrame()

        raw_label_series = base_result_df["原始预测岩相"].copy()
        valid_prediction_mask = raw_label_series.notna()
        if not valid_prediction_mask.any():
            return raw_label_series.copy(), 0, pd.DataFrame()

        x_predict, _ = self._build_prediction_feature_frame(matched_specs)
        valid_feature_mask = x_predict.notna().any(axis=1)
        working_mask = valid_prediction_mask & valid_feature_mask
        if not working_mask.any():
            return raw_label_series.copy(), 0, pd.DataFrame()

        valid_features = x_predict.loc[working_mask]
        transformed = model_bundle["imputer"].transform(valid_features)
        if model_bundle.get("scaler") is not None:
            transformed = model_bundle["scaler"].transform(transformed)

        # 如果存在有效深度字段，则按深度排序并按厚度判断薄层；
        # 否则退化为按样本点数判断。
        working_indices = valid_features.index.to_numpy()
        depth_column = self.curve_depth_combo.currentText() or self.sample_depth_combo.currentText()
        depth_values: Optional[np.ndarray] = None
        if depth_column and self.curve_df is not None and depth_column in self.curve_df.columns:
            depth_series = pd.to_numeric(self.curve_df.loc[working_indices, depth_column], errors="coerce")
            if depth_series.notna().all():
                depth_values = depth_series.to_numpy(dtype=float)

        if depth_values is not None:
            order = np.argsort(depth_values, kind="mergesort")
            ordered_depths = depth_values[order]
        else:
            order = np.arange(len(working_indices))
            ordered_depths = None

        ordered_indices = working_indices[order]
        ordered_features = np.asarray(transformed)[order]
        ordered_labels = raw_label_series.loc[ordered_indices].astype(str).to_numpy()
        adjusted_labels = ordered_labels.copy()
        depth_step = self._depth_step_for_thin_layer(ordered_depths)
        detail_records: List[dict] = []

        # 这里采用“循环扫描直到没有新的可归并薄层”为止，
        # 因为一次归并会改变相邻层结构，可能让后续段再次满足薄层条件。
        while True:
            changed = False
            segments = self._collect_label_segments(adjusted_labels)
            for segment_index, (start, end, current_label) in enumerate(segments):
                segment_measure = self._segment_measure(start, end, ordered_depths, depth_step)
                if segment_measure > threshold:
                    continue
                # 对满足薄层阈值的连续段，比较它与顶层、底层的特征距离，
                # 决定应该把它归并到哪一侧。
                decision = self._neighbor_similarity_decision(
                    features=ordered_features,
                    segments=segments,
                    segment_index=segment_index,
                )
                target_label = decision["target_label"]
                if target_label is None or target_label == current_label:
                    continue
                start_depth = float(ordered_depths[start]) if ordered_depths is not None else float(start + 1)
                end_depth = float(ordered_depths[end]) if ordered_depths is not None else float(end + 1)
                detail_records.append(
                    {
                        "原始岩相": current_label,
                        "归并后岩相": target_label,
                        "起始行号": int(ordered_indices[start]) + 1,
                        "结束行号": int(ordered_indices[end]) + 1,
                        "样本点数": int(end - start + 1),
                        "起始深度": start_depth,
                        "结束深度": end_depth,
                        "薄层厚度": float(segment_measure),
                        "顶层岩相": decision["top_label"] or "-",
                        "底层岩相": decision["bottom_label"] or "-",
                        "顶层距离": decision["top_distance"],
                        "底层距离": decision["bottom_distance"],
                        "归并依据": decision["reason"],
                    }
                )
                adjusted_labels[start : end + 1] = target_label
                changed = True
                break
            if not changed:
                break

        adjusted_series = raw_label_series.copy()
        adjusted_series.loc[ordered_indices] = adjusted_labels
        changed_count = int((adjusted_series.loc[working_indices] != raw_label_series.loc[working_indices]).sum())
        detail_df = pd.DataFrame(detail_records)
        if not detail_df.empty:
            for column in ("顶层距离", "底层距离", "薄层厚度", "起始深度", "结束深度"):
                if column in detail_df.columns:
                    detail_df[column] = pd.to_numeric(detail_df[column], errors="coerce")
        return adjusted_series, changed_count, detail_df

    def _apply_prediction_postprocess_and_refresh(self, model_bundle: dict, update_status: bool = False) -> None:
        """
        对原始预测结果应用薄层处理，并刷新表格、图形和摘要。
        """
        if self.base_prediction_df is None:
            raise ValueError("当前没有可处理的预测结果。")

        # `base_prediction_df` 永远保存模型的原始输出；
        # 每次调整薄层阈值时都从这里重新计算，避免重复叠加处理。
        result_df = self.base_prediction_df.copy()
        threshold = self._current_thin_layer_threshold()
        adjusted_labels, changed_count, detail_df = self._apply_thin_layer_removal(
            model_bundle=model_bundle,
            matched_specs=self.last_prediction_specs,
            base_result_df=result_df,
        )
        result_df["预测岩相"] = adjusted_labels
        result_df["薄层调整"] = (
            result_df["原始预测岩相"].notna()
            & result_df["预测岩相"].notna()
            & (result_df["原始预测岩相"].astype(str) != result_df["预测岩相"].astype(str))
        )
        result_df["薄层去除值"] = threshold

        # 重新把结果绑定回界面，保证表格、剖面图、摘要和导出内容完全同步。
        self.prediction_df = result_df
        self.thin_layer_detail_df = detail_df
        self.export_button.setEnabled(True)
        self.thin_layer_detail_button.setEnabled(True)
        self._set_table_dataframe(self.prediction_preview_table, result_df)
        self._draw_prediction_track(result_df)
        self._refresh_summary()
        if update_status:
            if threshold > 0:
                self.statusBar().showMessage(
                    f"已应用薄层去除，阈值={threshold:.2f}，调整样本数={changed_count}"
                )
            else:
                self.statusBar().showMessage("已关闭薄层去除，恢复原始预测结果。")

    def _format_match_diagnostics_message(self, diagnostics: Dict[str, List[str]]) -> str:
        """
        把曲线匹配诊断信息整理成人类可读的提示文本。
        """
        lines: List[str] = []
        if diagnostics["matched"]:
            lines.append(f"匹配成功: {len(diagnostics['matched'])} 条")
        if diagnostics["model_only"]:
            lines.append("模型要求但预测文件缺少: " + ", ".join(diagnostics["model_only"][:12]))
        if diagnostics["prediction_only"]:
            lines.append("预测文件额外曲线: " + ", ".join(diagnostics["prediction_only"][:12]))
        if diagnostics["ambiguous_model"]:
            lines.append("模型曲线存在多重匹配: " + ", ".join(diagnostics["ambiguous_model"][:12]))
        if diagnostics["ambiguous_prediction"]:
            lines.append("预测文件中存在歧义曲线: " + ", ".join(diagnostics["ambiguous_prediction"][:12]))
        return "\n".join(lines)

    def _add_prediction_check_row(
        self,
        rows: List[dict],
        status: str,
        item: str,
        model_curve: str,
        prediction_curve: str,
        ratio_text: str,
        detail: str,
    ) -> None:
        """
        向预测前检查明细表中追加一行诊断记录。
        """
        rows.append(
            {
                "status": status,
                "item": item,
                "model_curve": model_curve or "-",
                "prediction_curve": prediction_curve or "-",
                "ratio": ratio_text or "-",
                "detail": detail,
            }
        )

    def _show_prediction_check_dialog(
        self,
        model_bundle: dict,
        matched_specs: Sequence[dict],
        errors: Sequence[str],
        warnings: Sequence[str],
        detail_rows: Sequence[dict],
    ) -> bool:
        """
        在预测前弹出检查窗口，让用户确认曲线匹配和数据质量情况。
        """
        dialog = QDialog(self)
        dialog.setWindowTitle("预测前检查")
        dialog.resize(920, 560)
        layout = QVBoxLayout(dialog)

        summary_lines = [
            f"模型: {model_bundle.get('model_name', '未知模型')}",
            f"模型要求曲线数: {len(model_bundle.get('training_features', []))}",
            f"成功匹配曲线数: {len(matched_specs)}",
            "模型标准化设置: "
            + format_scaling_text(
                self._bundle_uses_feature_scaling(model_bundle),
                self._bundle_feature_scaling_method(model_bundle),
            ),
            "当前界面标准化设置: "
            + format_scaling_text(self._use_feature_scaling(), self._current_feature_scaling_method()),
        ]
        if errors:
            summary_lines.append(f"检查结果: 未通过，共 {len(errors)} 个错误")
        elif warnings:
            summary_lines.append(f"检查结果: 通过，但有 {len(warnings)} 个提示")
        else:
            summary_lines.append("检查结果: 通过，可以开始预测")

        summary_label = QLabel("\n".join(summary_lines))
        summary_label.setWordWrap(True)
        layout.addWidget(summary_label)

        if errors or warnings:
            detail_text = QTextEdit()
            detail_text.setReadOnly(True)
            message_lines: List[str] = []
            if errors:
                message_lines.extend(["错误："] + [f"- {item}" for item in errors])
            if warnings:
                if message_lines:
                    message_lines.append("")
                message_lines.extend(["提示："] + [f"- {item}" for item in warnings])
            detail_text.setPlainText("\n".join(message_lines))
            detail_text.setMaximumHeight(150)
            layout.addWidget(detail_text)

        table = self._create_table_widget()
        table.setColumnCount(6)
        table.setHorizontalHeaderLabels(["状态", "检查项", "模型曲线", "预测曲线", "有效值比例", "说明"])
        table.setRowCount(len(detail_rows))
        for row_index, row in enumerate(detail_rows):
            table.setItem(row_index, 0, QTableWidgetItem(str(row.get("status", ""))))
            table.setItem(row_index, 1, QTableWidgetItem(str(row.get("item", ""))))
            table.setItem(row_index, 2, QTableWidgetItem(str(row.get("model_curve", ""))))
            table.setItem(row_index, 3, QTableWidgetItem(str(row.get("prediction_curve", ""))))
            table.setItem(row_index, 4, QTableWidgetItem(str(row.get("ratio", ""))))
            table.setItem(row_index, 5, QTableWidgetItem(str(row.get("detail", ""))))
        table.resizeColumnsToContents()
        layout.addWidget(table, 1)

        button_box = QDialogButtonBox()
        if errors:
            close_button = button_box.addButton("关闭", BUTTON_ROLE_REJECT)
            close_button.clicked.connect(dialog.reject)
        else:
            continue_button = button_box.addButton("开始预测", BUTTON_ROLE_ACCEPT)
            cancel_button = button_box.addButton("取消", BUTTON_ROLE_REJECT)
            continue_button.clicked.connect(dialog.accept)
            cancel_button.clicked.connect(dialog.reject)
        layout.addWidget(button_box)

        return dialog_exec(dialog) == DIALOG_ACCEPTED

    def _validate_prediction_inputs(
        self,
        model_bundle: dict,
        matched_specs: Sequence[dict],
        diagnostics: Dict[str, List[str]],
    ) -> tuple[List[str], List[str], List[dict]]:
        """
        系统检查预测曲线是否满足模型要求，并生成错误、警告和明细表。
        """
        errors: List[str] = []
        warnings: List[str] = []
        detail_rows: List[dict] = []

        if self.curve_df is None or self.curve_df.empty:
            errors.append("当前没有可用的预测曲线数据。")
            self._add_prediction_check_row(detail_rows, "错误", "数据检查", "-", "-", "-", "当前没有可用的预测曲线数据。")
            return errors, warnings, detail_rows

        model_scaling_enabled = self._bundle_uses_feature_scaling(model_bundle)
        model_scaling_method = self._bundle_feature_scaling_method(model_bundle)
        current_scaling_enabled = self._use_feature_scaling()
        current_scaling_method = self._current_feature_scaling_method()
        if model_scaling_enabled != current_scaling_enabled:
            errors.append(
                "当前“曲线标准化”设置与模型训练时不一致，请调整后再预测。"
            )
            self._add_prediction_check_row(
                detail_rows,
                "错误",
                "标准化设置",
                "模型训练设置",
                "当前界面设置",
                "-",
                "模型训练时曲线标准化="
                + format_scaling_text(model_scaling_enabled, model_scaling_method)
                + "，当前界面为"
                + format_scaling_text(current_scaling_enabled, current_scaling_method)
                + "。",
            )
        elif model_scaling_enabled and model_scaling_method != current_scaling_method:
            errors.append(
                "当前标准化方式与模型训练时不一致，请调整为相同方式后再预测。"
            )
            self._add_prediction_check_row(
                detail_rows,
                "错误",
                "标准化设置",
                "模型训练设置",
                "当前界面设置",
                "-",
                "模型训练时曲线标准化="
                + format_scaling_text(model_scaling_enabled, model_scaling_method)
                + "，当前界面为"
                + format_scaling_text(current_scaling_enabled, current_scaling_method)
                + "。",
            )
        else:
            self._add_prediction_check_row(
                detail_rows,
                "通过",
                "标准化设置",
                "模型训练设置",
                "当前界面设置",
                "-",
                "模型训练和当前预测均为曲线标准化="
                + format_scaling_text(model_scaling_enabled, model_scaling_method)
                + "。",
            )

        feature_keys = list(model_bundle.get("feature_keys", []))
        training_features = list(model_bundle.get("training_features", []))
        if len(feature_keys) != len(model_bundle.get("training_features", [])):
            errors.append("模型中的训练曲线信息不完整，无法确认预测曲线是否正确。")
            self._add_prediction_check_row(
                detail_rows,
                "错误",
                "模型检查",
                "-",
                "-",
                "-",
                "模型中的 feature_keys 与 training_features 数量不一致。",
            )

        curve_depth = self.curve_depth_combo.currentText()
        curve_candidates = [column for column in self.curve_df.columns if column != curve_depth]
        curve_lookup = build_normalized_column_map(curve_candidates)

        if diagnostics["model_only"] or diagnostics["ambiguous_model"] or diagnostics["ambiguous_prediction"]:
            errors.append("预测曲线与模型要求的训练曲线不能一一对应。")
        if not matched_specs:
            errors.append("没有找到任何可用于预测的匹配曲线。")
        if len(matched_specs) != len(feature_keys):
            errors.append(f"模型要求 {len(feature_keys)} 条曲线，当前仅成功匹配 {len(matched_specs)} 条。")

        for index, key in enumerate(feature_keys):
            train_name = training_features[index] if index < len(training_features) else key
            curve_columns = curve_lookup.get(key, [])
            if not curve_columns:
                self._add_prediction_check_row(
                    detail_rows,
                    "错误",
                    "缺失曲线",
                    train_name,
                    "-",
                    "-",
                    "预测文件中未找到对应曲线。",
                )
            elif len(curve_columns) > 1:
                self._add_prediction_check_row(
                    detail_rows,
                    "错误",
                    "歧义匹配",
                    train_name,
                    ", ".join(curve_columns[:6]),
                    "-",
                    "同一模型曲线在预测文件中匹配到多条候选曲线，无法自动确定。",
                )

        curve_feature_columns = [spec["curve"] for spec in matched_specs]
        missing_columns = [column for column in curve_feature_columns if column not in self.curve_df.columns]
        if missing_columns:
            errors.append("预测文件缺少以下曲线列: " + ", ".join(missing_columns[:12]))
            for column in missing_columns:
                self._add_prediction_check_row(
                    detail_rows,
                    "错误",
                    "缺失列",
                    "-",
                    column,
                    "-",
                    "匹配到的预测曲线列在当前数据表中不存在。",
                )

        numeric_frame = (
            self.curve_df[curve_feature_columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            if curve_feature_columns
            else pd.DataFrame(index=self.curve_df.index)
        )
        for spec in matched_specs:
            curve_name = spec["curve"]
            valid_count = int(numeric_frame[curve_name].notna().sum())
            total_count = len(numeric_frame)
            valid_ratio = valid_count / max(total_count, 1) if total_count else 0.0
            ratio_text = f"{valid_count}/{total_count} ({valid_ratio:.1%})"
            if valid_count <= 0:
                errors.append(f"预测曲线 {curve_name} 没有任何可用数值。")
                self._add_prediction_check_row(
                    detail_rows,
                    "错误",
                    "错误曲线",
                    spec["model"],
                    curve_name,
                    ratio_text,
                    "该曲线全部为非数值或空值，无法参与预测。",
                )
                continue
            if valid_ratio < 0.2:
                warnings.append(f"预测曲线 {curve_name} 的有效数值比例仅为 {valid_ratio:.1%}。")
                self._add_prediction_check_row(
                    detail_rows,
                    "警告",
                    "错误曲线",
                    spec["model"],
                    curve_name,
                    ratio_text,
                    "有效数值比例过低，预测结果可能不稳定。",
                )
            else:
                self._add_prediction_check_row(
                    detail_rows,
                    "通过",
                    "曲线检查",
                    spec["model"],
                    curve_name,
                    ratio_text,
                    "曲线可用于预测。",
                )

        valid_rows = int(numeric_frame.notna().any(axis=1).sum())
        if valid_rows <= 0:
            errors.append("所有预测样本在所需曲线上都为空值，无法执行预测。")
            self._add_prediction_check_row(
                detail_rows,
                "错误",
                "样本检查",
                "-",
                "-",
                "0",
                "所有预测样本在所需曲线上都为空值。",
            )
        elif valid_rows < 3:
            warnings.append(f"仅有 {valid_rows} 行预测样本包含有效曲线值，结果稳定性可能较差。")
            self._add_prediction_check_row(
                detail_rows,
                "警告",
                "样本检查",
                "-",
                "-",
                f"{valid_rows}/{len(self.curve_df)}",
                "有效预测样本行数偏少，结果稳定性可能较差。",
            )
        else:
            self._add_prediction_check_row(
                detail_rows,
                "通过",
                "样本检查",
                "-",
                "-",
                f"{valid_rows}/{len(self.curve_df)}",
                "有效预测样本行数满足要求。",
            )

        depth_column = self.curve_depth_combo.currentText()
        if depth_column and depth_column not in self.curve_df.columns:
            warnings.append(f"当前选择的深度字段 {depth_column} 不在预测文件中，预测剖面将无法按深度显示。")
            self._add_prediction_check_row(
                detail_rows,
                "警告",
                "深度字段",
                depth_column,
                "-",
                "-",
                "当前选择的深度字段不在预测文件中，剖面将按样本序号显示。",
            )
        elif depth_column:
            self._add_prediction_check_row(
                detail_rows,
                "通过",
                "深度字段",
                depth_column,
                depth_column,
                "-",
                "深度字段可用于绘制预测剖面。",
            )

        for column in diagnostics["prediction_only"]:
            self._add_prediction_check_row(
                detail_rows,
                "提示",
                "额外曲线",
                "-",
                column,
                "-",
                "该曲线不会参与本次预测。",
            )

        if not detail_rows:
            self._add_prediction_check_row(detail_rows, "提示", "检查结果", "-", "-", "-", "当前没有可展示的检查明细。")

        return errors, warnings, detail_rows

    def save_model(self) -> None:
        """
        把当前训练好的模型保存到磁盘。
        """
        if self.trained_model_bundle is None:
            QMessageBox.information(self, "没有模型", "请先训练模型后再保存。")
            return

        model_bundle, validation_errors = self._validate_and_prepare_model_bundle(self.trained_model_bundle)
        if model_bundle is None:
            QMessageBox.critical(self, "模型无效", "\n".join(validation_errors))
            return
        self.trained_model_bundle = model_bundle

        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存模型",
            str(self._suggest_model_save_path()),
            MODEL_FILE_FILTER,
        )
        if not path:
            return

        requested_path = Path(path)
        suffix = requested_path.suffix.lower() if requested_path.suffix.lower() in {".lithmodel", ".pkl"} else ".lithmodel"
        output_path = self._build_model_save_path(
            requested_path.parent if str(requested_path.parent) else self._default_model_output_dir(),
            suffix,
            custom_stem=requested_path.stem,
        )
        temp_path = output_path.with_name(output_path.name + ".tmp")

        try:
            with temp_path.open("wb") as file_obj:
                pickle.dump(model_bundle, file_obj)
            temp_path.replace(output_path)
        except Exception as exc:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            QMessageBox.critical(self, "保存失败", str(exc))
            return

        self.statusBar().showMessage(f"模型已保存: {output_path.name}")
        QMessageBox.information(self, "保存成功", f"模型已保存到:\n{output_path}")

    def predict_with_saved_model(self) -> None:
        """
        选择已保存模型并对当前预测曲线执行预测。
        """
        if self.curve_df is None:
            QMessageBox.warning(self, "缺少预测曲线", "请先选择预测曲线测井数据。")
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择已保存模型",
            "",
            MODEL_FILE_FILTER,
        )
        if not path:
            return

        try:
            with Path(path).open("rb") as file_obj:
                raw_bundle = pickle.load(file_obj)
        except Exception as exc:
            QMessageBox.critical(self, "加载模型失败", str(exc))
            return

        model_bundle, validation_errors = self._validate_and_prepare_model_bundle(raw_bundle)
        if model_bundle is None:
            QMessageBox.critical(self, "模型无效", "\n".join(validation_errors))
            return

        try:
            self._restore_model_from_bundle(model_bundle)
        except Exception as exc:
            QMessageBox.critical(self, "模型无效", f"模型结构无法恢复，可能已损坏或版本不兼容：\n{exc}")
            return

        specs, diagnostics = self._match_model_features_to_curve(model_bundle)
        self.loaded_model_bundle = model_bundle
        self.loaded_model_path = path
        self.match_diagnostics = diagnostics
        self._update_model_info_edit()
        self._refresh_summary()

        # 在真正预测前先做一次完整检查，确保曲线能一一匹配、数据有效，
        # 同时给用户一个人工确认的机会。
        errors, warnings, detail_rows = self._validate_prediction_inputs(model_bundle, specs, diagnostics)
        if not self._show_prediction_check_dialog(model_bundle, specs, errors, warnings, detail_rows):
            return
        if errors:
            return

        try:
            self._predict_curve_file(model_bundle, specs)
        except Exception as exc:
            QMessageBox.critical(self, "预测失败", str(exc))
            return
        self.tabs.setCurrentIndex(2)
        self.statusBar().showMessage(f"已加载模型并完成预测: {Path(path).name}")
    def run_classification(self) -> None:
        """
        收集训练请求并启动后台线程，避免长时间训练阻塞界面。
        """
        request = self._collect_training_request()
        if request is None:
            return
        self._start_training_worker(request)

    def _predict_curve_file(self, model_bundle: dict, matched_specs: Sequence[dict]) -> None:
        """
        对当前预测曲线表执行分类预测，并把结果写回到结果表中。
        """
        if self.curve_df is None:
            return

        curve_df = self.curve_df.copy()
        label_encoder = model_bundle["label_encoder"]
        # 先按模型要求抽取预测特征，并保留原始数据表用于结果回填。
        x_predict, _ = self._build_prediction_feature_frame(matched_specs)
        valid_mask = x_predict.notna().any(axis=1)

        result_df = curve_df.copy()
        result_df["预测岩相"] = pd.NA
        result_df["预测置信度"] = np.nan
        result_df["原始预测岩相"] = pd.NA

        if not valid_mask.any():
            raise ValueError("当前预测文件在所需曲线上没有任何有效数值，无法生成分类结果。")

        # 只有存在至少一个有效特征值的样本才会进入模型预测，纯空值行保留为空。
        valid_features = x_predict.loc[valid_mask]
        valid_ready = model_bundle["imputer"].transform(valid_features)
        if model_bundle.get("scaler") is not None:
            valid_ready = model_bundle["scaler"].transform(valid_ready)
        predicted_codes, probabilities = self._predict_codes_and_probabilities(model_bundle, valid_ready)
        predicted_labels = label_encoder.inverse_transform(predicted_codes)
        result_df.loc[valid_mask, "预测岩相"] = predicted_labels
        result_df.loc[valid_mask, "原始预测岩相"] = predicted_labels

        if probabilities is not None:
            result_df.loc[valid_mask, "预测置信度"] = probabilities.max(axis=1)

        # 保存原始预测结果，再进入薄层去除等后处理步骤。
        self.base_prediction_df = result_df.copy()
        self.last_prediction_specs = [dict(spec) for spec in matched_specs]
        self._apply_prediction_postprocess_and_refresh(model_bundle, update_status=False)

    def _draw_confusion_matrix(self, matrix: np.ndarray, labels: Sequence[str], accuracy: float) -> None:
        """
        把分类评估的混淆矩阵绘制到图形区域。
        """
        self.evaluation_canvas.figure.clear()
        axes = self.evaluation_canvas.figure.add_subplot(111)
        image = axes.imshow(matrix, cmap="Blues")
        self.evaluation_canvas.figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)

        axes.set_xticks(np.arange(len(labels)))
        axes.set_yticks(np.arange(len(labels)))
        axes.set_xticklabels(labels, rotation=30, ha="right")
        axes.set_yticklabels(labels)
        axes.set_xlabel("预测类别")
        axes.set_ylabel("真实类别")
        axes.set_title(f"混淆矩阵  Accuracy={accuracy:.3f}")

        threshold = matrix.max() / 2 if matrix.size else 0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                color = "white" if matrix[row, column] > threshold else "black"
                axes.text(column, row, str(matrix[row, column]), ha="center", va="center", color=color)

        self.evaluation_canvas.figure.tight_layout()
        self.evaluation_canvas.draw_idle()
    def _draw_prediction_track(self, dataframe: pd.DataFrame) -> None:
        """
        根据预测岩相结果绘制纵向岩相剖面图。
        """
        prediction_column = "预测岩相"
        if prediction_column not in dataframe.columns or dataframe[prediction_column].dropna().empty:
            self.prediction_canvas.draw_message("没有可显示的分类结果。")
            return

        plot_df = dataframe.loc[dataframe[prediction_column].notna(), :].copy()
        depth_column = self.curve_depth_combo.currentText() or self.sample_depth_combo.currentText()

        if depth_column and depth_column in plot_df.columns:
            plot_df[depth_column] = pd.to_numeric(plot_df[depth_column], errors="coerce")
            plot_df = plot_df.dropna(subset=[depth_column]).sort_values(depth_column)
            depth_values = plot_df[depth_column].to_numpy()
            y_label = depth_column
            extent = [0, 1, float(depth_values.max()), float(depth_values.min())]
        else:
            depth_values = np.arange(len(plot_df))
            y_label = "样本序号"
            extent = [0, 1, float(len(plot_df)), 0.0]

        if plot_df.empty:
            self.prediction_canvas.draw_message("预测结果中没有有效深度数据。")
            return

        classes = sorted(plot_df[prediction_column].astype(str).unique())
        class_to_code = {label: index for index, label in enumerate(classes)}
        codes = plot_df[prediction_column].astype(str).map(class_to_code).to_numpy(dtype=float)
        image_data = codes.reshape(-1, 1)

        self.prediction_canvas.figure.clear()
        axes = self.prediction_canvas.figure.add_subplot(111)
        cmap = plt.get_cmap("tab20", max(len(classes), 1))
        axes.imshow(image_data, aspect="auto", cmap=cmap, extent=extent, interpolation="nearest")
        axes.set_xticks([])
        axes.set_ylabel(y_label)
        thin_layer_threshold = self._current_thin_layer_threshold()
        if thin_layer_threshold > 0:
            axes.set_title(f"岩相预测剖面（薄层去除 {thin_layer_threshold:.2f}）")
        else:
            axes.set_title("岩相预测剖面")

        legend_handles = [Patch(color=cmap(index), label=label) for label, index in class_to_code.items()]
        axes.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        self.prediction_canvas.figure.tight_layout(rect=[0, 0, 0.82, 1])
        self.prediction_canvas.draw_idle()

    def export_predictions(self) -> None:
        """
        导出预测结果表。
        """
        if self.prediction_df is None or self.prediction_df.empty:
            QMessageBox.information(self, "没有结果", "当前没有可导出的分类结果。")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出分类结果",
            "岩相分类结果.csv",
            "CSV 文件 (*.csv);;Excel 文件 (*.xlsx)",
        )
        if not path:
            return

        try:
            output_path = Path(path)
            if output_path.suffix.lower() == ".xlsx":
                self.prediction_df.to_excel(output_path, index=False)
            else:
                if output_path.suffix.lower() != ".csv":
                    output_path = output_path.with_suffix(".csv")
                self.prediction_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return

        self.statusBar().showMessage(f"分类结果已导出: {output_path.name}")
        QMessageBox.information(self, "导出成功", f"分类结果已保存到:\n{output_path}")

    def export_thin_layer_details(self) -> None:
        """
        导出薄层归并明细表。
        """
        if self.thin_layer_detail_df is None or self.thin_layer_detail_df.empty:
            QMessageBox.information(self, "没有明细", "当前没有可导出的薄层归并记录。")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出薄层归并明细",
            "薄层归并明细.xlsx",
            "Excel 文件 (*.xlsx);;CSV 文件 (*.csv)",
        )
        if not path:
            return

        try:
            output_path = Path(path)
            if output_path.suffix.lower() == ".csv":
                self.thin_layer_detail_df.to_csv(output_path, index=False, encoding="utf-8-sig")
            else:
                if output_path.suffix.lower() != ".xlsx":
                    output_path = output_path.with_suffix(".xlsx")
                self.thin_layer_detail_df.to_excel(output_path, index=False)
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return

        self.statusBar().showMessage(f"薄层归并明细已导出: {output_path.name}")
        QMessageBox.information(self, "导出成功", f"薄层归并明细已保存到:\n{output_path}")

    def show_thin_layer_details(self) -> None:
        """
        弹出薄层归并明细窗口，供用户检查每一次薄层调整依据。
        """
        if self.prediction_df is None:
            QMessageBox.information(self, "没有结果", "请先完成预测后再查看薄层归并明细。")
            return

        threshold = self._current_thin_layer_threshold()
        adjusted_count = 0
        if "薄层调整" in self.prediction_df.columns:
            adjusted_count = int(
                pd.to_numeric(self.prediction_df["薄层调整"], errors="coerce").fillna(0).astype(int).sum()
            )

        dialog = QDialog(self)
        dialog.setWindowTitle("薄层归并明细")
        dialog.resize(980, 600)
        layout = QVBoxLayout(dialog)

        summary_lines = [
            f"薄层去除值: {threshold:.2f}",
            f"调整样本数: {adjusted_count}",
            f"归并记录数: {0 if self.thin_layer_detail_df is None else len(self.thin_layer_detail_df)}",
        ]
        if threshold <= 0:
            summary_lines.append("当前薄层去除值为 0，未启用薄层归并。")
        elif self.thin_layer_detail_df is None or self.thin_layer_detail_df.empty:
            summary_lines.append("当前阈值下没有识别到需要归并的薄层。")
        summary_label = QLabel("\n".join(summary_lines))
        summary_label.setWordWrap(True)
        layout.addWidget(summary_label)

        if self.thin_layer_detail_df is not None and not self.thin_layer_detail_df.empty:
            detail_table = self._create_table_widget()
            self._set_table_dataframe(detail_table, self.thin_layer_detail_df)
            layout.addWidget(detail_table, 1)
        else:
            empty_text = QTextEdit()
            empty_text.setReadOnly(True)
            empty_text.setPlainText("当前没有可显示的薄层归并明细。")
            layout.addWidget(empty_text, 1)

        button_box = QDialogButtonBox(BUTTONBOX_CLOSE)
        export_button = button_box.addButton("导出明细", BUTTON_ROLE_ACTION)
        export_button.setEnabled(self.thin_layer_detail_df is not None and not self.thin_layer_detail_df.empty)
        export_button.clicked.connect(self.export_thin_layer_details)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)

        dialog_exec(dialog)

    def _reset_training_views(self) -> None:
        """
        清空训练评估区并恢复默认提示。
        """
        self._reset_training_progress()
        self.report_text.clear()
        self.evaluation_canvas.draw_message("选择训练样本并完成训练后，这里会显示分类报告和混淆矩阵。")

    def _reset_prediction_views(self) -> None:
        """
        清空预测结果区并恢复默认提示。
        """
        self._set_table_dataframe(self.prediction_preview_table, None)
        self.prediction_canvas.draw_message("选择预测曲线并载入模型后，这里会显示岩相预测剖面。")

    def _reset_result_views(self) -> None:
        """
        同时重置训练和预测两个结果区域。
        """
        self._reset_training_views()
        self._reset_prediction_views()


def main() -> None:
    """
    程序启动入口，创建界面并进入事件循环。
    """
    app = QApplication(sys.argv)
    window = LithologyBayesWindow()
    window.show()
    sys.exit(app_exec(app))


if __name__ == "__main__":
    main()
