from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


TARGET_CANDIDATES = {
    "target",
    "output",
    "heartdisease",
    "heart_disease",
    "heart disease",
    "condition",
    "disease",
    "cardio",
    "cardiovascular",
    "presence",
    "diagnosis",
}

IDENTIFIER_CANDIDATES = {
    "id",
    "patientid",
    "recordid",
    "rowid",
    "index",
}

MODEL_ORDER = [
    "Logistic Regression",
    "Support Vector Machine",
    "K-Nearest Neighbor",
    "Decision Tree",
    "Random Forest",
]


class AppValidationError(Exception):
    """Raised for user-correctable dataset, training, or prediction errors."""


def load_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise AppValidationError("Dataset file was not found.")

    try:
        df = _read_csv_with_detected_separator(csv_path)
    except Exception as exc:
        raise AppValidationError(f"Could not read CSV file: {exc}") from exc

    if df.empty:
        raise AppValidationError("The uploaded CSV is empty.")

    if len(df.columns) < 2:
        raise AppValidationError("The dataset needs at least one feature column and one target column.")

    df = df.replace(r"^\s*$", np.nan, regex=True)
    return df


def detect_target_column(df: pd.DataFrame) -> str | None:
    normalized_columns = {_normalize_name(column): column for column in df.columns}
    for candidate in TARGET_CANDIDATES:
        normalized_candidate = _normalize_name(candidate)
        if normalized_candidate in normalized_columns:
            return normalized_columns[normalized_candidate]
    return None


def build_dataset_profile(df: pd.DataFrame, selected_target: str | None = None) -> dict[str, Any]:
    numeric_columns = list(df.select_dtypes(include=[np.number]).columns)
    categorical_columns = [column for column in df.columns if column not in numeric_columns]
    missing_counts = df.isna().sum().sort_values(ascending=False)
    preview_html = df.head(8).to_html(
        classes="data-table preview-table",
        index=False,
        border=0,
        escape=True,
    )

    target_distribution = []
    if selected_target in df.columns:
        target_distribution = [
            {"label": str(label), "count": int(count)}
            for label, count in df[selected_target].astype(str).value_counts(dropna=False).items()
        ]

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "missing_counts": [
            {"column": column, "missing": int(count)}
            for column, count in missing_counts.items()
        ],
        "target_distribution": target_distribution,
        "detected_target": detect_target_column(df),
        "preview_html": preview_html,
    }


def train_models(
    csv_path: Path,
    target_column: str,
    artifact_dir: Path,
    model_path: Path,
    schema_path: Path,
    metrics_path: Path,
    generated_dir: Path,
) -> dict[str, Any]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)

    df = load_csv(csv_path)
    if target_column not in df.columns:
        raise AppValidationError("The selected target column does not exist in the dataset.")

    df = df.dropna(subset=[target_column]).copy()
    if df.empty:
        raise AppValidationError("All target values are missing. Choose a valid target column.")

    X = df.drop(columns=[target_column])
    identifier_columns = _detect_identifier_columns(X)
    if identifier_columns:
        X = X.drop(columns=identifier_columns)

    if X.empty:
        raise AppValidationError("The target column cannot be the only column in the dataset.")

    y_raw = df[target_column].astype(str)
    if y_raw.nunique() < 2:
        raise AppValidationError("The target column must contain at least two classes.")

    if y_raw.nunique() > max(50, len(df) // 2):
        raise AppValidationError("The selected target has too many unique values for classification.")

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y_raw)
    class_labels = [str(label) for label in target_encoder.classes_]

    numeric_features = list(X.select_dtypes(include=[np.number]).columns)
    categorical_features = [column for column in X.columns if column not in numeric_features]

    X_train, X_test, y_train, y_test = _split_dataset(X, y)
    if len(np.unique(y_train)) < 2:
        raise AppValidationError("Training data contains only one target class after splitting.")

    models = _build_models(train_size=len(X_train))
    fitted_models: dict[str, Pipeline] = {}
    model_metrics = []

    for model_name in MODEL_ORDER:
        estimator = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(numeric_features, categorical_features)),
                ("classifier", models[model_name]),
            ]
        )
        try:
            estimator.fit(X_train, y_train)
            y_pred = estimator.predict(X_test)
        except Exception as exc:
            raise AppValidationError(f"{model_name} failed during training: {exc}") from exc

        labels = list(range(len(class_labels)))
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        report = classification_report(
            y_test,
            y_pred,
            labels=labels,
            target_names=class_labels,
            output_dict=True,
            zero_division=0,
        )

        fitted_models[model_name] = estimator
        model_metrics.append(
            {
                "name": model_name,
                "accuracy": _round_metric(accuracy_score(y_test, y_pred)),
                "precision": _round_metric(
                    precision_score(y_test, y_pred, average="weighted", zero_division=0)
                ),
                "recall": _round_metric(
                    recall_score(y_test, y_pred, average="weighted", zero_division=0)
                ),
                "f1_score": _round_metric(
                    f1_score(y_test, y_pred, average="weighted", zero_division=0)
                ),
                "confusion_matrix": cm.tolist(),
                "classification_report": _json_ready(report),
            }
        )

    best_model = max(model_metrics, key=lambda item: (item["f1_score"], item["accuracy"]))
    best_estimator = fitted_models[best_model["name"]]
    schema = _build_prediction_schema(df, X, target_column, class_labels, best_model)

    plot_paths = _create_plots(
        df=df,
        target_column=target_column,
        generated_dir=generated_dir,
        model_metrics=model_metrics,
        best_model=best_model,
        class_labels=class_labels,
    )

    metrics = {
        "dataset": {
            "file_name": csv_path.name,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "feature_count": int(X.shape[1]),
            "target_column": target_column,
            "dropped_features": identifier_columns,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "target_classes": class_labels,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "models": model_metrics,
        "best_model": best_model,
        "plots": plot_paths,
    }

    joblib.dump(
        {
            "pipeline": best_estimator,
            "target_encoder": target_encoder,
            "schema": schema,
            "best_model": best_model,
        },
        model_path,
    )
    write_json_file(schema_path, schema)
    write_json_file(metrics_path, metrics)
    return metrics


def predict_from_payload(payload: dict[str, str], model_path: Path) -> dict[str, Any]:
    if not model_path.exists():
        raise AppValidationError("No trained model was found.")

    bundle = joblib.load(model_path)
    pipeline: Pipeline = bundle["pipeline"]
    target_encoder: LabelEncoder = bundle["target_encoder"]
    schema = bundle["schema"]

    row = {}
    for feature in schema["features"]:
        name = feature["name"]
        raw_value = payload.get(name)
        if raw_value is None or str(raw_value).strip() == "":
            row[name] = np.nan
        elif feature["kind"] == "numeric":
            try:
                row[name] = float(raw_value)
            except ValueError as exc:
                raise AppValidationError(f"'{name}' must be a number.") from exc
        else:
            row[name] = str(raw_value)

    X = pd.DataFrame([row], columns=[feature["name"] for feature in schema["features"]])
    encoded_prediction = pipeline.predict(X)
    predicted_label = target_encoder.inverse_transform(encoded_prediction)[0]

    probabilities = None
    confidence = None
    if hasattr(pipeline, "predict_proba"):
        probability_values = pipeline.predict_proba(X)[0]
        probabilities = {
            str(label): _round_metric(probability_values[index])
            for index, label in enumerate(target_encoder.classes_)
        }
        confidence = _round_metric(float(np.max(probability_values)))

    return {
        "prediction": str(predicted_label),
        "confidence": confidence,
        "probabilities": probabilities,
        "best_model": bundle["best_model"]["name"],
    }


def load_json_file(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")


def _read_csv_with_detected_separator(csv_path: Path) -> pd.DataFrame:
    sample = csv_path.read_text(encoding="utf-8-sig", errors="ignore")[:8192]
    separators: list[str | None] = []

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        separators.append(dialect.delimiter)
    except csv.Error:
        separators.append(None)

    separators.extend([None, ",", ";", "\t", "|"])

    seen = set()
    last_df = None
    for separator in separators:
        key = separator or "auto"
        if key in seen:
            continue
        seen.add(key)

        read_kwargs: dict[str, Any] = {}
        if separator is None:
            read_kwargs = {"sep": None, "engine": "python"}
        else:
            read_kwargs = {"sep": separator}

        try:
            df = pd.read_csv(csv_path, **read_kwargs)
        except Exception:
            continue

        last_df = df
        if len(df.columns) > 1:
            return df

    if last_df is not None:
        return last_df

    return pd.read_csv(csv_path)


def _build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_features:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )

    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_models(train_size: int) -> dict[str, Any]:
    neighbor_count = max(1, min(5, train_size))
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Support Vector Machine": LinearSVC(
            class_weight="balanced",
            dual="auto",
            max_iter=10000,
            random_state=42,
        ),
        "K-Nearest Neighbor": KNeighborsClassifier(n_neighbors=neighbor_count),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        ),
    }


def _split_dataset(X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    row_count = len(X)
    if row_count < 5:
        raise AppValidationError("At least five rows are needed to train and test the models.")

    class_counts = pd.Series(y).value_counts()
    class_count = int(class_counts.shape[0])
    test_count = max(1, math.ceil(row_count * 0.2))
    test_count = min(test_count, row_count - 2)

    can_stratify = bool(class_counts.min() >= 2)
    stratify = None
    if can_stratify:
        test_count = max(test_count, class_count)
        if row_count - test_count >= class_count:
            stratify = y

    return train_test_split(
        X,
        y,
        test_size=test_count,
        random_state=42,
        stratify=stratify,
    )


def _detect_identifier_columns(X: pd.DataFrame) -> list[str]:
    return [
        column
        for column in X.columns
        if _normalize_name(column) in IDENTIFIER_CANDIDATES
    ]


def _build_prediction_schema(
    df: pd.DataFrame,
    X: pd.DataFrame,
    target_column: str,
    class_labels: list[str],
    best_model: dict[str, Any],
) -> dict[str, Any]:
    features = []
    for column in X.columns:
        series = X[column]
        if pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            features.append(
                {
                    "name": column,
                    "kind": "numeric",
                    "default": _clean_value(non_null.median()) if not non_null.empty else "",
                    "min": _clean_value(non_null.min()) if not non_null.empty else None,
                    "max": _clean_value(non_null.max()) if not non_null.empty else None,
                }
            )
        else:
            options = [
                str(value)
                for value in series.dropna().astype(str).drop_duplicates().sort_values().head(100).tolist()
            ]
            features.append(
                {
                    "name": column,
                    "kind": "categorical",
                    "options": options,
                    "default": options[0] if options else "",
                }
            )

    return {
        "target_column": target_column,
        "target_classes": class_labels,
        "best_model": best_model["name"],
        "features": features,
        "dataset_rows": int(df.shape[0]),
    }


def _create_plots(
    df: pd.DataFrame,
    target_column: str,
    generated_dir: Path,
    model_metrics: list[dict[str, Any]],
    best_model: dict[str, Any],
    class_labels: list[str],
) -> dict[str, str]:
    return {
        "target_distribution": _plot_target_distribution(df, target_column, generated_dir),
        "missing_values": _plot_missing_values(df, generated_dir),
        "correlation": _plot_correlation(df, generated_dir),
        "model_comparison": _plot_model_comparison(model_metrics, generated_dir),
        "confusion_matrix": _plot_confusion_matrix(best_model, class_labels, generated_dir),
    }


def _plot_target_distribution(df: pd.DataFrame, target_column: str, generated_dir: Path) -> str:
    counts = df[target_column].astype(str).value_counts().head(25)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(x=counts.index, y=counts.values, ax=ax, color="#267365")
    ax.set_title("Target Distribution")
    ax.set_xlabel(target_column)
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=30)
    return _save_plot(fig, generated_dir / "target_distribution.png")


def _plot_missing_values(df: pd.DataFrame, generated_dir: Path) -> str:
    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0].head(25)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if missing.empty:
        ax.text(0.5, 0.5, "No missing values found", ha="center", va="center", fontsize=13)
        ax.set_axis_off()
    else:
        sns.barplot(x=missing.values, y=missing.index, ax=ax, color="#d96c4a")
        ax.set_title("Missing Values")
        ax.set_xlabel("Missing Count")
        ax.set_ylabel("Column")
    return _save_plot(fig, generated_dir / "missing_values.png")


def _plot_correlation(df: pd.DataFrame, generated_dir: Path) -> str:
    numeric_df = df.select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(9, 7))
    if numeric_df.shape[1] < 2:
        ax.text(
            0.5,
            0.5,
            "At least two numeric columns are needed for correlation",
            ha="center",
            va="center",
            fontsize=12,
        )
        ax.set_axis_off()
    else:
        corr = numeric_df.corr(numeric_only=True)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, linewidths=0.5, ax=ax)
        ax.set_title("Numeric Feature Correlation")
    return _save_plot(fig, generated_dir / "correlation_heatmap.png")


def _plot_model_comparison(model_metrics: list[dict[str, Any]], generated_dir: Path) -> str:
    metrics_df = pd.DataFrame(model_metrics).set_index("name")
    plot_columns = ["accuracy", "precision", "recall", "f1_score"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    metrics_df[plot_columns].plot(kind="bar", ax=ax, color=["#267365", "#2f6f9f", "#d96c4a", "#8a5fbf"])
    ax.set_title("Model Metrics Comparison")
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(["Accuracy", "Precision", "Recall", "F1 Score"], loc="lower right")
    ax.tick_params(axis="x", rotation=20)
    return _save_plot(fig, generated_dir / "model_comparison.png")


def _plot_confusion_matrix(best_model: dict[str, Any], class_labels: list[str], generated_dir: Path) -> str:
    matrix = np.array(best_model["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="crest",
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=ax,
    )
    ax.set_title(f"Best Model Confusion Matrix: {best_model['name']}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    return _save_plot(fig, generated_dir / "confusion_matrix.png")


def _save_plot(fig: plt.Figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return f"generated/{path.name}"


def _normalize_name(value: str) -> str:
    return "".join(character for character in str(value).lower() if character.isalnum())


def _round_metric(value: Any) -> float:
    return round(float(value), 4)


def _clean_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    return _clean_value(value)
