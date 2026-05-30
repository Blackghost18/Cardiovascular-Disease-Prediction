from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml_service import detect_target_column, load_json_file, predict_from_payload, train_models


def test_training_creates_metrics_schema_model_and_prediction(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "age": [45, 54, 63, 37, 71, 58, 49, 66, 52, 43, 60, 39],
            "cholesterol": [220, 245, 280, 180, 300, 260, 210, 275, None, 190, 265, 205],
            "chest_pain": ["typical", "asymptomatic", "asymptomatic", "non-anginal", "typical", "asymptomatic", "non-anginal", "typical", "asymptomatic", "typical", "non-anginal", "typical"],
            "max_hr": [150, 132, 120, 172, 118, 140, 160, 124, 138, 169, 130, 176],
            "target": [0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0],
        }
    )
    csv_path = tmp_path / "heart.csv"
    df.to_csv(csv_path, index=False)

    result = train_models(
        csv_path=csv_path,
        target_column="target",
        artifact_dir=tmp_path / "artifacts",
        model_path=tmp_path / "artifacts" / "models" / "best_model.joblib",
        schema_path=tmp_path / "artifacts" / "prediction_schema.json",
        metrics_path=tmp_path / "artifacts" / "metrics.json",
        generated_dir=tmp_path / "static" / "generated",
    )

    assert result["best_model"]["name"] in {
        "Logistic Regression",
        "Support Vector Machine",
        "K-Nearest Neighbor",
        "Decision Tree",
        "Random Forest",
    }
    assert len(result["models"]) == 5
    assert all("accuracy" in model for model in result["models"])
    assert all((tmp_path / "static" / path).exists() for path in result["plots"].values())

    schema = load_json_file(tmp_path / "artifacts" / "prediction_schema.json")
    payload = {feature["name"]: str(feature.get("default", "")) for feature in schema["features"]}
    prediction = predict_from_payload(payload, tmp_path / "artifacts" / "models" / "best_model.joblib")
    assert prediction["prediction"] in {"0", "1"}


def test_detect_target_column_supports_common_names() -> None:
    df = pd.DataFrame({"age": [1, 2], "HeartDisease": [0, 1]})
    assert detect_target_column(df) == "HeartDisease"


def test_training_accepts_semicolon_cardio_csv_and_drops_id(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "id": list(range(12)),
            "age": [18393, 20228, 18857, 17623, 17474, 21914, 22113, 22584, 17668, 19834, 18265, 20501],
            "gender": [2, 1, 1, 2, 1, 1, 2, 1, 1, 2, 1, 2],
            "height": [168, 156, 165, 169, 156, 151, 170, 160, 164, 178, 162, 172],
            "weight": [62.0, 85.0, 64.0, 82.0, 56.0, 67.0, 95.0, 70.0, 68.0, 91.0, 74.0, 88.0],
            "ap_hi": [110, 140, 130, 150, 100, 120, 160, 130, 115, 155, 125, 145],
            "ap_lo": [80, 90, 70, 100, 60, 80, 95, 85, 75, 95, 80, 90],
            "cholesterol": [1, 3, 3, 1, 1, 2, 3, 2, 1, 3, 2, 3],
            "gluc": [1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 2],
            "smoke": [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1],
            "alco": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            "active": [1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1],
            "cardio": [0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1],
        }
    )
    csv_path = tmp_path / "cardio_train.csv"
    df.to_csv(csv_path, index=False, sep=";")

    result = train_models(
        csv_path=csv_path,
        target_column="cardio",
        artifact_dir=tmp_path / "artifacts",
        model_path=tmp_path / "artifacts" / "models" / "best_model.joblib",
        schema_path=tmp_path / "artifacts" / "prediction_schema.json",
        metrics_path=tmp_path / "artifacts" / "metrics.json",
        generated_dir=tmp_path / "static" / "generated",
    )

    assert result["dataset"]["target_column"] == "cardio"
    assert result["dataset"]["dropped_features"] == ["id"]
    assert "id" not in result["dataset"]["numeric_features"]
