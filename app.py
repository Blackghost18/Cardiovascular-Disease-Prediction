from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from ml_service import (
    AppValidationError,
    build_dataset_profile,
    detect_target_column,
    load_csv,
    load_json_file,
    predict_from_payload,
    train_models,
)


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
GENERATED_DIR = BASE_DIR / "static" / "generated"
STATE_PATH = ARTIFACT_DIR / "state.json"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
SCHEMA_PATH = ARTIFACT_DIR / "prediction_schema.json"
MODEL_PATH = MODEL_DIR / "best_model.joblib"

ALLOWED_EXTENSIONS = {".csv"}


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "cardio-ml-development-key"
    ensure_directories()

    @app.get("/")
    def index():
        state = read_state()
        dataset_context = None

        if state.get("dataset_path"):
            try:
                df = load_csv(Path(state["dataset_path"]))
                selected_target = state.get("target_column") or detect_target_column(df)
                dataset_context = build_dataset_profile(df, selected_target)
                dataset_context["selected_target"] = selected_target
                dataset_context["filename"] = Path(state["dataset_path"]).name
            except AppValidationError as exc:
                flash(str(exc), "error")
                state.pop("dataset_path", None)
                state.pop("target_column", None)
                write_state(state)

        return render_template("index.html", dataset=dataset_context)

    @app.post("/upload")
    def upload_dataset():
        uploaded_file = request.files.get("dataset")
        if not uploaded_file or uploaded_file.filename == "":
            flash("Choose a CSV file before uploading.", "error")
            return redirect(url_for("index"))

        file_name = secure_filename(uploaded_file.filename)
        suffix = Path(file_name).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            flash("Only CSV files are supported.", "error")
            return redirect(url_for("index"))

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        destination = UPLOAD_DIR / f"{timestamp}_{file_name}"
        uploaded_file.save(destination)

        try:
            df = load_csv(destination)
            target_column = detect_target_column(df)
            write_state(
                {
                    "dataset_path": str(destination),
                    "target_column": target_column,
                    "uploaded_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
            if target_column:
                flash(f"Dataset uploaded. Target column detected as '{target_column}'.", "success")
            else:
                flash("Dataset uploaded. Select the target column to train models.", "success")
        except AppValidationError as exc:
            destination.unlink(missing_ok=True)
            flash(str(exc), "error")

        return redirect(url_for("index"))

    @app.post("/train")
    def train():
        state = read_state()
        dataset_path = state.get("dataset_path")
        target_column = request.form.get("target_column")

        if not dataset_path:
            flash("Upload a dataset before training.", "error")
            return redirect(url_for("index"))

        if not target_column:
            flash("Select the target column before training.", "error")
            return redirect(url_for("index"))

        try:
            result = train_models(
                csv_path=Path(dataset_path),
                target_column=target_column,
                artifact_dir=ARTIFACT_DIR,
                model_path=MODEL_PATH,
                schema_path=SCHEMA_PATH,
                metrics_path=METRICS_PATH,
                generated_dir=GENERATED_DIR,
            )
            state.update(
                {
                    "target_column": target_column,
                    "last_trained_at": datetime.now().isoformat(timespec="seconds"),
                    "best_model": result["best_model"]["name"],
                }
            )
            write_state(state)
            flash("Training complete. The best model has been saved.", "success")
            return redirect(url_for("dashboard"))
        except AppValidationError as exc:
            flash(str(exc), "error")
            return redirect(url_for("index"))

    @app.get("/dashboard")
    def dashboard():
        if not METRICS_PATH.exists():
            flash("Train models before opening the dashboard.", "error")
            return redirect(url_for("index"))

        metrics = load_json_file(METRICS_PATH)
        state = read_state()
        return render_template(
            "dashboard.html",
            metrics=metrics,
            state=state,
            cache_buster=state.get("last_trained_at", ""),
        )

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        if not MODEL_PATH.exists() or not SCHEMA_PATH.exists():
            flash("Train models before making predictions.", "error")
            return redirect(url_for("index"))

        schema = load_json_file(SCHEMA_PATH)
        result = None
        submitted_values = {}

        if request.method == "POST":
            submitted_values = request.form.to_dict()
            try:
                result = predict_from_payload(submitted_values, MODEL_PATH)
                flash("Prediction generated.", "success")
            except AppValidationError as exc:
                flash(str(exc), "error")

        return render_template(
            "predict.html",
            schema=schema,
            result=result,
            submitted_values=submitted_values,
        )

    @app.post("/reset")
    def reset():
        write_state({})
        flash("Current dataset selection cleared.", "success")
        return redirect(url_for("index"))

    @app.get("/api/metrics")
    def api_metrics():
        if not METRICS_PATH.exists():
            return {"error": "No metrics found. Train models first."}, 404
        return load_json_file(METRICS_PATH)

    return app


def ensure_directories() -> None:
    for directory in (UPLOAD_DIR, ARTIFACT_DIR, MODEL_DIR, GENERATED_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def read_state() -> dict:
    if not STATE_PATH.exists():
        return {}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def write_state(state: dict) -> None:
    ensure_directories()
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
