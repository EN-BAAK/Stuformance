from src.config import EXPERIMENT_NAME, RUN_NAME
from src.data_loader import load_dataset, split_features_target
from src.utils import create_directories, print_title
from src.eda import dataset_report, plot_target_distribution
from src.preprocessing import split_data, build_preprocessor, build_pipeline
from src.model import get_models
from src.evaluation import evaluate_model
from src.visualization import plot_linear_coefficients
from src.mlfow_logger import (start_mlflow,log_params,log_metrics,log_artifacts,log_model,end_mlflow)

def main():
    create_directories()
    start_mlflow(EXPERIMENT_NAME, RUN_NAME)

    print_title("STARTING ML PIPELINE")
    df = load_dataset()

    print_title("DATA LOADED")

    X, y = split_features_target(df)
    print_title("EDA START")

    report_path = dataset_report(df)
    fig1 = plot_target_distribution(df)

    print_title("EDA COMPLETED")
    print_title("PREPROCESSING")

    X_train, X_test, y_train, y_test = split_data(X, y)

    preprocessor = build_preprocessor(X_train)
    print_title("MODEL TRAINING (MULTI-MODEL)")

    models = get_models()

    best_model = None
    best_name = None
    best_metrics = None
    best_score = -float("inf")

    for name, model in models.items():

        print(f"\nTraining model: {name}")

        pipeline = build_pipeline(model, preprocessor)

        pipeline.fit(X_train, y_train)

        metrics, _ = evaluate_model(
            pipeline,
            X_test,
            y_test
        )

        print(f"{name} metrics:", metrics)

        if metrics["R2"] > best_score:
            best_score = metrics["R2"]
            best_model = pipeline
            best_name = name
            best_metrics = metrics

    print_title("BEST MODEL SELECTED")

    print("Best Model:", best_name)
    print("Best Metrics:", best_metrics)
    print_title("VISUALIZATION")

    _, _ = evaluate_model(
        best_model,
        X_test,
        y_test
    )

    fig8 = None

    try:
        feature_names = best_model.named_steps[
            "preprocessor"
        ].get_feature_names_out()

        fig8 = plot_linear_coefficients(
            best_model,
            feature_names
        )

    except Exception as e:
        print("Visualization skipped:", e)
    print_title("MLFLOW LOGGING")

    log_params({
        "test_size": 0.2,
        "experiment_type": "multi-model",
        "best_model": best_name
    })

    log_metrics(best_metrics)

    artifacts = [
        report_path,
        fig1
    ]

    if fig8:
        artifacts.append(fig8)

    log_artifacts(artifacts)

    log_model(best_model)

    end_mlflow()

    print_title("PIPELINE COMPLETED SUCCESSFULLY")

if __name__ == "__main__":
    main()