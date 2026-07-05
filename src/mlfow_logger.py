import mlflow

def start_mlflow(experiment_name, run_name):
    mlflow.set_experiment(experiment_name)

    mlflow.start_run(run_name=run_name)

def log_params(params: dict):
    for key, value in params.items():
        mlflow.log_param(key, value)

def log_metrics(metrics: dict):
    for key, value in metrics.items():
        mlflow.log_metric(key, value)

def log_artifact(file_path):
    mlflow.log_artifact(str(file_path))

def log_artifacts(file_paths):
    for path in file_paths:
        mlflow.log_artifact(str(path))

def log_model(model, name="model"):
    mlflow.sklearn.log_model(model, name)

def end_mlflow():
    mlflow.end_run()