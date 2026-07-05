from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

FIGURES_DIR = OUTPUT_DIR / "figures"
REPORTS_DIR = OUTPUT_DIR / "reports"
MODELS_DIR = OUTPUT_DIR / "models"

DATASET_PATH = DATA_DIR / "StudentsPerformance.csv"

TARGET_COLUMN = "math score"

TEST_SIZE = 0.20

RANDOM_STATE = 42

EXPERIMENT_NAME = "Student Performance Prediction"

RUN_NAME = "LinearRegression_V1"

GRID_PARAMETERS = {
    "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 200.0],
    "model__fit_intercept": [True, False],
    "model__solver": ["auto", "svd", "cholesky", "lsqr"],
    "model__tol": [1e-3, 1e-4, 1e-5]
}

MODEL_NAME = "best_model"

FIGURE_DPI = 300
FIGURE_SIZE = (8, 6)