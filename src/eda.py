import matplotlib.pyplot as plt
import pandas as pd
from src.config import TARGET_COLUMN
from src.config import FIGURE_DPI
from src.config import FIGURE_SIZE
from src.config import FIGURES_DIR
from src.utils import save_text_report

def dataset_report(df: pd.DataFrame):
    report = []

    report.append("=" * 60)
    report.append("DATASET REPORT")
    report.append("=" * 60)

    report.append(f"\nRows : {df.shape[0]}")
    report.append(f"Columns : {df.shape[1]}")

    report.append("\nColumns")
    report.append("-" * 60)

    for col in df.columns:
        report.append(col)

    report.append("\nData Types")
    report.append("-" * 60)
    report.append(str(df.dtypes))

    report.append("\nMissing Values")
    report.append("-" * 60)
    report.append(str(df.isnull().sum()))

    report.append("\nDuplicated Rows")
    report.append("-" * 60)
    report.append(str(df.duplicated().sum()))

    report.append("\nStatistical Summary")
    report.append("-" * 60)
    report.append(str(df.describe(include="all")))

    report.append("\nUnique Values")
    report.append("-" * 60)

    for col in df.columns:
        report.append(f"{col}: {df[col].nunique()}")

    report.append("\nTarget Column")
    report.append("-" * 60)
    report.append(TARGET_COLUMN)

    report_text = "\n".join(report)

    print(report_text)

    filepath = save_text_report(
        report_text,
        "dataset_report.txt"
    )

    return filepath

def plot_target_distribution(df):
    plt.figure(figsize=FIGURE_SIZE)

    df[TARGET_COLUMN].hist(
        bins=20
    )

    plt.title("Target Distribution")

    plt.xlabel(TARGET_COLUMN)

    plt.ylabel("Frequency")

    filepath = FIGURES_DIR / "target_distribution.png"

    plt.savefig(
        filepath,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    plt.close()

    return filepath