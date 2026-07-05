import matplotlib.pyplot as plt
from src.config import FIGURES_DIR, FIGURE_DPI

def plot_linear_coefficients(model, feature_names):
    try:
        coefficients = model.named_steps["model"].coef_

        plt.figure(figsize=(10, 6))

        plt.bar(feature_names, coefficients)

        plt.xticks(rotation=90)

        plt.title("Feature Coefficients")

        filepath = FIGURES_DIR / "coefficients.png"

        plt.savefig(filepath, dpi=FIGURE_DPI, bbox_inches="tight")

        plt.close()

        return filepath

    except Exception as e:
        print("Could not plot coefficients:", e)
        return None