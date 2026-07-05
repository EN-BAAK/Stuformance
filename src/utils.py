from pathlib import Path
from src.config import OUTPUT_DIR
from src.config import FIGURES_DIR
from src.config import REPORTS_DIR
from src.config import MODELS_DIR

def create_directories():
    directories = [
        OUTPUT_DIR,
        FIGURES_DIR,
        REPORTS_DIR,
        MODELS_DIR
    ]

    for directory in directories:
        Path(directory).mkdir(
            parents=True,
            exist_ok=True
        )

def print_title(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

def save_text_report(text, filename):
    filepath = REPORTS_DIR / filename
    with open(filepath, "w", encoding="utf-8") as file:
        file.write(text)

    return filepath