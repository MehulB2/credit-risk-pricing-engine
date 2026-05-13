import os
import sys
import joblib
from pathlib import Path
from loguru import logger


def setup_logger(level: str = "INFO") -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
        level=level,
        colorize=True,
    )


def ensure_output_dir(path: str = "outputs") -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_model(model: object, path: str) -> None:
    ensure_output_dir(os.path.dirname(path) or "outputs")
    joblib.dump(model, path)
    logger.info(f"Model saved → {path}")


def load_model(path: str) -> object:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No model found at '{path}'. Run `python -m src.model_training` first."
        )
    model = joblib.load(path)
    logger.info(f"Model loaded ← {path}")
    return model
