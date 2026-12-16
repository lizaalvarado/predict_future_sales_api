"""Carga del pipeline completo y cálculo de predicciones."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "full_pipeline.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
CLIP_MIN, CLIP_MAX = 0.0, 20.0


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    """Carga el pipeline completo (preprocesamiento + LightGBM).

    Args:
        path: Ruta del archivo ``.pkl``.

    Returns:
        Pipeline de scikit-learn listo para predecir.
    """
    return joblib.load(path)


def load_metadata(path: Path = METADATA_PATH) -> dict[str, Any]:
    """Lee ``model_metadata.json`` (contrato de columnas, IDs y rangos).

    Args:
        path: Ruta del archivo JSON.

    Returns:
        Diccionario con los metadatos del modelo.
    """
    with open(path, encoding="utf-8") as archivo:
        return json.load(archivo)


def build_frame(
    rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> pd.DataFrame:
    """Arma el DataFrame de entrada con las columnas y tipos del pipeline.

    Las columnas numéricas se convierten a ``float`` (``None`` pasa a
    ``NaN``, que el pipeline imputa) y las categóricas a texto.

    Args:
        rows: Filas ya validadas, como diccionarios.
        metadata: Metadatos del modelo.

    Returns:
        DataFrame con las columnas en el orden que espera el pipeline.
    """
    columnas = metadata["columnas"]
    modelo = [c for c, info in columnas.items() if info["usada_por_el_modelo"]]
    frame = pd.DataFrame(rows).reindex(columns=modelo)
    for col in modelo:
        if columnas[col]["tipo"] == "categórica":
            frame[col] = frame[col].astype(object).where(
                frame[col].notna(), np.nan
            )
        else:
            frame[col] = pd.to_numeric(frame[col]).astype(float)
    return frame


def predict_raw(pipeline: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    """Calcula la predicción cruda (sin recortar) de cada fila.

    Args:
        pipeline: Pipeline completo cargado.
        frame: Entrada construida con :func:`build_frame`.

    Returns:
        Arreglo con una predicción por fila.
    """
    return np.asarray(pipeline.predict(frame), dtype=float)


def finalize(value: float) -> float:
    """Recorta la predicción a [0, 20] y la redondea a 2 decimales.

    Args:
        value: Predicción cruda del modelo.

    Returns:
        Unidades estimadas para el mes.
    """
    return round(float(np.clip(value, CLIP_MIN, CLIP_MAX)), 2)
