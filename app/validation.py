"""Advertencias para el log y mensajes de error en español.

La API **no rechaza** valores raros ni valida la coherencia entre columnas:
solo deja advertencias en ``logs/api.log`` y responde igual. La coherencia
le corresponde a la web app.
"""

from collections.abc import Sequence
from typing import Any

MENSAJES_ERROR = {
    "missing": "Falta la columna obligatoria '{col}'",
    "int_parsing": "La columna '{col}' debe ser un número entero; "
    "se recibió {valor!r}",
    "int_from_float": "La columna '{col}' debe ser un número entero; "
    "se recibió {valor!r}",
    "float_parsing": "La columna '{col}' debe ser numérica; "
    "se recibió {valor!r}",
    "int_type": "La columna '{col}' debe ser un número entero; "
    "se recibió {valor!r}",
    "float_type": "La columna '{col}' debe ser numérica; "
    "se recibió {valor!r}",
    "string_type": "La columna '{col}' debe ser texto; se recibió {valor!r}",
    "model_attributes_type": "Cada fila debe ser un objeto JSON",
    "dict_type": "Cada fila debe ser un objeto JSON",
    "model_type": "Cada fila debe ser un objeto JSON",
    "list_type": "El cuerpo debe ser un arreglo JSON de filas",
    "too_short": "El lote está vacío: envía de 1 a 1,000 filas",
    "too_long": "El lote tiene más de 1,000 filas",
    "json_invalid": "El cuerpo no es un JSON válido",
}


def traducir_error(error: dict[str, Any]) -> str:
    """Convierte un error de Pydantic en un mensaje claro en español.

    Args:
        error: Elemento de ``ValidationError.errors()``.

    Returns:
        Mensaje en español que indica la columna y la causa.
    """
    loc = [str(p) for p in error.get("loc", ()) if p not in ("body",)]
    col = loc[-1] if loc else "cuerpo"
    plantilla = MENSAJES_ERROR.get(error.get("type", ""))
    if plantilla is None:
        return f"Error en '{col}': {error.get('msg', 'valor inválido')}"
    return plantilla.format(col=col, valor=error.get("input"))


def traducir_errores(errores: Sequence[dict[str, Any]]) -> str:
    """Une varios errores de Pydantic en un solo texto en español.

    Args:
        errores: Lista devuelta por ``ValidationError.errors()``.

    Returns:
        Mensajes separados por ``"; "``.
    """
    return "; ".join(traducir_error(e) for e in errores)


class Validador:
    """Genera advertencias a partir de ``model_metadata.json``."""

    def __init__(self, metadata: dict[str, Any]) -> None:
        """Prepara conjuntos y rangos para revisar cada fila rápido.

        Args:
            metadata: Metadatos del modelo exportados en la Fase A.
        """
        self.columnas: dict[str, Any] = metadata["columnas"]
        self.ids_vistos = {
            col: set(ids) for col, ids in metadata["ids_vistos"].items()
        }
        self.categorias = {
            col: set(info["valores_validos"])
            for col, info in self.columnas.items()
            if "valores_validos" in info
        }
        rango = metadata["rango_esperado_prediccion_cruda"]
        self.pred_min = float(rango["min"])
        self.pred_max = float(rango["max"])

    def revisar_fila(self, fila: dict[str, Any]) -> list[str]:
        """Devuelve las advertencias de una fila (no la rechaza).

        Args:
            fila: Fila validada por el esquema, como diccionario.

        Returns:
            Lista de advertencias en español (vacía si no hay).
        """
        avisos: list[str] = []
        for col, ids in self.ids_vistos.items():
            valor = fila.get(col)
            if valor is not None and valor not in ids:
                avisos.append(
                    f"{col}={valor} no se vio en el entrenamiento"
                )
        for col, info in self.columnas.items():
            valor = fila.get(col)
            if valor is None:
                if info["imputada_si_null"]:
                    avisos.append(f"'{col}' llegó en null y será imputada")
                else:
                    avisos.append(
                        f"'{col}' llegó en null y no se imputa; el modelo "
                        "la tratará como valor faltante"
                    )
            elif col in self.categorias:
                if str(valor) not in self.categorias[col]:
                    avisos.append(
                        f"{col}='{valor}' es una categoría no vista en el "
                        "entrenamiento"
                    )
            elif "rango" in info and col not in self.ids_vistos:
                rango = info["rango"]
                if not rango["min"] <= float(valor) <= rango["max"]:
                    avisos.append(
                        f"{col}={valor} fuera del rango observado "
                        f"[{rango['min']}, {rango['max']}]"
                    )
        return avisos

    def revisar_prediccion(self, valor: float) -> list[str]:
        """Advierte si la predicción cruda sale del rango esperado.

        Args:
            valor: Predicción antes del recorte a [0, 20].

        Returns:
            Lista con la advertencia, o vacía.
        """
        if self.pred_min <= valor <= self.pred_max:
            return []
        return [
            f"Predicción cruda {valor:.4f} fuera del rango esperado "
            f"[{self.pred_min:g}, {self.pred_max:g}]; se recorta"
        ]
