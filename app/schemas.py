"""Modelos Pydantic de entrada y salida de la API.

Cada columna obligatoria se declara **sin valor por defecto** pero acepta
``null``: si falta la llave, Pydantic responde 422; si llega ``null``, el
pipeline la imputa. Las columnas adicionales se ignoran.
"""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

EJEMPLO_PATH = Path(__file__).resolve().parents[1] / "ejemplos"
# FastAPI elimina los valores null de los ejemplos al publicar la
# documentación; por eso Swagger usa una fila real sin nulos (tienda 31 ×
# Grand Theft Auto V para PS3). Los ejemplos con null están en ejemplos/.
EJEMPLO_FILA = json.loads(
    (EJEMPLO_PATH / "ejemplo_swagger.json").read_text(encoding="utf-8")
)


class FilaEntrada(BaseModel):
    """Una fila tienda-producto con las columnas que espera el pipeline."""

    model_config = ConfigDict(
        extra="ignore", json_schema_extra={"example": EJEMPLO_FILA}
    )

    # --- Identificadores ---
    item_id: int | None = Field(
        ..., description="ID del producto (identificación y log)"
    )
    shop_id: int | None = Field(..., description="ID de la tienda")
    item_category_id: int | None = Field(
        ..., description="ID de la categoría del producto"
    )

    # --- Lags del par tienda-producto ---
    item_cnt_month_lag_1: float | None = Field(
        ..., description="Ventas del par 1 mes antes"
    )
    item_cnt_month_lag_2: float | None = Field(
        ..., description="Ventas del par 2 meses antes"
    )
    item_cnt_month_lag_3: float | None = Field(
        ..., description="Ventas del par 3 meses antes"
    )
    item_cnt_month_lag_6: float | None = Field(
        ..., description="Ventas del par 6 meses antes"
    )
    item_cnt_month_lag_12: float | None = Field(
        ..., description="Ventas del par 12 meses antes"
    )

    # --- Lags de medias (target encoding temporal) ---
    item_mean_cnt_lag_1: float | None = Field(
        ..., description="Venta media del producto, mes anterior"
    )
    item_mean_cnt_lag_2: float | None = Field(
        ..., description="Venta media del producto, 2 meses antes"
    )
    item_mean_cnt_lag_3: float | None = Field(
        ..., description="Venta media del producto, 3 meses antes"
    )
    shop_mean_cnt_lag_1: float | None = Field(
        ..., description="Venta media de la tienda, mes anterior"
    )
    cat_mean_cnt_lag_1: float | None = Field(
        ..., description="Venta media de la categoría, mes anterior"
    )
    shop_cat_mean_cnt_lag_1: float | None = Field(
        ..., description="Venta media tienda × categoría, mes anterior"
    )
    city_mean_cnt_lag_1: float | None = Field(
        ..., description="Venta media de la ciudad, mes anterior"
    )

    # --- Precio ---
    item_avg_price_lag_1: float | None = Field(
        ..., description="Precio medio del producto el mes anterior"
    )
    delta_price: float | None = Field(
        ..., description="Cambio relativo del precio vs. su histórico"
    )

    # --- Calendario ---
    date_block_num: int | None = Field(
        ..., description="Mes consecutivo (34 = noviembre 2015)"
    )
    month: int | None = Field(..., description="Mes del año (1-12)")
    year: int | None = Field(..., description="Año")
    is_december: int | None = Field(
        ..., description="1 si el mes es diciembre"
    )
    days_in_month: int | None = Field(..., description="Días del mes")
    n_weekend_days: int | None = Field(
        ..., description="Sábados y domingos del mes"
    )

    # --- Ciclo de vida ---
    item_age: int | None = Field(
        ..., description="Meses desde la primera venta del producto"
    )
    pair_age: int | None = Field(
        ..., description="Meses desde la primera venta del par"
    )
    is_new_item: int | None = Field(
        ..., description="1 si el producto no tiene ventas previas"
    )
    months_since_last_sale: float | None = Field(
        ..., description="Meses desde la última venta del par"
    )

    # --- Atributos categóricos ---
    cat_group: str | None = Field(
        ..., description="Grupo de categoría (Cine, Juegos, …)"
    )
    shop_type: str | None = Field(
        ..., description="Tipo de local (ТЦ, ТРЦ, Online, …)"
    )
    city: str | None = Field(..., description="Ciudad de la tienda")
    subcategory: str | None = Field(
        ..., description="Subcategoría del producto (PS3, DVD, …)"
    )


class PrediccionRespuesta(BaseModel):
    """Respuesta de ``/predict_one_row``."""

    uuid: str = Field(..., description="Identificador único de la solicitud")
    item_cnt_month: float = Field(
        ..., description="Unidades estimadas del mes, en [0, 20]"
    )
    timestamp: str = Field(..., description="Fecha y hora YYYY-MM-DD HH:MM:SS")


class PrediccionLote(BaseModel):
    """Resultado de una fila de ``/predict_multiple_rows``."""

    uuid: str = Field(..., description="Identificador único de la fila")
    item_cnt_month: float | None = Field(
        ..., description="Unidades estimadas, o null si la fila falló"
    )
    timestamp: str = Field(..., description="Mismo valor para todo el lote")
    error: str | None = Field(
        ..., description="Motivo del fallo, o null si se predijo"
    )


class ErrorRespuesta(BaseModel):
    """Cuerpo de las respuestas de error (422, 500 y 503)."""

    detail: str = Field(
        ...,
        description="Causa del error en español",
        examples=["Falta la columna obligatoria 'shop_id'"],
    )


class Salud(BaseModel):
    """Respuesta de ``/health``."""

    status: str = Field(..., description="'ok' o 'error'")
    model_loaded: bool = Field(..., description="¿Se cargó el modelo?")
    model: str | None = Field(..., description="Tipo de modelo cargado")
    detail: str | None = Field(None, description="Error al cargar el modelo")
