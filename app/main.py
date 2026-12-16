"""API de predicción de ventas mensuales por par tienda-producto.

Levantar con::

    uvicorn app.main:app --reload    # http://127.0.0.1:8000/docs
"""

import json
import math
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app import model as modelo
from app.logging_config import get_logger
from app.schemas import (
    ErrorRespuesta,
    FilaEntrada,
    PrediccionLote,
    PrediccionRespuesta,
    Salud,
)
from app.validation import Validador, traducir_errores

MAX_FILAS = 1000
EJEMPLOS_DIR = Path(__file__).resolve().parents[1] / "ejemplos"
NOTA_EJEMPLO = (
    "Respuesta real obtenida con el ejemplo de entrada; el `uuid` y la "
    "fecha cambian en cada solicitud."
)
logger = get_logger()


def _ejemplo(nombre: str) -> Any:  # noqa: ANN401 - JSON arbitrario
    """Lee un archivo JSON de la carpeta ``ejemplos/``.

    Args:
        nombre: Nombre del archivo.

    Returns:
        Contenido del JSON (objeto o arreglo).
    """
    return json.loads((EJEMPLOS_DIR / nombre).read_text(encoding="utf-8"))

def _error_doc(descripcion: str, ejemplo: str) -> dict[str, Any]:
    """Arma la documentación de una respuesta de error para Swagger.

    Args:
        descripcion: Cuándo ocurre el error.
        ejemplo: Valor de ejemplo del campo ``detail``.

    Returns:
        Entrada para el parámetro ``responses`` de FastAPI.
    """
    return {
        "model": ErrorRespuesta,
        "description": descripcion,
        "content": {"application/json": {"example": {"detail": ejemplo}}},
    }


# Respuestas de error que se documentan en Swagger (/docs)
ERRORES_PREDICCION: dict[int | str, dict[str, Any]] = {
    422: _error_doc(
        "Datos rechazados: falta una columna obligatoria, una columna "
        "numérica trae texto o el lote no es válido",
        "Falta la columna obligatoria 'shop_id'",
    ),
    500: _error_doc(
        "El modelo generó un valor no numérico o infinito",
        "El modelo generó un valor no numérico",
    ),
    503: _error_doc(
        "El modelo no se pudo cargar al iniciar la API",
        "El modelo no está cargado; revisa /health y el log",
    ),
}


def _ahora() -> str:
    """Devuelve la fecha y hora actual en formato ``YYYY-MM-DD HH:MM:SS``.

    Returns:
        Texto con la fecha y hora.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _avisar(avisos: list[str], id_solicitud: str) -> None:
    """Escribe cada advertencia en el log con el uuid de la solicitud.

    Args:
        avisos: Advertencias generadas por el validador.
        id_solicitud: uuid de la fila o solicitud.
    """
    for aviso in avisos:
        logger.warning(aviso, extra={"uuid": id_solicitud})


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Carga el pipeline y sus metadatos una sola vez al iniciar la API.

    Si la carga falla, se registra el error y ``/health`` lo reporta; los
    endpoints de predicción responden 503.

    Args:
        app: Aplicación de FastAPI.

    Yields:
        Control a la aplicación mientras está activa.
    """
    app.state.pipeline = None
    app.state.metadata = None
    app.state.validador = None
    app.state.error_carga = None
    try:
        app.state.metadata = modelo.load_metadata()
        app.state.pipeline = modelo.load_model()
        app.state.validador = Validador(app.state.metadata)
        logger.info(
            "Modelo cargado: %s (versión %s)",
            type(app.state.pipeline.named_steps["model"]).__name__,
            app.state.metadata["version_modelo"],
        )
    except Exception as exc:  # noqa: BLE001 - se reporta en /health
        app.state.error_carga = f"{type(exc).__name__}: {exc}"
        logger.error("No se pudo cargar el modelo: %s", app.state.error_carga)
    yield


app = FastAPI(
    title="API de predicción · Predict Future Sales",
    description=(
        "Predice las unidades vendidas en el mes (`item_cnt_month`) de un "
        "par tienda-producto con el pipeline LightGBM del Proyecto #2. "
        "Las predicciones se recortan a [0, 20].\n\n"
        "**Documentación completa** (instalación, tabla de columnas de "
        "entrada, ejemplos de `curl`, errores y registro): "
        "[README del repositorio]"
        "(https://github.com/lizaalvarado/predict_future_sales_api"
        "#readme)"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def error_validacion(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Responde 422 con la causa del error en español.

    Args:
        request: Solicitud recibida.
        exc: Error de validación de FastAPI/Pydantic.

    Returns:
        Respuesta 422 con ``detail`` en español.
    """
    detalle = traducir_errores(exc.errors())
    logger.warning(
        "Solicitud rechazada (422) en %s: %s", request.url.path, detalle
    )
    return JSONResponse(status_code=422, content={"detail": detalle})


def _requiere_modelo(request: Request) -> None:
    """Lanza 503 si el modelo no está cargado.

    Args:
        request: Solicitud recibida.

    Raises:
        HTTPException: 503 si el pipeline no se cargó al iniciar.
    """
    if request.app.state.pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo no está cargado; revisa /health y el log",
        )


@app.get(
    "/health",
    response_model=Salud,
    tags=["Estado"],
    summary="Estado de la API",
    description="Indica si la API está activa y si el modelo se cargó "
    "correctamente al iniciar.",
)
def health(request: Request) -> Salud:
    """Indica si la API está activa y si el modelo se cargó.

    Args:
        request: Solicitud recibida.

    Returns:
        Estado de la API y del modelo.
    """
    pipeline = request.app.state.pipeline
    if pipeline is None:
        return Salud(
            status="error",
            model_loaded=False,
            model=None,
            detail=request.app.state.error_carga,
        )
    nombre = type(pipeline.named_steps["model"]).__name__
    return Salud(status="ok", model_loaded=True, model=nombre)


@app.post(
    "/predict_one_row",
    response_model=PrediccionRespuesta,
    tags=["Predicción"],
    summary="Predice un par tienda-producto",
    description="Recibe un objeto JSON plano con las 31 columnas "
    "obligatorias (aceptan `null`; las columnas extra se ignoran) y "
    "devuelve las unidades estimadas del mes, recortadas a [0, 20].",
    responses=ERRORES_PREDICCION,
)
def predict_one_row(fila: FilaEntrada, request: Request) -> dict[str, Any]:
    """Predice las ventas mensuales de un par tienda-producto.

    Args:
        fila: Columnas del pipeline (obligatorias; aceptan ``null``).
        request: Solicitud recibida.

    Returns:
        ``uuid``, ``item_cnt_month`` y ``timestamp``.

    Raises:
        HTTPException: 503 sin modelo; 500 si la predicción no es numérica.
    """
    _requiere_modelo(request)
    estado = request.app.state
    id_solicitud = str(uuid.uuid4())
    timestamp = _ahora()
    datos = fila.model_dump()
    _avisar(estado.validador.revisar_fila(datos), id_solicitud)

    frame = modelo.build_frame([datos], estado.metadata)
    cruda = float(modelo.predict_raw(estado.pipeline, frame)[0])
    if not math.isfinite(cruda):
        logger.error(
            "Predicción no numérica: %s", cruda, extra={"uuid": id_solicitud}
        )
        raise HTTPException(
            status_code=500, detail="El modelo generó un valor no numérico"
        )
    _avisar(estado.validador.revisar_prediccion(cruda), id_solicitud)
    prediccion = modelo.finalize(cruda)
    logger.info(
        "predict_one_row | shop_id=%s item_id=%s | item_cnt_month=%s",
        datos["shop_id"],
        datos["item_id"],
        prediccion,
        extra={"uuid": id_solicitud},
    )
    return {
        "uuid": id_solicitud,
        "item_cnt_month": prediccion,
        "timestamp": timestamp,
    }


@app.post(
    "/predict_multiple_rows",
    response_model=list[PrediccionLote],
    tags=["Predicción"],
    summary="Predice de 1 a 1,000 pares tienda-producto",
    description="Recibe un arreglo JSON (sin llave contenedora) de 1 a "
    "1,000 filas. Devuelve un resultado por fila, en el mismo orden y con "
    "el mismo `timestamp`. Una fila inválida trae `item_cnt_month: null` "
    "y su `error`, sin detener el lote.",
    responses=ERRORES_PREDICCION,
)
def predict_multiple_rows(
    filas: Annotated[
        list[Any],
        Body(
            min_length=1,
            max_length=MAX_FILAS,
            examples=[_ejemplo("lote_swagger.json")],
        ),
    ],
    request: Request,
) -> list[dict[str, Any]]:
    """Predice las ventas mensuales de 1 a 1,000 pares tienda-producto.

    Cada fila se valida por separado: una fila inválida devuelve su
    ``error`` y ``item_cnt_month: null`` sin detener el lote. Las filas
    válidas se predicen en un solo llamado al modelo.

    Args:
        filas: Arreglo JSON (sin llave contenedora) de 1 a 1,000 objetos.
        request: Solicitud recibida.

    Returns:
        Un resultado por fila, en el mismo orden y con el mismo timestamp.
    """
    _requiere_modelo(request)
    estado = request.app.state
    timestamp = _ahora()
    resultados: list[dict[str, Any]] = []
    validas: list[tuple[int, dict[str, Any]]] = []

    for posicion, fila in enumerate(filas):
        id_fila = str(uuid.uuid4())
        resultados.append(
            {
                "uuid": id_fila,
                "item_cnt_month": None,
                "timestamp": timestamp,
                "error": None,
            }
        )
        try:
            datos = FilaEntrada.model_validate(fila).model_dump()
        except ValidationError as exc:
            mensaje = traducir_errores(exc.errors())
            resultados[posicion]["error"] = mensaje
            logger.warning(
                "Fila %s rechazada: %s", posicion + 1, mensaje,
                extra={"uuid": id_fila},
            )
            continue
        _avisar(estado.validador.revisar_fila(datos), id_fila)
        validas.append((posicion, datos))

    if validas:
        frame = modelo.build_frame([d for _, d in validas], estado.metadata)
        crudas = modelo.predict_raw(estado.pipeline, frame)
        for (posicion, datos), cruda in zip(validas, crudas, strict=True):
            resultado = resultados[posicion]
            if not math.isfinite(cruda):
                resultado["error"] = "El modelo generó un valor no numérico"
                logger.error(
                    "Predicción no numérica: %s", cruda,
                    extra={"uuid": resultado["uuid"]},
                )
                continue
            _avisar(
                estado.validador.revisar_prediccion(float(cruda)),
                resultado["uuid"],
            )
            resultado["item_cnt_month"] = modelo.finalize(cruda)
            logger.info(
                "predict_multiple_rows | fila %s | shop_id=%s item_id=%s | "
                "item_cnt_month=%s",
                posicion + 1,
                datos["shop_id"],
                datos["item_id"],
                resultado["item_cnt_month"],
                extra={"uuid": resultado["uuid"]},
            )
    logger.info(
        "Lote de %s filas: %s predichas, %s con error",
        len(filas),
        len(validas),
        len(filas) - len(validas),
    )
    return resultados


def openapi_con_ejemplos_reales() -> dict[str, Any]:
    """Genera la documentación OpenAPI con respuestas reales de ejemplo.

    FastAPI elimina los valores ``null`` de los ejemplos al generar la
    documentación. Por eso las respuestas reales (guardadas en
    ``ejemplos/respuesta_*.json``) se insertan **después** de generarla, y
    los ``null`` del lote (``error``, ``item_cnt_month``) se conservan.

    Returns:
        Esquema OpenAPI que se sirve en ``/openapi.json`` y ``/docs``.
    """
    if app.openapi_schema:
        return app.openapi_schema
    esquema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    ejemplos = {
        ("/health", "get"): (
            "respuesta_health.json",
            "Respuesta real de la API con el modelo cargado.",
        ),
        ("/predict_one_row", "post"): (
            "respuesta_una_fila.json",
            NOTA_EJEMPLO,
        ),
        ("/predict_multiple_rows", "post"): (
            "respuesta_lote.json",
            NOTA_EJEMPLO,
        ),
    }
    for (ruta, metodo), (archivo, nota) in ejemplos.items():
        respuesta = esquema["paths"][ruta][metodo]["responses"]["200"]
        respuesta["description"] = nota
        contenido = respuesta["content"]["application/json"]
        contenido["example"] = _ejemplo(archivo)
    app.openapi_schema = esquema
    return esquema


app.openapi = openapi_con_ejemplos_reales
