# API de predicción · Predict Future Sales

API con **FastAPI** que expone el modelo de *forecasting* del proyecto
[Predict Future Sales](https://github.com/lizaalvarado/proyecto_product_development)
(competencia de Kaggle de 1C Company). Predice las **unidades vendidas en el mes** (`item_cnt_month`) de uno o varios
pares tienda-producto.

- **Modelo:** pipeline de scikit-learn (preprocesamiento + `LGBMRegressor`), archivo `models/full_pipeline.pkl`.
- **Desempeño:** RMSE de validación **0.8087** (meses 27–33) · RMSE público en Kaggle **0.90107**.
- **Equipo:** Jorge Perez ([@Jorge25001019](https://github.com/Jorge25001019)) · Liza Alvarado ([@lizaalvarado](https://github.com/lizaalvarado)).
- **Repositorios del proyecto:**
  - Investigación (Proyectos #1 y #2): https://github.com/lizaalvarado/proyecto_product_development
  - API (este repositorio): https://github.com/lizaalvarado/predict_future_sales_api
  - Web app: https://github.com/lizaalvarado/predict_future_sales_webapp

> Uso de IA: el proyecto permite el uso de herramientas de IA, específicamente Claude Code dentro de VSCode.

---

## Requisitos

- **Python 3.12** (el modelo se entrenó con 3.12.13).
- Las librerías del pipeline deben tener **exactamente** las versiones del entrenamiento; están fijadas en
  `requirements.txt`:

| Librería | Versión |
|---|---|
| scikit-learn | 1.9.1 |
| lightgbm | 4.7.0 |
| pandas | 3.1.1 |
| numpy | 2.5.4 |
| scipy | 1.18.1 |
| joblib | 1.6.0 |

## Instalación y arranque

```bash
git clone https://github.com/lizaalvarado/predict_future_sales_api.git
cd predict_future_sales_api
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload     # http://127.0.0.1:8000
```

- Documentación interactiva (Swagger): **http://127.0.0.1:8000/docs**
- El modelo se carga **una sola vez** al iniciar la API (`lifespan` de FastAPI).

### ¿De dónde sale el modelo?

`models/full_pipeline.pkl` (0.34 MB) y `models/model_metadata.json` **sí se incluyen** en este repositorio. Se generan en el
repositorio de investigación con el notebook `notebooks/06_export_artifacts.ipynb`, que los deja en `exports/`. Para
actualizarlos, se vuelve a ejecutar ese notebook y se copian los dos archivos a `models/`.

La carpeta `predict_future_sales/` es una **copia** del módulo del repositorio de investigación. El `.pkl` guarda referencias
a sus clases (`Mapper`, `CategoryMedianImputer`, `Clipper` y la función `to_float32`). Si el módulo no existe con la misma
ruta, `joblib.load` falla. `features.py` está copiado sin cambios y `dataset.py` solo conserva `category_group`, que es lo
único que `features.py` importa de él.

---

## Estructura

```
predict_future_sales_api/
├── app/
│   ├── main.py            # FastAPI: lifespan (carga del modelo) y endpoints
│   ├── schemas.py         # Modelos Pydantic de entrada y salida
│   ├── model.py           # Carga del .pkl y predicción
│   ├── validation.py      # Advertencias para el log y errores en español
│   └── logging_config.py  # Logger hacia logs/api.log
├── predict_future_sales/  # Copia del módulo del repositorio de investigación
├── models/                # full_pipeline.pkl y model_metadata.json
├── ejemplos/              # una_fila.json y varias_filas.json (para curl)
├── tests/test_api.py      # Pruebas con pytest + TestClient
├── logs/                  # api.log (ignorado por git)
├── requirements.txt       # Dependencias con versión fija
├── requirements-dev.txt   # ruff (revisión de estilo)
└── pyproject.toml         # Configuración de ruff y pytest
```

---

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/predict_one_row` | Predice las ventas mensuales de **un** par tienda-producto |
| `POST` | `/predict_multiple_rows` | Predice las ventas mensuales de **1 a 1,000** pares tienda-producto |
| `GET` | `/health` | Indica si la API está activa y si el modelo se cargó correctamente |

### Formato de entrada

Un objeto JSON **plano** con las columnas que espera el pipeline, más `item_id`:
- **Las 31 columnas son obligatorias**: si falta una llave, la API responde **422**.
- **Todas aceptan `null`**: las que el pipeline imputa se rellenan (lags y medias con 0, precio con la mediana de su
  categoría, categóricas con la moda). Las demás las trata LightGBM como valor faltante.
- **Las columnas adicionales se ignoran.**
- Las predicciones se **recortan a [0, 20]** (regla de la competencia) y se redondean a 2 decimales.

**`item_id` es obligatorio aunque el modelo no lo use.** El producto entra al modelo por su categoría, sus ventas medias del
mes anterior y su precio, pero `item_id` identifica el par en el log y permite advertir de productos no vistos en el
entrenamiento.

Las filas de ejemplo (`ejemplos/`) son **filas reales de noviembre 2015** (`date_block_num = 34`), construidas con el mismo
código del entrenamiento:

| Archivo | Par | Predicción | Uso |
|---|---|---|---|
| `una_fila.json` | Tienda 31 × *Grand Theft Auto V* (PC) | 9.47 | `curl`; trae `item_cnt_month_lag_12: null` (el juego salió en abril 2015) |
| `varias_filas.json` | 3 pares; el segundo sin `shop_id` | 9.47 · error · 15.33 | `curl` del lote |
| `ejemplo_swagger.json` | Tienda 31 × *Grand Theft Auto V* (PS3) | 3.76 | Ejemplo de entrada de `/predict_one_row` en Swagger |
| `lote_swagger.json` | El par anterior + el mismo sin `shop_id` | 3.76 · error | Ejemplo de entrada de `/predict_multiple_rows` en Swagger |
| `respuesta_*.json` | — | — | **Respuestas reales** de la API a los ejemplos de Swagger y a `/health` |

> **¿Por qué Swagger usa otro ejemplo de entrada?** Al publicar la documentación, FastAPI elimina los campos con valor
> `null` de los ejemplos. Un ejemplo con `null` llegaría incompleto a "Try it out" y la API respondería 422 por la columna
> faltante. Por eso Swagger usa una fila real **sin nulos**. Desde `curl` o la web app, `null` se envía y se imputa
> normalmente.
>
> **Ejemplos de respuesta en Swagger:** no son inventados. Son las respuestas que dio la API al recibir los ejemplos de
> entrada (`ejemplos/respuesta_*.json`, generadas el 2026-12-16), con su `uuid` y su fecha reales; esos `uuid` quedaron
> registrados en el `logs/api.log` de esa ejecución. Se insertan después de generar la documentación
> (`openapi_con_ejemplos_reales` en `app/main.py`) para conservar los `null` del lote.

### Columnas de entrada

| Columna | Descripción | Tipo | Valores válidos | ¿Acepta `null`? |
|---|---|---|---|---|
| `item_id` | ID del producto (identificación y log; el modelo no lo usa directamente) | entero | entero; 21,806 IDs vistos en el entrenamiento | sí (solo se usa en el log) |
| `item_cnt_month_lag_1` | Ventas del par 1 mes antes | decimal | 0 a 20 | sí (se imputa) |
| `item_cnt_month_lag_2` | Ventas del par 2 meses antes | decimal | 0 a 20 | sí (se imputa) |
| `item_cnt_month_lag_3` | Ventas del par 3 meses antes | decimal | 0 a 20 | sí (se imputa) |
| `item_cnt_month_lag_6` | Ventas del par 6 meses antes | decimal | 0 a 20 | sí (se imputa) |
| `item_cnt_month_lag_12` | Ventas del par 12 meses antes | decimal | 0 a 20 | sí (se imputa) |
| `item_mean_cnt_lag_1` | Venta media del producto en todas las tiendas, 1 mes antes | decimal | 0 a 19.56 | sí (se imputa) |
| `item_mean_cnt_lag_2` | Venta media del producto en todas las tiendas, 2 meses antes | decimal | 0 a 19.56 | sí (se imputa) |
| `item_mean_cnt_lag_3` | Venta media del producto en todas las tiendas, 3 meses antes | decimal | 0 a 19.56 | sí (se imputa) |
| `shop_mean_cnt_lag_1` | Venta media por producto de la tienda, mes anterior | decimal | 0.00 a 1.80 | sí (se imputa) |
| `cat_mean_cnt_lag_1` | Venta media de la categoría, mes anterior | decimal | 0.01 a 19.24 | sí (se imputa) |
| `shop_cat_mean_cnt_lag_1` | Venta media de la categoría en la tienda, mes anterior | decimal | 0 a 20 | sí (se imputa) |
| `city_mean_cnt_lag_1` | Venta media de la ciudad, mes anterior | decimal | 0.02 a 1.04 | sí (se imputa) |
| `item_avg_price_lag_1` | Precio medio del producto el mes anterior (rublos) | decimal | 0.10 a 39,990.50 | sí (se imputa) |
| `delta_price` | Cambio relativo del precio del mes anterior vs. su precio medio histórico | decimal | -1.00 a 3.03 | sí (se imputa) |
| `date_block_num` | Mes consecutivo (0 = ene-2013 … 34 = nov-2015) | entero | 0 a 34 | sí (el modelo la trata como faltante) |
| `month` | Mes del año (1–12) | entero | 1 a 12 | sí (el modelo la trata como faltante) |
| `year` | Año | entero | 2013 a 2015 | sí (el modelo la trata como faltante) |
| `is_december` | 1 si el mes es diciembre | entero | 0 a 1 | sí (el modelo la trata como faltante) |
| `days_in_month` | Días del mes | entero | 28 a 31 | sí (el modelo la trata como faltante) |
| `n_weekend_days` | Sábados y domingos del mes | entero | 8 a 10 | sí (el modelo la trata como faltante) |
| `item_age` | Meses desde la primera venta del producto | entero | 0 a 34 | sí (el modelo la trata como faltante) |
| `pair_age` | Meses desde la primera venta del par tienda-producto | entero | 0 a 34 | sí (el modelo la trata como faltante) |
| `is_new_item` | 1 si el producto no tiene ventas antes del mes | entero | 0 a 1 | sí (el modelo la trata como faltante) |
| `months_since_last_sale` | Meses desde la última venta del par (null = nunca vendió) | decimal | 1 a 34 | sí (se imputa) |
| `shop_id` | ID de la tienda (variable exógena) | entero | entero; 57 IDs vistos en el entrenamiento | sí (el modelo la trata como faltante) |
| `item_category_id` | ID de la categoría del producto (variable exógena) | entero | entero; 84 IDs vistos en el entrenamiento | sí (el modelo la trata como faltante) |
| `cat_group` | Grupo de categoría en español (Cine, Juegos, …) | categórica | 18 valores (ver `model_metadata.json`) | sí (se imputa) |
| `shop_type` | Tipo de local (ТЦ, ТРЦ, ТРК, ТК, Online, Digital, Itinerante, Otro) | categórica | `Digital`, `Itinerante`, `Online`, `Otro`, `ТК`, `ТРК`, `ТРЦ`, `ТЦ` | sí (se imputa) |
| `city` | Ciudad de la tienda | categórica | 31 valores (ver `model_metadata.json`) | sí (se imputa) |
| `subcategory` | Subcategoría (texto después de ' - ' en el nombre de la categoría) | categórica | 67 valores (ver `model_metadata.json`) | sí (se imputa) |

Los rangos son los observados en los meses 0–34 (entrenamiento y mes a predecir). Un valor fuera de ellos **no se rechaza**:
se registra una advertencia en el log.

---

## Ejemplos con `curl`

Desde la carpeta del repositorio, con la API corriendo:

```bash
# Una fila: tienda 31 (Москва ТЦ "Семеновский") × producto 3731 (Grand Theft Auto V, PC)
curl -X POST http://127.0.0.1:8000/predict_one_row \
     -H "Content-Type: application/json" \
     -d @ejemplos/una_fila.json

# Lote de 3 filas (la segunda no trae shop_id, a propósito)
curl -X POST http://127.0.0.1:8000/predict_multiple_rows \
     -H "Content-Type: application/json" \
     -d @ejemplos/varias_filas.json

# Estado
curl http://127.0.0.1:8000/health
```

> En PowerShell de Windows usa `curl.exe` (no el alias `curl`) y escribe cada comando en una sola línea, sin `\`.

### Respuestas

`/predict_one_row` (200):
```json
{"uuid": "01e50330-aa3f-4277-9464-59cee04f4545", "item_cnt_month": 9.47, "timestamp": "2026-12-16 10:34:43"}
```

`/predict_multiple_rows` (200): un resultado por fila, **en el mismo orden**, con el **mismo `timestamp`** para todo el lote.
Una fila inválida no detiene el lote: trae `item_cnt_month: null` y el motivo en `error`.
```json
[
  {"uuid": "6cd06358-…", "item_cnt_month": 9.47, "timestamp": "2026-12-16 10:34:43", "error": null},
  {"uuid": "0eb60984-…", "item_cnt_month": null, "timestamp": "2026-12-16 10:34:43",
   "error": "Falta la columna obligatoria 'shop_id'"},
  {"uuid": "d2846064-…", "item_cnt_month": 15.33, "timestamp": "2026-12-16 10:34:43", "error": null}
]
```

`/health` (200):
```json
{"status": "ok", "model_loaded": true, "model": "LGBMRegressor", "detail": null}
```

### Errores

| Caso | Código | `detail` (ejemplo) |
|---|---|---|
| Falta una columna obligatoria | 422 | `Falta la columna obligatoria 'shop_id'` |
| Texto en una columna numérica | 422 | `La columna 'item_cnt_month_lag_1' debe ser numérica; se recibió 'abc'` |
| El cuerpo del lote no es un arreglo | 422 | `El cuerpo debe ser un arreglo JSON de filas` |
| Lote vacío | 422 | `El lote está vacío: envía de 1 a 1,000 filas` |
| Lote de más de 1,000 filas | 422 | `El lote tiene más de 1,000 filas` |
| El modelo devuelve `NaN` o infinito | 500 | `El modelo generó un valor no numérico` (en un lote: solo esa fila trae `error`) |
| El modelo no se pudo cargar al iniciar | 503 | `El modelo no está cargado; revisa /health y el log` |

---

## Registro (`logs/api.log`)

Formato: `fecha | nivel | uuid | mensaje`, con rotación (5 archivos de 2 MB). Se registra **cada solicitud** con su `uuid`
y su predicción, y estas **advertencias** (nivel `WARNING`), calculadas con `models/model_metadata.json`:

- `shop_id`, `item_id` o `item_category_id` **no vistos** en el entrenamiento;
- categorías (`city`, `shop_type`, `cat_group`, `subcategory`) no vistas;
- columnas que llegaron en `null` y **serán imputadas**;
- valores numéricos **fuera del rango observado**;
- predicción cruda fuera del rango esperado [0, 20] (antes del recorte).

La API **no rechaza** valores raros ni valida la coherencia entre columnas (por ejemplo, que la categoría corresponda al
producto): advierte en el log y responde igual. La coherencia la garantiza la web app.

Ejemplo:
```
2026-12-16 10:34:43 | WARNING | 6cd06358-… | 'item_cnt_month_lag_12' llegó en null y será imputada
2026-12-16 10:34:43 | WARNING | 0eb60984-… | Fila 2 rechazada: Falta la columna obligatoria 'shop_id'
2026-12-16 10:34:43 | INFO | 6cd06358-… | predict_multiple_rows | fila 1 | shop_id=31 item_id=3731 | item_cnt_month=9.47
```

---

## Pruebas y estilo

```bash
pip install -r requirements-dev.txt
pytest -q          # 13 pruebas
ruff check .       # PEP 8 (79 caracteres), tipos y docstrings estilo Google
```

Las pruebas cubren: `/health`, una fila válida (debe dar **9.47**, igual que `submission.csv` del Proyecto #2), falta de
columna (422), texto en numérica (422), `null` imputado, columnas extra ignoradas, lote de 3 con una fila mala, fila que
no es objeto, lote vacío y de 1,001 filas (422), lote de 1,000 filas, cuerpo que no es arreglo (422) y que el log contenga el
`uuid` con sus advertencias.

`ruff` excluye `predict_future_sales/`, porque es una copia literal del repositorio de investigación y no debe modificarse.
