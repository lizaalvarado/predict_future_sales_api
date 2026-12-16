"""Pruebas de la API con pytest y TestClient."""

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.logging_config import LOG_FILE
from app.main import app

EJEMPLOS = Path(__file__).resolve().parents[1] / "ejemplos"
UNA_FILA = json.loads((EJEMPLOS / "una_fila.json").read_text("utf-8"))
VARIAS = json.loads((EJEMPLOS / "varias_filas.json").read_text("utf-8"))
# Predicciones de submission.csv (Proyecto #2) para las filas de ejemplo
ESPERADO_31_3731 = 9.47
ESPERADO_42_5822 = 15.33


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # el "with" ejecuta el lifespan (carga)
        yield c


def fila(**cambios):
    datos = copy.deepcopy(UNA_FILA)
    datos.update(cambios)
    return datos


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_loaded"] is True
    assert r.json()["model"] == "LGBMRegressor"


def test_una_fila_valida(client):
    r = client.post("/predict_one_row", json=UNA_FILA)
    assert r.status_code == 200
    cuerpo = r.json()
    assert set(cuerpo) == {"uuid", "item_cnt_month", "timestamp"}
    assert cuerpo["item_cnt_month"] == ESPERADO_31_3731
    assert len(cuerpo["timestamp"]) == 19  # YYYY-MM-DD HH:MM:SS


def test_falta_columna_422(client):
    datos = fila()
    del datos["shop_id"]
    r = client.post("/predict_one_row", json=datos)
    assert r.status_code == 422
    assert "shop_id" in r.json()["detail"]


def test_texto_en_numerica_422(client):
    r = client.post("/predict_one_row", json=fila(item_cnt_month_lag_1="abc"))
    assert r.status_code == 422
    assert "item_cnt_month_lag_1" in r.json()["detail"]


def test_null_se_imputa(client):
    r = client.post(
        "/predict_one_row",
        json=fila(item_cnt_month_lag_1=None, item_avg_price_lag_1=None),
    )
    assert r.status_code == 200
    assert 0 <= r.json()["item_cnt_month"] <= 20


def test_columnas_extra_se_ignoran(client):
    r = client.post("/predict_one_row", json=fila(columna_extra="hola"))
    assert r.status_code == 200
    assert r.json()["item_cnt_month"] == ESPERADO_31_3731


def test_lote_con_una_fila_mala(client):
    r = client.post("/predict_multiple_rows", json=VARIAS)
    assert r.status_code == 200
    cuerpo = r.json()
    assert len(cuerpo) == 3
    assert cuerpo[0]["item_cnt_month"] == ESPERADO_31_3731
    assert cuerpo[0]["error"] is None
    assert cuerpo[1]["item_cnt_month"] is None
    assert "shop_id" in cuerpo[1]["error"]
    assert cuerpo[2]["item_cnt_month"] == ESPERADO_42_5822
    assert len({x["timestamp"] for x in cuerpo}) == 1  # mismo timestamp
    assert len({x["uuid"] for x in cuerpo}) == 3


def test_lote_fila_que_no_es_objeto(client):
    r = client.post("/predict_multiple_rows", json=[UNA_FILA, 5])
    assert r.status_code == 200
    assert r.json()[0]["error"] is None
    assert r.json()[1]["error"] is not None


def test_lote_vacio_422(client):
    r = client.post("/predict_multiple_rows", json=[])
    assert r.status_code == 422


def test_lote_1001_422(client):
    r = client.post("/predict_multiple_rows", json=[UNA_FILA] * 1001)
    assert r.status_code == 422


def test_lote_1000_ok(client):
    r = client.post("/predict_multiple_rows", json=[UNA_FILA] * 1000)
    assert r.status_code == 200
    assert len(r.json()) == 1000


def test_cuerpo_no_arreglo_422(client):
    r = client.post("/predict_multiple_rows", json=UNA_FILA)
    assert r.status_code == 422


def test_log_contiene_uuid_y_advertencias(client):
    r = client.post("/predict_one_row", json=fila(shop_id=999))
    assert r.status_code == 200
    uid = r.json()["uuid"]
    texto = LOG_FILE.read_text(encoding="utf-8")
    assert uid in texto
    assert f"{uid} | shop_id=999 no se vio en el entrenamiento" in texto
