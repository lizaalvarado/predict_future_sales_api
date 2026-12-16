"""Ingeniería de características para Predict Future Sales.

Contiene:
- Limpieza de ventas (decisiones del EDA) y atributos de tienda / producto.
- ``build_feature_matrix``: grilla mensual tienda × producto × mes con lags. Es la ÚNICA función que
  genera los lags, y se usa igual en los notebooks 02, 04 y 05 (coherencia entrenamiento-inferencia).
- Transformadores propios de sklearn (``Mapper``, ``CategoryMedianImputer``, ``Clipper``) y la fábrica
  ``make_preprocessing_pipeline``. Viven aquí (y no en un notebook) para que los .pkl se puedan cargar.

Regla de oro (fuga de información): toda variable del mes t se construye solo con meses < t.
"""

import calendar
import gc

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from predict_future_sales.dataset import category_group

# ---------------------------------------------------------------------------------------------
# Constantes del proyecto (decisiones del EDA)
# ---------------------------------------------------------------------------------------------
RANDOM_STATE = 42
SHOP_MAP = {0: 57, 1: 58, 11: 10}  # tiendas duplicadas -> ID que aparece en test
TARGET = "item_cnt_month"
CLIP_MIN, CLIP_MAX = 0, 20  # regla de la competencia
MAX_ITEM_CNT_DAY = 1000  # outliers: envíos y bolsas (EDA 7.c)
MAX_ITEM_PRICE = 100_000  # outlier: licencia corporativa de 307,980 (EDA 7.c)
TEST_MONTH = 34  # noviembre 2015
TRAIN_MONTHS = range(0, 27)  # 0–26 (~80 %)
VALID_MONTHS = range(27, 34)  # 27–33 (~20 %)
FIRST_YEAR = 2013

PAIR_LAGS = (1, 2, 3, 6, 12)
ITEM_LAGS = (1, 2, 3)
NEVER_SOLD_MONTHS = 36  # valor para months_since_last_sale cuando el par nunca vendió (> 34 meses)

# Columnas de la matriz de características (entrada del pipeline de preprocesamiento)
PAIR_LAG_COLS = [f"{TARGET}_lag_{k}" for k in PAIR_LAGS]
MEAN_LAG_COLS = [f"item_mean_cnt_lag_{k}" for k in ITEM_LAGS] + [
    "shop_mean_cnt_lag_1",
    "cat_mean_cnt_lag_1",
    "shop_cat_mean_cnt_lag_1",
    "city_mean_cnt_lag_1",
]
COUNT_COLS = PAIR_LAG_COLS + MEAN_LAG_COLS
PRICE_COLS = ["item_avg_price_lag_1", "delta_price"]
CALENDAR_COLS = ["date_block_num", "month", "year", "is_december", "days_in_month", "n_weekend_days"]
LIFECYCLE_COLS = ["item_age", "pair_age", "is_new_item", "months_since_last_sale"]
ID_COLS = ["shop_id", "item_category_id"]  # variables exógenas de tienda / producto (códigos ordinales)
ONEHOT_COLS = ["cat_group", "shop_type"]  # categóricas de baja cardinalidad
ORDINAL_COLS = ["city", "subcategory"]  # categóricas de cardinalidad media
CAT_COLS = ONEHOT_COLS + ORDINAL_COLS
FEATURE_COLS = COUNT_COLS + PRICE_COLS + CALENDAR_COLS + LIFECYCLE_COLS + ID_COLS + CAT_COLS
# Columnas numéricas continuas que se escalan (los códigos y banderas no se escalan)
SCALE_COLS = COUNT_COLS + PRICE_COLS + ["date_block_num", "item_age", "pair_age", "months_since_last_sale"]
KEYS = ["date_block_num", "shop_id", "item_id"]


# ---------------------------------------------------------------------------------------------
# Limpieza y atributos
# ---------------------------------------------------------------------------------------------
def clean_sales(sales: pd.DataFrame) -> pd.DataFrame:
    """Limpieza del EDA: duplicados exactos, precio <= 0, outliers extremos y unificación de tiendas.

    Las devoluciones (item_cnt_day < 0) se conservan: el objetivo es la venta neta del mes.
    """
    s = sales.drop_duplicates()
    s = s[(s["item_price"] > 0) & (s["item_price"] <= MAX_ITEM_PRICE) & (s["item_cnt_day"] <= MAX_ITEM_CNT_DAY)]
    s = s.assign(shop_id=s["shop_id"].replace(SHOP_MAP))
    return s.reset_index(drop=True)


def shop_city(shop_name: str) -> str:
    """Ciudad = primera palabra del nombre de la tienda, sin '!' (EDA)."""
    return shop_name.replace("!", "").split()[0]


def shop_type(shop_name: str) -> str:
    """Tipo de tienda a partir del nombre (formato del local)."""
    name = shop_name.replace("!", "")
    if "Интернет" in name:
        return "Online"
    if "Цифровой" in name:
        return "Digital"
    if "Выездная" in name:
        return "Itinerante"
    tokens = name.replace('"', " ").split()
    for t in ("ТРЦ", "МТРЦ", "ТРК", "ТЦ", "ТК"):
        if t in tokens:
            return "ТРЦ" if t == "МТРЦ" else t
    return "Otro"


def subcategory(category_name: str) -> str:
    """Subcategoría = texto después de ' - ' (PS3, DVD, Blu-Ray…); si no hay, el nombre completo."""
    return category_name.split(" - ", 1)[1].strip() if " - " in category_name else category_name.strip()


def shop_attributes(shops: pd.DataFrame) -> pd.DataFrame:
    """shop_id -> city, shop_type (para las tiendas ya unificadas con SHOP_MAP)."""
    out = shops[~shops["shop_id"].isin(SHOP_MAP)].copy()
    out["city"] = out["shop_name"].map(shop_city)
    out["shop_type"] = out["shop_name"].map(shop_type)
    return out[["shop_id", "city", "shop_type"]]


def item_attributes(items: pd.DataFrame, categories: pd.DataFrame) -> pd.DataFrame:
    """item_id -> item_category_id, cat_group, subcategory."""
    cats = categories.copy()
    cats["cat_group"] = cats["item_category_name"].map(category_group)
    cats["subcategory"] = cats["item_category_name"].map(subcategory)
    out = items[["item_id", "item_category_id"]].merge(cats[["item_category_id", "cat_group", "subcategory"]],
                                                        on="item_category_id", how="left")
    return out


def calendar_features(months) -> pd.DataFrame:
    """Variables de calendario por date_block_num: mes, año, diciembre, días y días de fin de semana."""
    rows = []
    for m in months:
        year, month = FIRST_YEAR + m // 12, m % 12 + 1
        n_days = calendar.monthrange(year, month)[1]
        weekend = sum(calendar.weekday(year, month, d) >= 5 for d in range(1, n_days + 1))
        rows.append((m, month, year, int(month == 12), n_days, weekend))
    cal = pd.DataFrame(rows, columns=CALENDAR_COLS)
    return cal.astype({"date_block_num": "int8", "month": "int8", "year": "int16", "is_december": "int8",
                       "days_in_month": "int8", "n_weekend_days": "int8"})


# ---------------------------------------------------------------------------------------------
# Grilla mensual y lags
# ---------------------------------------------------------------------------------------------
def build_grid(sales: pd.DataFrame, test: pd.DataFrame | None = None) -> pd.DataFrame:
    """Para cada mes: producto cartesiano (tiendas con venta ese mes) × (productos con venta ese mes).

    Si se pasa ``test``, agrega sus pares como mes 34 (con SHOP_MAP aplicado).
    """
    grids = []
    for m, g in sales.groupby("date_block_num", sort=True):
        shops_m = np.sort(g["shop_id"].unique())
        items_m = np.sort(g["item_id"].unique())
        grids.append(pd.DataFrame({
            "date_block_num": np.full(len(shops_m) * len(items_m), m, dtype=np.int8),
            "shop_id": np.repeat(shops_m, len(items_m)).astype(np.int16),
            "item_id": np.tile(items_m, len(shops_m)).astype(np.int16),
        }))
    if test is not None:
        t = test.assign(shop_id=test["shop_id"].replace(SHOP_MAP))
        grids.append(pd.DataFrame({
            "date_block_num": np.full(len(t), TEST_MONTH, dtype=np.int8),
            "shop_id": t["shop_id"].astype(np.int16).values,
            "item_id": t["item_id"].astype(np.int16).values,
        }))
    return pd.concat(grids, ignore_index=True)


def _add_lags(df: pd.DataFrame, source: pd.DataFrame, keys: list, cols: list, lags) -> pd.DataFrame:
    """Agrega ``col_lag_k`` con merge por (date_block_num + k, keys): el mes t recibe el valor del mes t-k.

    Se hace un lag a la vez para cuidar la memoria. Nunca se usa ``shift`` de filas.
    """
    for k in lags:
        tmp = source[["date_block_num"] + keys + cols].copy()
        tmp["date_block_num"] = (tmp["date_block_num"] + k).astype(np.int8)
        tmp = tmp.rename(columns={c: f"{c}_lag_{k}" for c in cols})
        df = df.merge(tmp, on=["date_block_num"] + keys, how="left")
        for c in cols:
            df[f"{c}_lag_{k}"] = df[f"{c}_lag_{k}"].astype(np.float32)
        del tmp
        gc.collect()
    return df


def build_feature_matrix(sales_raw: pd.DataFrame, items: pd.DataFrame, categories: pd.DataFrame,
                         shops: pd.DataFrame, test: pd.DataFrame | None = None,
                         pair_lags=PAIR_LAGS, item_lags=ITEM_LAGS, verbose: bool = True) -> pd.DataFrame:
    """Limpieza + grilla + objetivo recortado + atributos + lags + calendario + ciclo de vida.

    Devuelve una fila por (date_block_num, shop_id, item_id). Las filas del mes 34 (test) tienen el
    objetivo en NaN. Todas las variables del mes t usan solo información de meses < t.
    """
    log = print if verbose else (lambda *a, **k: None)
    sales = clean_sales(sales_raw)
    log(f"Ventas limpias: {len(sales):,} filas")

    # --- Objetivo mensual (venta neta) recortado a [0, 20] ---
    monthly = (sales.groupby(KEYS, as_index=False)["item_cnt_day"].sum()
                    .rename(columns={"item_cnt_day": TARGET}))
    monthly[TARGET] = monthly[TARGET].clip(CLIP_MIN, CLIP_MAX).astype(np.float32)
    monthly = monthly.astype({"date_block_num": "int8", "shop_id": "int16", "item_id": "int16"})

    # --- Grilla con ceros ---
    df = build_grid(sales, test)
    df = df.merge(monthly, on=KEYS, how="left")
    is_hist = df["date_block_num"] < TEST_MONTH
    df.loc[is_hist, TARGET] = df.loc[is_hist, TARGET].fillna(0)
    log(f"Grilla: {len(df):,} filas ({is_hist.sum():,} históricas + {(~is_hist).sum():,} del mes 34)")

    # --- Atributos de tienda y producto ---
    df = df.merge(item_attributes(items, categories).astype({"item_id": "int16", "item_category_id": "int8"}),
                  on="item_id", how="left")
    df = df.merge(shop_attributes(shops).astype({"shop_id": "int16"}), on="shop_id", how="left")
    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    # --- Lags del objetivo a nivel par ---
    hist = df.loc[df["date_block_num"] < TEST_MONTH]
    df = _add_lags(df, hist, ["shop_id", "item_id"], [TARGET], pair_lags)
    log(f"Lags del par {list(pair_lags)} listos")

    # --- Medias mensuales (target encoding temporal) y sus lags ---
    hist = df.loc[df["date_block_num"] < TEST_MONTH]
    groups = {
        "item_mean_cnt": (["item_id"], item_lags),
        "shop_mean_cnt": (["shop_id"], (1,)),
        "cat_mean_cnt": (["item_category_id"], (1,)),
        "shop_cat_mean_cnt": (["shop_id", "item_category_id"], (1,)),
        "city_mean_cnt": (["city"], (1,)),
    }
    for name, (gkeys, lags) in groups.items():
        means = (hist.groupby(["date_block_num"] + gkeys, observed=True)[TARGET].mean()
                     .rename(name).reset_index())
        df = _add_lags(df, means, gkeys, [name], lags)
        del means
    del hist
    gc.collect()
    log("Lags de medias por producto, tienda, categoría, tienda×categoría y ciudad listos")

    # --- Precio del producto: mes anterior y desviación respecto a su precio histórico ---
    price = (sales.groupby(["date_block_num", "item_id"], as_index=False)["item_price"].mean()
                  .astype({"date_block_num": "int8", "item_id": "int16", "item_price": "float32"}))
    df = _add_lags(df, price.rename(columns={"item_price": "item_avg_price"}), ["item_id"], ["item_avg_price"], (1,))
    # precio medio histórico de los meses <= t-1: media expansiva y merge_asof sin coincidencia exacta
    price = price.sort_values(["item_id", "date_block_num"])
    price["hist_price"] = (price.groupby("item_id")["item_price"].cumsum()
                           / (price.groupby("item_id").cumcount() + 1)).astype(np.float32)
    left = df[["date_block_num", "item_id"]].reset_index()
    left = left.sort_values("date_block_num")
    right = price[["date_block_num", "item_id", "hist_price"]].sort_values("date_block_num")
    hp = pd.merge_asof(left, right, on="date_block_num", by="item_id", allow_exact_matches=False)
    hist_price = hp.set_index("index")["hist_price"].reindex(df.index)
    df["delta_price"] = ((df["item_avg_price_lag_1"] - hist_price) / hist_price).astype(np.float32)
    del left, right, hp, hist_price, price
    gc.collect()
    log("Variables de precio listas")

    # --- Calendario ---
    df = df.merge(calendar_features(range(0, TEST_MONTH + 1)), on="date_block_num", how="left")

    # --- Ciclo de vida (solo con meses < t) ---
    item_first = sales.groupby("item_id")["date_block_num"].min().astype(np.float32)
    first_i = df["item_id"].map(item_first)  # NaN = producto sin ninguna venta histórica
    t = df["date_block_num"].astype(np.float32)
    had_before = first_i < t
    df["item_age"] = np.where(had_before, t - first_i, 0).astype(np.int8)
    df["is_new_item"] = (~had_before).astype(np.int8)

    pair_key = df["shop_id"].astype(np.int32) * 100_000 + df["item_id"].astype(np.int32)
    m_pair = monthly.assign(pair=monthly["shop_id"].astype(np.int32) * 100_000 + monthly["item_id"].astype(np.int32))
    pair_first = m_pair.groupby("pair")["date_block_num"].min().astype(np.float32)
    first_p = pair_key.map(pair_first)
    df["pair_age"] = np.where(first_p < t, t - first_p, 0).astype(np.int8)

    # último mes con venta del par antes de t
    left = pd.DataFrame({"date_block_num": df["date_block_num"].values, "pair": pair_key.values,
                         "row": np.arange(len(df))}).sort_values("date_block_num")
    right = (m_pair.loc[m_pair[TARGET] > 0, ["date_block_num", "pair"]]
                   .assign(last_sale=lambda d: d["date_block_num"].astype(np.float32))
                   .sort_values("date_block_num"))
    ls = pd.merge_asof(left, right, on="date_block_num", by="pair", allow_exact_matches=False)
    last_sale = pd.Series(ls["last_sale"].values, index=ls["row"].values).sort_index().values
    df["months_since_last_sale"] = (df["date_block_num"].values - last_sale).astype(np.float32)  # NaN = nunca
    del left, right, ls, last_sale, m_pair, pair_key, first_p, first_i, t
    gc.collect()
    log("Variables de ciclo de vida listas")

    df = df.sort_values(KEYS).reset_index(drop=True)
    log(f"Matriz final: {df.shape[0]:,} filas × {df.shape[1]} columnas, "
        f"{df.memory_usage(deep=True).sum() / 1024**2:,.0f} MB")
    return df


# ---------------------------------------------------------------------------------------------
# Transformadores propios (sklearn)
# ---------------------------------------------------------------------------------------------
class Mapper(BaseEstimator, TransformerMixin):
    """Reemplaza los valores de las columnas indicadas usando un diccionario.

    default=None conserva los valores que no están en el diccionario; si se da un valor, se usa
    para todo lo que no esté mapeado.
    """

    def __init__(self, variables, mappings, default=None):
        self.variables = variables  # lista de columnas
        self.mappings = mappings  # dict {valor_original: valor_nuevo}
        self.default = default  # None = conservar los valores que no estén en el dict

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        for var in self.variables:
            mapped = X[var].map(self.mappings)
            out = mapped.fillna(X[var] if self.default is None else self.default)
            try:  # conservar el tipo original si es compatible (p. ej. shop_id -> shop_id)
                out = out.astype(X[var].dtype)
            except (ValueError, TypeError):  # el mapeo cambia el tipo (p. ej. shop_id -> city)
                pass
            X[var] = out
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class CategoryMedianImputer(BaseEstimator, TransformerMixin):
    """Imputa variables numéricas con la mediana de su grupo (p. ej. item_category_id).

    En ``fit`` aprende la mediana por grupo y la mediana global (respaldo para grupos sin datos).
    """

    def __init__(self, variables, group_col="item_category_id"):
        self.variables = variables
        self.group_col = group_col

    def fit(self, X, y=None):
        self.group_medians_ = {v: X.groupby(self.group_col, observed=True)[v].median() for v in self.variables}
        self.global_medians_ = {v: float(X[v].median()) for v in self.variables}
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = X.copy()
        for v in self.variables:
            fill = X[self.group_col].map(self.group_medians_[v]).astype("float32")
            X[v] = X[v].fillna(fill).fillna(self.global_medians_[v]).astype(np.float32)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class Clipper(BaseEstimator, TransformerMixin):
    """Capping de outliers: recorta las columnas indicadas al rango [lower, upper]."""

    def __init__(self, variables, lower=CLIP_MIN, upper=CLIP_MAX):
        self.variables = variables
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = X.copy()
        for v in self.variables:
            X[v] = X[v].clip(self.lower, self.upper)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def to_float32(X):
    """Convierte la salida a float32 para reducir memoria (función con nombre: se puede serializar)."""
    return X.astype(np.float32)


def make_preprocessing_pipeline() -> Pipeline:
    """Pipeline de preprocesamiento con los seis procesos de ingeniería de características.

    Orden: mapeo → imputación (numérica y categórica) → outliers → transformación → codificación → escalado.
    La entrada es la matriz de ``build_feature_matrix`` (columnas FEATURE_COLS); la salida es un DataFrame
    numérico en float32 listo para cualquier modelo.
    """
    passthrough = dict(remainder="passthrough", verbose_feature_names_out=False)
    pipe = Pipeline([
        # 0. Mapeo: unificación de tiendas duplicadas (no-op si ya vienen unificadas)
        ("mapeo_tiendas", Mapper(["shop_id"], SHOP_MAP)),
        # i. Imputación numérica: lags y medias -> 0 ; meses desde la última venta -> 36 (nunca vendió)
        ("imputacion", ColumnTransformer([
            ("conteos_cero", SimpleImputer(strategy="constant", fill_value=0), COUNT_COLS),
            ("sin_venta_previa", SimpleImputer(strategy="constant", fill_value=NEVER_SOLD_MONTHS),
             ["months_since_last_sale"]),
            # ii. Imputación categórica: moda (aprendida en fit)
            ("categoricas_moda", SimpleImputer(strategy="most_frequent"), CAT_COLS),
        ], **passthrough)),
        # i. Imputación numérica de precios: mediana por categoría de producto
        ("imputacion_precio", CategoryMedianImputer(PRICE_COLS, group_col="item_category_id")),
        # iv. Outliers: capping de conteos a [0, 20]
        ("outliers", Clipper(COUNT_COLS, CLIP_MIN, CLIP_MAX)),
        # v. Transformación: log1p del precio (asimetría 10.75)
        ("transformacion", ColumnTransformer([
            ("log_precio", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), ["item_avg_price_lag_1"]),
        ], **passthrough)),
        # iii. Codificación: one-hot (baja cardinalidad) y ordinal (cardinalidad media)
        ("codificacion", ColumnTransformer([
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), ONEHOT_COLS),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float32),
             ORDINAL_COLS),
        ], **passthrough)),
        # vi. Escalado de las variables numéricas continuas
        ("escalado", ColumnTransformer([
            ("estandar", StandardScaler(), SCALE_COLS),
        ], **passthrough)),
        ("float32", FunctionTransformer(to_float32, feature_names_out="one-to-one")),
    ])
    pipe.set_output(transform="pandas")
    return pipe
