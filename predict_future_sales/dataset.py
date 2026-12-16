"""Versión reducida de ``predict_future_sales.dataset`` para la API.

``features.py`` importa ``category_group`` desde este módulo. Se conserva
solo esa función (idéntica a la del repositorio de investigación) para no
arrastrar las dependencias de carga de datos (``loguru``, ``dotenv``).
"""

# Traducción del grupo de categoría (texto antes de " - ")
CATEGORY_GROUP_ES = {
    "PC": "PC (accesorios)",
    "Аксессуары": "Accesorios",
    "Билеты (Цифра)": "Boletos (digital)",
    "Доставка товара": "Envío",
    "Игровые консоли": "Consolas",
    "Игры": "Juegos",
    "Игры Android": "Juegos Android",
    "Игры MAC": "Juegos MAC",
    "Игры PC": "Juegos PC",
    "Карты оплаты": "Tarjetas de pago",
    "Карты оплаты (Кино, Музыка, Игры)": "Tarjetas de pago",
    "Кино": "Cine",
    "Книги": "Libros",
    "Музыка": "Música",
    "Подарки": "Regalos",
    "Программы": "Programas",
    "Служебные": "Servicio",
    "Чистые носители (шпиль)": "Medios vírgenes",
    "Чистые носители (штучные)": "Medios vírgenes",
    "Элементы питания": "Baterías",
}


def category_group(category_name: str) -> str:
    """Devuelve el grupo de categoría en español.

    Args:
        category_name: Nombre ruso de la categoría (``"Игры - PS3"``).

    Returns:
        Grupo traducido; si no está en el diccionario, el texto original.
    """
    group = category_name.split(" - ")[0].strip()
    return CATEGORY_GROUP_ES.get(group, group)
