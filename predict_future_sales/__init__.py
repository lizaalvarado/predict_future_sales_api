"""Copia del paquete del repositorio de investigación.

El archivo ``models/full_pipeline.pkl`` guarda referencias a las clases de
``predict_future_sales.features`` (``Mapper``, ``CategoryMedianImputer``,
``Clipper`` y ``to_float32``). Para que ``joblib.load`` funcione, el módulo
debe existir con la misma ruta de paquete y los mismos nombres de clase.
"""
