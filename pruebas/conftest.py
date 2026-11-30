import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def sc():
    pytest.importorskip("pyspark")
    from recomendador.entrenamiento import crear_spark

    # Un solo núcleo: en Windows cada tarea abre un proceso de Python (~1 s)
    spark = crear_spark(memoria="1g", nucleos=1)
    yield spark.sparkContext
    spark.stop()
