"""Parámetros del proyecto en un solo lugar."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATOS = RAIZ / "data"
DIR_MODELO = RAIZ / "modelo"
DIR_RESULTADOS = RAIZ / "resultados"
ARCHIVO_ALIAS = RAIZ / "alias_titulos.csv"

# ---------------- Entrenamiento ----------------
DATASETS = ("ml-1m", "ml-latest-small", "ml-25m")
DATASET = "ml-1m"
BETA = 0.85                 # probabilidad de seguir un enlace en PageRank
MIN_LEN = 5                 # usuarios con menos películas se descartan
MIN_TRANSITION_COUNT = 1    # subir a 2 o más con ml-25m para podar transiciones raras
SEED = 42
MEMORIA_SPARK = "3g"        # memoria del driver de Spark
NUCLEOS_SPARK = 4

# ---------------- Recomendación ----------------
K_DEFECTO = 5
K_MAXIMO = 20
BLOOM_FPR = 0.01            # probabilidad de falso positivo objetivo
BLOOM_CAPACIDAD_MIN = 100   # un filtro demasiado pequeño tiene muchos más falsos positivos
UMBRAL_SENAL_DEBIL = 20     # transiciones salientes por debajo de las cuales se avisa

# Cómo usar varias películas vistas: "ultima" o "combinada".
# El valor sale de `python -m recomendador evaluar` (ver README, sección de resultados).
MODO_DEFECTO = "combinada"
DECAIMIENTO = 0.7           # peso de cada película = DECAIMIENTO ** antigüedad
