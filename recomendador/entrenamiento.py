"""Entrenamiento (se corre una vez): Spark prepara y cuenta; el driver guarda los artefactos."""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config, datos, grafo


def crear_spark(memoria=config.MEMORIA_SPARK, nucleos=config.NUCLEOS_SPARK):
    # En Windows los procesos de Python de Spark deben ser el intérprete activo
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    rutas = [str(config.RAIZ)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(rutas))
    if os.name == "nt":   # spark.stop() usa taskkill, que vive en System32
        system32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
        entradas = [p.rstrip("\\").lower() for p in os.environ.get("PATH", "").split(os.pathsep)]
        if system32.lower() not in entradas:
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + system32
    from pyspark.sql import SparkSession

    spark = (SparkSession.builder.master(f"local[{nucleos}]").appName("recomendador-markov")
             .config("spark.driver.memory", memoria)
             .config("spark.driver.host", "127.0.0.1")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.default.parallelism", str(nucleos))
             .config("spark.ui.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def preparar_secuencias(calificaciones, min_len=config.MIN_LEN):
    """DataFrames -> RDD de (userId, [(movieId, timestamp), ...]) ordenado por (timestamp, movieId)."""
    from pyspark.sql import functions as F

    return (calificaciones.groupBy("userId")
            .agg(F.sort_array(F.collect_list(F.struct("timestamp", "movieId"))).alias("s"))
            .rdd.map(lambda r: (r["userId"], [(x["movieId"], x["timestamp"]) for x in r["s"]]))
            .filter(lambda kv: len(kv[1]) >= min_len))


def fraccion_empates(calificaciones):
    from pyspark.sql import Window, functions as F

    w = Window.partitionBy("userId").orderBy("timestamp", "movieId")
    return float(calificaciones.withColumn("prev", F.lag("timestamp").over(w))
                 .filter(F.col("prev").isNotNull())
                 .agg(F.avg((F.col("timestamp") == F.col("prev")).cast("double"))).first()[0])


def matrices_de(rdd, mapa, ids, minimo=1):
    """MapReduce completo: devuelve (C, P, aristas_rdd). P sale de la normalización en RDD."""
    conteos = grafo.contar_transiciones(rdd, mapa, minimo).cache()
    aristas = grafo.normalizar_rdd(conteos).cache()
    C = grafo.matriz_dispersa(
        *grafo.recoger_tripletas(conteos.map(lambda kv: (kv[0][0], kv[0][1], kv[1]))), ids)
    P = grafo.matriz_dispersa(*grafo.recoger_tripletas(aristas), ids)
    conteos.unpersist()
    return C.astype(np.int32), P, aristas


def entrenar(dataset=config.DATASET, dir_modelo=config.DIR_MODELO, min_count=config.MIN_TRANSITION_COUNT,
             memoria=config.MEMORIA_SPARK, informar=print):
    """Entrena con TODOS los datos el modelo que usa la aplicación (las métricas salen de `evaluar`)."""
    inicio = time.time()
    carpeta = datos.descargar(dataset)
    peliculas = datos.leer_peliculas(carpeta)
    spark = crear_spark(memoria)
    try:
        informar("Preparando secuencias (Spark DataFrames)...")
        calificaciones = datos.leer_calificaciones_spark(spark, carpeta).cache()
        n_calificaciones = calificaciones.count()
        n_usuarios_total = calificaciones.select("userId").distinct().count()
        empates = fraccion_empates(calificaciones)
        ids = np.array(sorted(r["movieId"] for r in calificaciones.select("movieId").distinct().collect()),
                       dtype=np.int64)
        secuencias = preparar_secuencias(calificaciones).cache()
        n_usuarios = secuencias.count()
        solo_ids = secuencias.map(lambda kv: [m for m, _ in kv[1]]).cache()

        informar("Contando transiciones estrictas (MapReduce)...")
        con_marca = secuencias.map(lambda kv: kv[1])
        C_e, P_e, aristas_e = matrices_de(con_marca, grafo.pares_estrictos, ids, min_count)
        informar("Contando todas las transiciones (MapReduce)...")
        C_t, P_t, _ = matrices_de(solo_ids, grafo.pares, ids, min_count)

        popularidad = np.zeros(len(ids), dtype=np.int64)
        conteo = solo_ids.flatMap(lambda s: [(m, 1) for m in s]).reduceByKey(lambda a, b: a + b).collect()
        for m, c in conteo:
            popularidad[np.searchsorted(ids, m)] = c

        informar("PageRank sobre la matriz estricta (Spark RDD)...")
        pr_e, historia = grafo.pagerank_spark(aristas_e, ids, beta=config.BETA)
        referencia, _ = grafo.pagerank_potencias(P_e, beta=config.BETA)
        diferencia = float(np.abs(pr_e - referencia).max())
        if diferencia >= 1e-6:
            raise RuntimeError(f"PageRank de Spark difiere de la referencia: {diferencia:.2e}")
        pr_t, _ = grafo.pagerank_potencias(P_t, beta=config.BETA)
    finally:
        spark.stop()

    metadatos = {
        "dataset": dataset,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "parametros": {"beta": config.BETA, "min_len": config.MIN_LEN, "min_transition_count": min_count},
        "tamanos": {"calificaciones": int(n_calificaciones), "usuarios": int(n_usuarios_total),
                    "usuarios_usados": int(n_usuarios), "peliculas_con_calificaciones": int(len(ids)),
                    "peliculas_en_catalogo": int(len(peliculas)),
                    "transiciones_estrictas": int(P_e.nnz), "transiciones_totales": int(P_t.nnz)},
        "fraccion_pares_con_misma_marca": empates,
        "pagerank": {"iteraciones_spark": len(historia), "diferencia_max_con_referencia": diferencia},
        "segundos_entrenamiento": round(time.time() - inicio, 1),
    }
    guardar_modelo(dir_modelo, peliculas, ids, {"estricta": (C_e, P_e, pr_e), "total": (C_t, P_t, pr_t)},
                   popularidad, metadatos)
    informar(f"Modelo guardado en {dir_modelo} ({metadatos['segundos_entrenamiento']} s).")
    return metadatos


def guardar_modelo(dir_modelo, peliculas, ids, variantes, popularidad, metadatos):
    """Todo se escribe desde el driver con SciPy, NumPy y pandas (sin winutils, sin pickle)."""
    dir_modelo = Path(dir_modelo)
    dir_modelo.mkdir(parents=True, exist_ok=True)
    (dir_modelo / "metadatos.json").unlink(missing_ok=True)   # se escribe al final: marca de "completo"
    for nombre, (C, P, pr) in variantes.items():
        sp.save_npz(dir_modelo / f"conteos_{nombre}.npz", C)
        sp.save_npz(dir_modelo / f"transicion_{nombre}.npz", P)
        np.save(dir_modelo / f"pagerank_{nombre}.npy", pr, allow_pickle=False)
    np.save(dir_modelo / "popularidad.npy", popularidad, allow_pickle=False)

    indice = pd.Series(np.arange(len(ids)), index=ids)
    catalogo = peliculas[["movieId", "title", "genres"]].copy()
    faltan = np.setdiff1d(ids, catalogo["movieId"].to_numpy())
    if len(faltan):
        extra = pd.DataFrame({"movieId": faltan, "title": [f"Película {i}" for i in faltan], "genres": ""})
        catalogo = pd.concat([catalogo, extra], ignore_index=True)
    catalogo["indice"] = catalogo["movieId"].map(indice).fillna(-1).astype(int)
    catalogo.to_csv(dir_modelo / "catalogo.csv", index=False, encoding="utf-8")
    (dir_modelo / "metadatos.json").write_text(
        json.dumps(metadatos, indent=2, ensure_ascii=False), encoding="utf-8")
