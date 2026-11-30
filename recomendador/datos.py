"""Descarga y lectura de MovieLens."""
import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from . import config

URL = "https://files.grouplens.org/datasets/movielens/{}.zip"


def _tiene_datos(carpeta):
    return any((carpeta / f).exists() for f in ("ratings.dat", "ratings.csv"))


def _contexto_tls():
    """Verificación TLS normal, sumando las raíces de Mozilla (certifi).

    Algunos Windows no tienen la raíz que usa files.grouplens.org. La verificación
    del certificado sigue activa.
    """
    contexto = ssl.create_default_context()
    try:
        import certifi
        contexto.load_verify_locations(certifi.where())
    except ImportError:
        pass
    return contexto


def descargar(nombre, dir_datos=config.DIR_DATOS):
    """Devuelve la carpeta del dataset; lo descarga solo si no existe."""
    if nombre not in config.DATASETS:
        raise ValueError(f"Dataset desconocido: {nombre}. Opciones: {', '.join(config.DATASETS)}")
    dir_datos = Path(dir_datos)
    carpeta = dir_datos / nombre
    if _tiene_datos(carpeta):
        return carpeta
    dir_datos.mkdir(parents=True, exist_ok=True)
    archivo = dir_datos / f"{nombre}.zip"
    if not archivo.exists():
        print(f"Descargando {URL.format(nombre)} ...")
        parcial = archivo.with_suffix(".part")
        with urllib.request.urlopen(URL.format(nombre), timeout=120, context=_contexto_tls()) as r, \
                open(parcial, "wb") as f:
            shutil.copyfileobj(r, f)
        parcial.replace(archivo)
    with zipfile.ZipFile(archivo) as z:
        z.extractall(dir_datos)
    if not _tiene_datos(carpeta):
        raise RuntimeError(f"El archivo {archivo} no contiene las calificaciones esperadas.")
    return carpeta


def leer_peliculas(carpeta):
    """DataFrame movieId, title, genres."""
    carpeta = Path(carpeta)
    if (carpeta / "movies.csv").exists():
        return pd.read_csv(carpeta / "movies.csv", encoding="utf-8")
    filas = []
    with open(carpeta / "movies.dat", encoding="latin-1") as f:    # ML-1M viene en latin-1
        for linea in f:
            partes = linea.rstrip("\r\n").split("::")
            if len(partes) == 3:
                filas.append((int(partes[0]), partes[1], partes[2]))
    return pd.DataFrame(filas, columns=["movieId", "title", "genres"])


def leer_calificaciones_spark(spark, carpeta):
    """DataFrame de Spark userId, movieId, timestamp (sin repetidos usuario-película)."""
    carpeta = Path(carpeta)
    esquema = "userId int, movieId int, rating float, timestamp long"
    if (carpeta / "ratings.dat").exists():
        df = spark.read.csv((carpeta / "ratings.dat").as_posix(), sep="::", schema=esquema)
    else:
        df = spark.read.csv((carpeta / "ratings.csv").as_posix(), header=True, schema=esquema)
    return df.select("userId", "movieId", "timestamp").dropna().dropDuplicates(["userId", "movieId"])
