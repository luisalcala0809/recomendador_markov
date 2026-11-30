"""Motor de recomendación. Solo usa Python, NumPy, SciPy y pandas (sin Spark)."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config
from .bloom import FiltroBloom
from .busqueda import Buscador, cargar_alias, separar_titulo

TRANSICION, RESPALDO = "transicion", "respaldo"
MODOS = ("ultima", "combinada")


class ModeloNoEncontrado(Exception):
    pass


# ---------------- Núcleo puro (lo comparten la aplicación y la evaluación) ----------------
def pesos_por_antiguedad(vistas, modo, decaimiento):
    """vistas: índices en orden (la última es la más reciente). Devuelve [(indice, peso)]."""
    if modo not in MODOS:
        raise ValueError(f"Modo desconocido: {modo}")
    if not 0 < decaimiento <= 1:
        raise ValueError("El decaimiento debe estar en (0, 1].")
    if modo == "ultima":
        return [(vistas[-1], 1.0)] if vistas else []
    return [(i, decaimiento ** edad) for edad, i in enumerate(reversed(vistas))]


def candidatos_markov(P, anclas):
    """Combina las filas de P ponderadas. Devuelve índices ordenados por puntaje y sus puntajes."""
    anclas = [(i, w) for i, w in anclas if w > 0]
    if not anclas:
        return np.empty(0, dtype=int), np.empty(0)
    if len(anclas) == 1:
        s, e = P.indptr[anclas[0][0]], P.indptr[anclas[0][0] + 1]
        indices, valores = P.indices[s:e], P.data[s:e]
    else:
        filas = [i for i, _ in anclas]
        pesos = np.array([w for _, w in anclas])
        # Normaliza por el peso de las filas que tienen datos (no cambia el orden)
        con_datos = np.diff(P.indptr)[filas] > 0
        total = pesos[con_datos].sum() or 1.0
        v = sp.csr_matrix(pesos / total) @ P[filas]
        v.sort_indices()
        indices, valores = v.indices, v.data
    positivos = valores > 0
    indices, valores = indices[positivos], valores[positivos]
    orden = np.argsort(-valores, kind="stable")
    return indices[orden], valores[orden]


def top_k(candidatos, puntajes, orden_respaldo, visto, k):
    """Primero los candidatos de Markov y, si no alcanzan, el ranking global (PageRank).
    Devuelve [(indice, puntaje, origen)] sin repetidos y sin nada para lo que visto(i) sea cierto."""
    salida, elegidos = [], set()
    for fuente, origen in ((zip(candidatos, puntajes), TRANSICION),
                           (((j, 0.0) for j in orden_respaldo), RESPALDO)):
        for j, puntaje in fuente:
            if len(salida) == k:
                return salida
            j = int(j)
            if j not in elegidos and not visto(j):
                salida.append((j, float(puntaje), origen))
                elegidos.add(j)
    return salida


def filtro_de_vistas(indices, fpr=config.BLOOM_FPR, capacidad_minima=config.BLOOM_CAPACIDAD_MIN):
    filtro = FiltroBloom(*FiltroBloom.tamano_para(max(len(indices), capacidad_minima), fpr))
    for i in indices:
        filtro.agregar(i)
    return filtro


# ---------------- Resultados ----------------
@dataclass(frozen=True)
class Pelicula:
    movie_id: int
    titulo: str          # sin el año
    anio: int | None
    generos: str

    @property
    def etiqueta(self):
        return f"{self.titulo} ({self.anio})" if self.anio else self.titulo


@dataclass(frozen=True)
class Recomendacion:
    pelicula: Pelicula
    origen: str          # TRANSICION o RESPALDO
    puntaje: float
    razon: str


@dataclass
class Resultado:
    recomendaciones: list
    avisos: list
    modo: str


class Motor:
    def __init__(self, catalogo, conteos, transicion, pagerank, popularidad, metadatos, alias=None):
        """Las matrices y vectores se indexan por la columna `indice` del catálogo."""
        self.metadatos = metadatos
        self.C = conteos.tocsr()
        self.P = transicion.tocsr()
        self.P.sort_indices()
        self.pagerank = np.asarray(pagerank)
        self.orden_pagerank = np.argsort(-self.pagerank, kind="stable")
        self.salientes = np.asarray(self.C.sum(axis=1)).ravel()
        n = self.P.shape[0]
        self._indice = {}
        self._movie_id = np.zeros(n, dtype=np.int64)
        self._pelicula = {}
        for movie_id, titulo, generos, indice in zip(
                catalogo["movieId"], catalogo["title"], catalogo["genres"], catalogo["indice"]):
            movie_id, indice = int(movie_id), int(indice)
            nombres, anio = separar_titulo(str(titulo))
            # título principal tal cual, solo sin el año
            limpio = str(titulo).rsplit(f"({anio})", 1)[0].strip() if anio else str(titulo).strip()
            generos = "" if pd.isna(generos) or generos == "(no genres listed)" else str(generos)
            self._pelicula[movie_id] = Pelicula(movie_id, limpio, anio, generos.replace("|", ", "))
            if indice >= 0:
                self._indice[movie_id] = indice
                self._movie_id[indice] = movie_id
        pop = {int(self._movie_id[i]): int(p) for i, p in enumerate(popularidad)}
        self.buscador = Buscador(catalogo, alias, pop)

    @classmethod
    def cargar(cls, dir_modelo=config.DIR_MODELO, matriz="estricta", archivo_alias=config.ARCHIVO_ALIAS):
        dir_modelo = Path(dir_modelo)
        if matriz not in ("estricta", "total"):
            raise ValueError("matriz debe ser 'estricta' o 'total'")
        try:
            metadatos = json.loads((dir_modelo / "metadatos.json").read_text(encoding="utf-8"))
            catalogo = pd.read_csv(dir_modelo / "catalogo.csv", encoding="utf-8", keep_default_na=False)
            conteos = sp.load_npz(dir_modelo / f"conteos_{matriz}.npz")
            transicion = sp.load_npz(dir_modelo / f"transicion_{matriz}.npz")
            pagerank = np.load(dir_modelo / f"pagerank_{matriz}.npy", allow_pickle=False)
            popularidad = np.load(dir_modelo / "popularidad.npy", allow_pickle=False)
        except FileNotFoundError as error:
            raise ModeloNoEncontrado(
                f"No hay un modelo completo en {dir_modelo}. Entrénalo con: python -m recomendador entrenar"
            ) from error
        return cls(catalogo, conteos, transicion, pagerank, popularidad, metadatos, cargar_alias(archivo_alias))

    def pelicula(self, movie_id):
        return self._pelicula[int(movie_id)]

    def mensaje_no_encontrada(self, consulta):
        dataset = self.metadatos.get("dataset", "?")
        texto = f"«{consulta}» no está en el catálogo ({dataset}"
        if self.buscador.anio_maximo:
            texto += f", con películas hasta {self.buscador.anio_maximo}"
        texto += ")."
        if dataset == "ml-1m":
            texto += (" MovieLens 1M solo llega hasta el año 2000; para títulos más recientes entrena con "
                      "ml-latest-small o ml-25m.")
        return texto + " Los títulos están en inglés o en su idioma original."

    def nota_sin_exacta(self, busqueda):
        """Aclaración cuando hay candidatas pero ninguna coincide exactamente (o '')."""
        if any(c.nivel == 0 for c in busqueda.coincidencias):
            return ""
        texto = "Si no es ninguna de estas, puede que no esté en el catálogo"
        if self.metadatos.get("dataset") == "ml-1m":
            texto += " (MovieLens 1M solo llega hasta el año 2000)"
        return texto + "."

    def recomendar(self, vistas, k=config.K_DEFECTO, modo=config.MODO_DEFECTO,
                   decaimiento=config.DECAIMIENTO):
        """vistas: movieIds en el orden en que se vieron (la última es la más reciente)."""
        if not 1 <= k <= config.K_MAXIMO:
            raise ValueError(f"k debe estar entre 1 y {config.K_MAXIMO}.")
        vistas = [int(m) for m in vistas]
        if not vistas:
            raise ValueError("Indica al menos una película vista.")
        desconocidas = [m for m in vistas if m not in self._pelicula]
        if desconocidas:
            raise ValueError(f"movieId fuera del catálogo: {desconocidas}")
        # Si una película se repite, cuenta su aparición más reciente
        vistas = list(dict.fromkeys(reversed(vistas)))[::-1]

        avisos = []
        con_estado = [self._indice[m] for m in vistas if m in self._indice]
        for m in vistas:
            if m not in self._indice:
                avisos.append(f"No hay calificaciones de «{self._pelicula[m].etiqueta}»: no aporta señal.")
        anclas = pesos_por_antiguedad(con_estado, modo, decaimiento)
        for i, _ in anclas:
            if self.salientes[i] < config.UMBRAL_SENAL_DEBIL:
                n = int(self.salientes[i])
                avisos.append(
                    f"Señal débil: «{self._pelicula[int(self._movie_id[i])].etiqueta}» tiene solo {n} "
                    f"{'transición registrada' if n == 1 else 'transiciones registradas'}.")

        visto = filtro_de_vistas(con_estado).__contains__
        candidatos, puntajes = candidatos_markov(self.P, anclas)
        elegidas = top_k(candidatos, puntajes, self.orden_pagerank, visto, k)

        recomendaciones = []
        for j, puntaje, origen in elegidas:
            recomendaciones.append(Recomendacion(
                self._pelicula[int(self._movie_id[j])], origen, puntaje, self._razon(j, origen, anclas)))
        respaldo = [r.pelicula.etiqueta for r in recomendaciones if r.origen == RESPALDO]
        if respaldo:
            avisos.append(f"Vienen del respaldo por PageRank (no de transiciones): {'; '.join(respaldo)}.")
        if len(recomendaciones) < k:
            avisos.append(f"Solo hay {len(recomendaciones)} películas disponibles para recomendar.")
        return Resultado(recomendaciones, avisos, modo)

    def _razon(self, j, origen, anclas):
        if origen == RESPALDO:
            puesto = int(np.where(self.orden_pagerank == j)[0][0]) + 1
            return f"Respaldo: puesto {puesto} en importancia global (PageRank); no sale de lo que viste."
        # La película vista que más aporta al puntaje de j
        _, i, conteo = max((w * self.P[i, j], i, int(self.C[i, j])) for i, w in anclas)
        previa = self._pelicula[int(self._movie_id[i])].etiqueta
        sujeto = "1 usuario la calificó" if conteo == 1 else f"{conteo} usuarios la calificaron"
        return f"{sujeto} justo después de «{previa}»."
