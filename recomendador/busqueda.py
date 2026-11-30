"""Búsqueda de títulos: sin tildes ni puntuación, formato MovieLens, alias y errores de escritura."""
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import OSA

# Artículos que MovieLens mueve al final: "Matrix, The"
ARTICULOS = ("the", "a", "an", "la", "le", "les", "l'", "il", "lo", "el", "los", "las",
             "der", "die", "das", "un", "une", "una", "het", "de", "en", "det", "den")
_ANIO_FINAL = re.compile(r"\s*\((\d{4})(?:[-–]\d{0,4})?\)\s*$")
_PARENTESIS_FINAL = re.compile(r"\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*$")
_ARTICULO_FINAL = re.compile(r"^(.*),\s*(" + "|".join(ARTICULOS) + r")$", re.IGNORECASE)
_PREFIJO_AKA = re.compile(r"^\s*(a\.?k\.?a\.?)\s+", re.IGNORECASE)

# Niveles de coincidencia (menor = mejor)
EXACTA, PARCIAL, APROXIMADA = 0, 1, 2


def normalizar(texto):
    """Minúsculas, sin tildes ni puntuación, espacios simples."""
    texto = unicodedata.normalize("NFKD", str(texto))
    texto = "".join(c for c in texto if not unicodedata.combining(c)).lower()
    texto = texto.replace("&", " and ")
    texto = re.sub(r"['’`´.]", "", texto)
    texto = re.sub(r"[^\w]+|_", " ", texto)
    return " ".join(texto.split())


def _reordenar_articulo(titulo):
    m = _ARTICULO_FINAL.match(titulo.strip())
    if not m:
        return titulo.strip()
    resto, articulo = m.group(1), m.group(2)
    separador = "" if articulo.endswith("'") else " "
    return f"{articulo}{separador}{resto}"


def separar_titulo(titulo):
    """'City of Lost Children, The (Cité des enfants perdus, La) (1995)'
    -> (['The City of Lost Children', 'La Cité des enfants perdus'], 1995)"""
    anio = None
    m = _ANIO_FINAL.search(titulo)
    if m:
        anio = int(m.group(1))
        titulo = titulo[:m.start()]
    alternativos = []
    while True:
        m = _PARENTESIS_FINAL.search(titulo)
        if not m or m.start() == 0:
            break
        alternativos.insert(0, _PREFIJO_AKA.sub("", m.group(1)))
        titulo = titulo[:m.start()]
    return [_reordenar_articulo(t) for t in [titulo] + alternativos if t.strip()], anio


def _sin_articulo(clave):
    partes = clave.split(" ", 1)
    if len(partes) == 2 and partes[0] in ARTICULOS:
        return partes[1]
    return clave


@dataclass(frozen=True)
class Coincidencia:
    movie_id: int
    titulo: str          # título tal como aparece en MovieLens
    anio: int | None
    generos: str
    nivel: int           # EXACTA, PARCIAL o APROXIMADA
    puntaje: float


@dataclass
class Busqueda:
    consulta: str
    anio: int | None
    coincidencias: list
    total: int           # cuántas hubo antes de recortar la lista

    @property
    def segura(self):
        """La única película que se puede aceptar sin preguntar: coincidencia exacta y
        ninguna otra candidata exacta o parcial. En cualquier otro caso decide la persona."""
        buenas = [c for c in self.coincidencias if c.nivel <= PARCIAL]
        if len(buenas) == 1 and buenas[0].nivel == EXACTA:
            return buenas[0]
        return None


def cargar_alias(ruta):
    ruta = Path(ruta)
    if not ruta.exists():
        return {}
    tabla = pd.read_csv(ruta, comment="#", encoding="utf-8-sig")
    alias = {}
    for movie_id, nombre in zip(tabla["movieId"], tabla["alias"]):
        if pd.notna(movie_id) and pd.notna(nombre):
            alias.setdefault(int(movie_id), []).append(str(nombre))
    return alias


def _token_parecido(token, palabra):
    if token == palabra:
        return True
    if len(token) < 4 or token.isdigit():
        return False
    return fuzz.ratio(token, palabra) >= 80 or OSA.distance(token, palabra) <= 1


class Buscador:
    def __init__(self, catalogo, alias=None, popularidad=None):
        """catalogo: DataFrame movieId, title, genres. popularidad: dict movieId -> usuarios."""
        alias = alias or {}
        popularidad = popularidad or {}
        self._peliculas = []
        for movie_id, titulo, generos in zip(catalogo["movieId"], catalogo["title"], catalogo["genres"]):
            movie_id = int(movie_id)
            nombres, anio = separar_titulo(str(titulo))
            claves = []
            for nombre in nombres + alias.get(movie_id, []):
                clave = normalizar(nombre)
                for c in (clave, _sin_articulo(clave)):
                    if c and c not in claves:
                        claves.append(c)
            self._peliculas.append((movie_id, str(titulo), anio, "" if pd.isna(generos) else str(generos),
                                    claves, popularidad.get(movie_id, 0)))
        anios = [p[2] for p in self._peliculas if p[2]]
        self.anio_maximo = max(anios) if anios else None

    @staticmethod
    def _evaluar(consulta, consulta_corta, claves):
        """(nivel, puntaje) de la mejor clave, o None."""
        if consulta in claves or consulta_corta in claves:
            return EXACTA, 100.0
        mejor = None
        tokens = consulta_corta.split()
        for clave in claves:
            palabras = clave.split()
            # todas las palabras escritas están en el título (la última puede estar a medias)
            completas = all(t in palabras for t in tokens[:-1])
            ultima = tokens[-1]
            if completas and (ultima in palabras
                              or (len(ultima) >= 3 and any(p.startswith(ultima) for p in palabras))):
                candidato = (PARCIAL, fuzz.ratio(consulta_corta, clave))
            else:
                global_ = fuzz.ratio(consulta_corta, clave)
                pegado = fuzz.ratio(consulta_corta.replace(" ", ""), clave.replace(" ", ""))
                if max(global_, pegado) >= 80:
                    candidato = (APROXIMADA, max(global_, pegado))
                elif all(any(_token_parecido(t, p) for p in palabras) for t in tokens):
                    candidato = (APROXIMADA, global_)
                else:
                    continue
            if mejor is None or (candidato[0], -candidato[1]) < (mejor[0], -mejor[1]):
                mejor = candidato
        return mejor

    def _buscar(self, texto, anio):
        consulta = normalizar(texto)
        if not consulta:
            return []
        consulta_corta = _sin_articulo(consulta)
        resultados = []
        for movie_id, titulo, anio_p, generos, claves, pop in self._peliculas:
            if anio is not None and anio_p != anio:
                continue
            r = self._evaluar(consulta, consulta_corta, claves)
            if r:
                resultados.append((r[0], -r[1], -pop, titulo,
                                   Coincidencia(movie_id, titulo, anio_p, generos, r[0], r[1])))
        resultados.sort(key=lambda x: x[:4])
        coincidencias = [x[4] for x in resultados]
        # Si hay coincidencias directas, las aproximadas solo estorban
        directas = [c for c in coincidencias if c.nivel <= PARCIAL]
        return directas or coincidencias

    def buscar(self, texto, anio=None, limite=10):
        """Acepta el año como argumento, entre paréntesis ('heat (1995)') o al final ('heat 1995')."""
        texto = str(texto).strip()
        m = _ANIO_FINAL.search(texto)
        if m and m.start() > 0:
            anio = anio or int(m.group(1))
            texto = texto[:m.start()]
        # 'Matrix, The' escrito a la manera de MovieLens
        texto = _reordenar_articulo(texto)
        encontrados = self._buscar(texto, anio)
        if anio is None:
            m = re.search(r"^(.*\S)\s+((?:19|20)\d\d)$", texto)
            # 'matrix 1999': solo se interpreta como año si el texto completo no es un título
            if m and not any(c.nivel <= PARCIAL for c in encontrados):
                con_anio = self._buscar(m.group(1), int(m.group(2)))
                if con_anio:
                    texto, anio, encontrados = m.group(1), int(m.group(2)), con_anio
        return Busqueda(texto, anio, encontrados[:limite], len(encontrados))
