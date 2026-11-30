"""MapReduce, cadena de Markov, PageRank y caminata aleatoria.

Las funciones que reciben un RDD usan solo sus métodos, así que este módulo
se puede importar sin tener PySpark instalado.
"""
from operator import add

import numpy as np
import scipy.sparse as sp


# ---------- MapReduce: conteo de transiciones ----------
def pares(secuencia):
    """MAP: de [t1, t2, t3] emite ((t1,t2),1), ((t2,t3),1)."""
    return [((a, b), 1) for a, b in zip(secuencia, secuencia[1:])]


def pares_estrictos(secuencia):
    """MAP estricto sobre [(pelicula, marca), ...]: ignora pares con la misma marca de tiempo."""
    return [((a[0], b[0]), 1) for a, b in zip(secuencia, secuencia[1:]) if a[1] != b[1]]


def contar_transiciones(rdd, mapa=pares, minimo=1):
    """REDUCE: suma por clave. reduceByKey aplica un combiner en cada partición."""
    c = rdd.flatMap(mapa).reduceByKey(add)
    return c.filter(lambda kv: kv[1] >= minimo) if minimo > 1 else c


def normalizar_rdd(conteos):
    """P(B|A) = C(A,B) / sum_X C(A,X), también como MapReduce (join por A). Devuelve (a, b, p)."""
    total = conteos.map(lambda kv: (kv[0][0], kv[1])).reduceByKey(add)
    return (conteos.map(lambda kv: (kv[0][0], (kv[0][1], kv[1]))).join(total)
            .map(lambda kv: (kv[0], kv[1][0][0], kv[1][0][1] / kv[1][1])))


def _particion_a_arreglos(filas):
    filas = list(filas)
    if filas:
        origen, destino, valor = zip(*filas)
        yield (np.array(origen, dtype=np.int64), np.array(destino, dtype=np.int64),
               np.array(valor, dtype=np.float64))


def recoger_tripletas(rdd):
    """Trae un RDD de (a, b, valor) al driver como tres arreglos NumPy (gasta mucha menos
    memoria que una lista de millones de tuplas)."""
    trozos = rdd.mapPartitions(_particion_a_arreglos).collect()
    if not trozos:
        vacio = np.empty(0, dtype=np.int64)
        return vacio, vacio, np.empty(0)
    return tuple(np.concatenate(columna) for columna in zip(*trozos))


# ---------- Matrices dispersas ----------
def matriz_dispersa(origen, destino, valor, ids):
    """Matriz CSR n x n; la fila/columna i corresponde a ids[i] (ids ordenado)."""
    n = len(ids)
    filas = np.searchsorted(ids, origen)
    columnas = np.searchsorted(ids, destino)
    M = sp.csr_matrix((valor, (filas, columnas)), shape=(n, n))
    M.sort_indices()
    return M


def normalizar_filas(C):
    suma = np.asarray(C.sum(axis=1)).ravel()
    inversa = np.divide(1.0, suma, out=np.zeros_like(suma, dtype=float), where=suma > 0)
    P = sp.csr_matrix(sp.diags(inversa) @ C)
    P.sort_indices()
    return P


def matriz_markov(conteos, ids):
    """conteos: lista de ((a,b),c). Devuelve (C, P)."""
    origen = np.array([a for (a, _), _ in conteos], dtype=np.int64)
    destino = np.array([b for (_, b), _ in conteos], dtype=np.int64)
    valor = np.array([c for _, c in conteos], dtype=np.float64)
    C = matriz_dispersa(origen, destino, valor, np.asarray(ids))
    return C, normalizar_filas(C)


# ---------- PageRank: power iteration (referencia) ----------
def pagerank_potencias(P, beta=0.85, tol=1e-12, max_iter=300):
    n = P.shape[0]
    PT = P.T.tocsr()
    sin_salida = np.asarray(P.sum(axis=1)).ravel() == 0   # dead ends: reparten su masa uniforme
    r = np.full(n, 1.0 / n)
    historia = []
    for _ in range(max_iter):
        nuevo = beta * (PT @ r + r[sin_salida].sum() / n) + (1 - beta) / n
        d = float(np.abs(nuevo - r).sum())
        historia.append(d)
        r = nuevo
        if d < tol:
            break
    return r, historia


# ---------- PageRank distribuido (Spark RDD) ----------
def pagerank_spark(aristas, ids, beta=0.85, tol=1e-7, max_iter=100, particiones=2):
    """PageRank como multiplicación matriz-vector en MapReduce. aristas: RDD de (a, b, p).

    El vector r cabe en memoria y se difunde (broadcast) a los mappers; cada iteración es
    una fase Map (aportes r[a]*p) y una Reduce (suma por destino). Evita los `join`, que en
    Windows son muy lentos porque cada tarea abre un proceso de Python nuevo.
    """
    sc = aristas.context
    ids = [int(i) for i in ids]
    n = len(ids)
    posicion = {m: i for i, m in enumerate(ids)}
    enlaces = (aristas.map(lambda e: (e[0], (e[1], e[2])))
               .groupByKey(particiones).mapValues(list).cache())
    r = np.full(n, 1.0 / n)
    historia = []
    for _ in range(max_iter):
        difundido = sc.broadcast({m: float(r[i]) for m, i in posicion.items()})
        sumas = (enlaces
                 .flatMap(lambda kv, b=difundido: [(d, b.value[kv[0]] * p) for d, p in kv[1]])
                 .reduceByKey(add, particiones).collect())
        difundido.unpersist()
        recibido = np.zeros(n)
        for m, s in sumas:
            recibido[posicion[m]] = s
        perdida = 1.0 - recibido.sum()                     # masa que se "pierde" en dead ends
        nuevo = beta * (recibido + perdida / n) + (1 - beta) / n
        d = float(np.abs(nuevo - r).sum())
        historia.append(d)
        r = nuevo
        if d < tol:
            break
    enlaces.unpersist()
    return r, historia


# ---------- Caminata aleatoria con teletransportación ----------
def caminata_aleatoria(P, beta=0.85, caminantes=20000, pasos=300, descarte=50, semilla=42):
    rng = np.random.default_rng(semilla)
    n = P.shape[0]
    indptr, indices = P.indptr, P.indices
    acumulada = np.empty(len(P.data))
    for r in range(n):
        s, e = indptr[r], indptr[r + 1]
        if e > s:
            c = np.cumsum(P.data[s:e])
            c[-1] = 1.0
            acumulada[s:e] = c
    grado = np.diff(indptr)
    claves = np.repeat(np.arange(n), grado) + acumulada     # monótono: la fila r ocupa (r, r+1]
    posicion = rng.integers(0, n, caminantes)
    visitas = np.zeros(n)
    for t in range(pasos):
        sigue = (rng.random(caminantes) < beta) & (grado[posicion] > 0)
        siguiente = rng.integers(0, n, caminantes)          # por defecto: salto uniforme
        f = np.where(sigue)[0]
        if len(f):
            u = 1.0 - rng.random(len(f))
            siguiente[f] = indices[np.searchsorted(claves, posicion[f] + u, side="left")]
        posicion = siguiente
        if t >= descarte:
            visitas += np.bincount(posicion, minlength=n)
    return visitas / visitas.sum()
