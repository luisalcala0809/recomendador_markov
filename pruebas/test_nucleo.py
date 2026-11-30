"""Las pruebas de run_tests() del cuaderno, convertidas a pytest."""
import numpy as np
import pytest
import scipy.sparse as sp

from recomendador import grafo
from recomendador.bloom import FiltroBloom, fpr_teorica

BETA = 0.85
JUGUETE = [((0, 1), 2), ((0, 2), 2), ((1, 2), 1), ((2, 0), 1), ((2, 3), 1)]   # el 3 es un dead end
IDS = np.arange(4)


def autovector_exacto():
    _, P = grafo.matriz_markov(JUGUETE, IDS)
    G = P.toarray()
    G[3, :] = 1 / 4
    G = BETA * G + (1 - BETA) / 4
    w, v = np.linalg.eig(G.T)
    exacto = np.real(v[:, np.argmax(np.real(w))])
    return exacto / exacto.sum(), P


def test_conteo_mapreduce(sc):
    obtenido = dict(grafo.contar_transiciones(sc.parallelize([[1, 2, 3], [1, 2, 4]])).collect())
    assert obtenido == {(1, 2): 2, (2, 3): 1, (2, 4): 1}


def test_conteo_estricto_ignora_empates(sc):
    secuencias = sc.parallelize([[(1, 10), (2, 10), (3, 11)], [(2, 5), (3, 9)]])
    obtenido = dict(grafo.contar_transiciones(secuencias, grafo.pares_estrictos).collect())
    assert obtenido == {(2, 3): 2}


def test_poda_por_conteo_minimo(sc):
    rdd = sc.parallelize([[1, 2, 3], [1, 2, 4]])
    assert dict(grafo.contar_transiciones(rdd, minimo=2).collect()) == {(1, 2): 2}


def test_normalizacion_rdd_igual_a_scipy(sc):
    C, P = grafo.matriz_markov(JUGUETE, IDS)
    P_rdd = grafo.matriz_dispersa(*grafo.recoger_tripletas(grafo.normalizar_rdd(sc.parallelize(JUGUETE))), IDS)
    assert np.allclose(P.toarray(), P_rdd.toarray())


def test_distribucion_estacionaria():
    P3 = sp.csr_matrix(np.array([[.5, .5, 0], [.25, .5, .25], [0, .5, .5]]))
    r, _ = grafo.pagerank_potencias(P3, beta=1.0, tol=1e-14)
    assert np.allclose(r, [.25, .5, .25], atol=1e-9)


def test_pagerank_potencias_contra_autovector():
    exacto, P = autovector_exacto()
    r, _ = grafo.pagerank_potencias(P)
    assert np.allclose(r, exacto, atol=1e-9)


def test_pagerank_spark_contra_autovector(sc):
    exacto, _ = autovector_exacto()
    aristas = grafo.normalizar_rdd(sc.parallelize(JUGUETE))
    r, _ = grafo.pagerank_spark(aristas, IDS, particiones=1)
    assert np.allclose(r, exacto, atol=1e-6)


def test_caminata_aleatoria():
    exacto, P = autovector_exacto()
    visitas = grafo.caminata_aleatoria(P, caminantes=50000, pasos=200, descarte=30)
    assert np.abs(visitas - exacto).max() < 0.01


def test_bloom_sin_falsos_negativos_y_fpr():
    n = 1000
    m, k = FiltroBloom.tamano_para(n, 0.01)
    filtro = FiltroBloom(m, k)
    elementos = range(0, 2 * n, 2)
    for x in elementos:
        filtro.agregar(x)
    assert all(x in filtro for x in elementos)
    falsos = np.mean([x in filtro for x in range(2 * n + 1, 2 * n + 20001, 2)])
    assert falsos < 3 * fpr_teorica(n, m, k) + 1e-3


@pytest.mark.parametrize("n", [1, 2, 7, 50])
def test_bloom_pequeno_sin_falsos_negativos(n):
    filtro = FiltroBloom(*FiltroBloom.tamano_para(n, 0.01))
    for x in range(n):
        filtro.agregar(np.int64(x * 37))
    assert all(x * 37 in filtro for x in range(n))
