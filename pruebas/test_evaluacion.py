"""La partición no debe filtrar el objetivo al entrenamiento."""
import numpy as np

from recomendador import grafo
from recomendador.evaluacion import aciertos, es_estricto, intervalo, partir, recomendador_markov

SECUENCIA = [(1, 10), (2, 20), (3, 30), (4, 40), (5, 40)]


def test_particion_de_prueba_y_validacion():
    assert partir(SECUENCIA, 1) == (SECUENCIA[:4], (5, 40))
    assert partir(SECUENCIA, 2) == (SECUENCIA[:3], (4, 40))      # la última no se usa al validar


def test_estricto():
    assert not es_estricto(SECUENCIA, 1)      # 4 y 5 comparten marca
    assert es_estricto(SECUENCIA, 2)


def test_entrenar_sin_la_ultima_no_ve_el_objetivo():
    historial, objetivo = partir(SECUENCIA, 1)
    conteos = dict(grafo.pares_estrictos(historial))
    assert (historial[-1][0], objetivo[0]) not in conteos


def test_aciertos_y_exclusion_de_vistas():
    _, P = grafo.matriz_markov([((0, 1), 5), ((0, 2), 3), ((0, 3), 1)], np.arange(4))
    f = recomendador_markov(P, np.array([0, 1, 2, 3]))
    assert f([1, 0], 3) == [2, 3]          # 1 y 0 ya vistas
    tabla = aciertos([([1, 0], 3)], f, ks=(1, 2))
    assert tabla.tolist() == [[0.0, 1.0]]


def test_intervalo():
    media, semiancho = intervalo([1, 0, 1, 0])
    assert media == 0.5 and abs(semiancho - 1.96 * 0.5 / 2) < 1e-12
