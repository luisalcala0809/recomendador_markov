"""Motor y consola sobre un modelo pequeño construido a mano (sin Spark)."""
import numpy as np
import pandas as pd
import pytest

from recomendador import cli, grafo
from recomendador.entrenamiento import guardar_modelo
from recomendador.motor import RESPALDO, TRANSICION, ModeloNoEncontrado, Motor

IDS = np.array([10, 20, 30, 40, 50, 60])
PELICULAS = pd.DataFrame({
    "movieId": [10, 20, 30, 40, 50, 60, 70],
    "title": ["Alfa (1990)", "Beta (1991)", "Gamma (1992)", "Delta (1993)", "Epsilon (1994)",
              "Zeta (1995)", "Sin Datos (1996)"],
    "genres": ["Drama"] * 7})
CONTEOS = [((10, 20), 30), ((10, 30), 10), ((20, 40), 25), ((20, 50), 5), ((30, 10), 3)]
PAGERANK = np.array([.05, .10, .15, .20, .22, .28])          # orden: 60, 50, 40, 30, 20, 10


@pytest.fixture(scope="module")
def carpeta(tmp_path_factory):
    ruta = tmp_path_factory.mktemp("modelo")
    C, P = grafo.matriz_markov(CONTEOS, IDS)
    guardar_modelo(ruta, PELICULAS, IDS, {"estricta": (C, P, PAGERANK), "total": (C, P, PAGERANK)},
                   np.array([60, 50, 40, 30, 20, 10]), {"dataset": "ml-1m"})
    return ruta


@pytest.fixture(scope="module")
def motor(carpeta, tmp_path_factory):
    return Motor.cargar(carpeta, archivo_alias=tmp_path_factory.mktemp("a") / "no_existe.csv")


def ids(resultado):
    return [r.pelicula.movie_id for r in resultado.recomendaciones]


def test_artefactos_sin_pickle(carpeta):
    nombres = {p.name for p in carpeta.iterdir()}
    assert {"transicion_estricta.npz", "pagerank_estricta.npy", "popularidad.npy",
            "catalogo.csv", "metadatos.json"} <= nombres
    assert not [n for n in nombres if n.endswith((".pkl", ".pickle"))]


def test_orden_por_probabilidad_y_razon(motor):
    r = motor.recomendar([10], k=2)
    assert ids(r) == [20, 30]
    assert r.recomendaciones[0].razon == "30 usuarios la calificaron justo después de «Alfa»." \
        .replace("«Alfa»", "«Alfa (1990)»")
    assert r.recomendaciones[0].puntaje == pytest.approx(0.75)


def test_respaldo_completa_en_orden_de_pagerank(motor):
    r = motor.recomendar([10], k=5)
    assert ids(r) == [20, 30, 60, 50, 40]
    assert [x.origen for x in r.recomendaciones] == [TRANSICION] * 2 + [RESPALDO] * 3
    assert all(x.razon.startswith("Respaldo") for x in r.recomendaciones[2:])
    assert any("respaldo por PageRank" in a for a in r.avisos)


def test_sin_transiciones_todo_es_respaldo_y_avisa(motor):
    r = motor.recomendar([60], k=3)
    assert ids(r) == [50, 40, 30]
    assert all(x.origen == RESPALDO for x in r.recomendaciones)
    assert any("Señal débil" in a for a in r.avisos)


def test_senal_debil_segun_umbral(motor):
    assert any("solo 3 transiciones" in a for a in motor.recomendar([30], k=1).avisos)
    assert not any("Señal débil" in a for a in motor.recomendar([10], k=1).avisos)


@pytest.mark.parametrize("modo", ["ultima", "combinada"])
@pytest.mark.parametrize("vistas", [[10], [10, 20], [20, 10, 30], [60, 50, 40], [10, 10, 20, 10]])
def test_k_resultados_sin_duplicados_ni_vistas(motor, modo, vistas):
    for k in (1, 3, 5, 20):
        r = motor.recomendar(vistas, k=k, modo=modo)
        disponibles = len(set(IDS) - set(vistas))
        assert len(r.recomendaciones) == min(k, disponibles)
        assert len(set(ids(r))) == len(ids(r))
        assert not set(ids(r)) & set(vistas)


def test_ultima_usa_la_mas_reciente(motor):
    assert ids(motor.recomendar([10, 20], k=2, modo="ultima")) == [40, 50]
    assert ids(motor.recomendar([20, 10], k=1, modo="ultima")) == [30]


def test_combinada_pondera_por_antiguedad(motor):
    # 10 -> 20 (.75), 30 (.25) ; 20 -> 40 (.83), 50 (.17)
    r = motor.recomendar([10, 20], k=3, modo="combinada", decaimiento=0.9)
    assert ids(r) == [40, 30, 50]
    r = motor.recomendar([10, 20], k=3, modo="combinada", decaimiento=0.1)
    assert ids(r) == [40, 50, 30]
    assert "Alfa" in r.recomendaciones[2].razon and "Beta" in r.recomendaciones[0].razon


def test_pelicula_sin_calificaciones(motor):
    r = motor.recomendar([70], k=2)
    assert ids(r) == [60, 50] and any("No hay calificaciones" in a for a in r.avisos)


@pytest.mark.parametrize("vistas,k", [([10], 0), ([10], 21), ([], 5), ([999], 5)])
def test_entradas_invalidas(motor, vistas, k):
    with pytest.raises(ValueError):
        motor.recomendar(vistas, k=k)


def test_modelo_ausente(tmp_path):
    with pytest.raises(ModeloNoEncontrado):
        Motor.cargar(tmp_path)


def test_consola_directa(carpeta, capsys):
    assert cli.main(["recomendar", "alfa", "beta", "-k", "2", "--modo", "ultima",
                     "--modelo", str(carpeta)]) == 0
    salida = capsys.readouterr().out
    assert "1. Delta (1993)" in salida and "2. Epsilon (1994)" in salida


def test_consola_combina_por_defecto(carpeta, capsys):
    assert cli.main(["recomendar", "alfa", "beta", "-k", "2", "--modelo", str(carpeta)]) == 0
    salida = capsys.readouterr().out
    assert "Se combinan todas" in salida and "1. Delta (1993)" in salida and "2. Gamma (1992)" in salida


def test_consola_directa_no_adivina(carpeta, capsys):
    codigo = cli.main(["recomendar", "gama", "--modelo", str(carpeta)], entrada=lambda _: "")
    salida = capsys.readouterr().out
    assert codigo == 2 and "¿Quisiste decir" in salida and "recomendaciones:" not in salida


def test_consola_interactiva_agregar_quitar(carpeta, capsys):
    guion = iter(["alfa", "gama", "1", "quitar 2", "lista", "k 1", "", "salir"])
    assert cli.main(["interactivo", "--modelo", str(carpeta)], entrada=lambda _: next(guion)) == 0
    salida = capsys.readouterr().out
    assert "Quitada: Gamma (1992)" in salida and "1. Beta (1991)" in salida


def test_el_uso_diario_no_importa_spark(carpeta):
    import subprocess
    import sys
    from recomendador import config
    codigo = ("import sys; from recomendador import cli, motor; motor.Motor.cargar(sys.argv[1]); "
              "assert 'pyspark' not in sys.modules")
    subprocess.run([sys.executable, "-c", codigo, str(carpeta)], check=True, cwd=config.RAIZ)
