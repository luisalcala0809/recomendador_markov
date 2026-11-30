"""Evaluación sin fuga: partición temporal por usuario, evaluación estricta.

Prueba:      se entrena sin la última película de cada usuario y se predice esa película.
Validación:  se entrena sin las dos últimas y se predice la penúltima (solo para elegir el decaimiento).
Se ordena con las mismas funciones del motor de la aplicación.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config, datos, grafo
from .bloom import FiltroBloom
from .motor import candidatos_markov, filtro_de_vistas, pesos_por_antiguedad, top_k

KS = (1, 5, 10, 20)
DECAIMIENTOS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
MAX_USUARIOS = 10000


def partir(secuencia, apartar):
    """Separa una secuencia [(pelicula, marca), ...] en (historial, objetivo).
    apartar=1 -> prueba (objetivo = última); apartar=2 -> validación (objetivo = penúltima)."""
    corte = len(secuencia) - apartar
    return secuencia[:corte], secuencia[corte]


def es_estricto(secuencia, apartar):
    """El objetivo y la película anterior se calificaron en instantes distintos."""
    historial, objetivo = partir(secuencia, apartar)
    return historial[-1][1] != objetivo[1]


def intervalo(aciertos):
    """(media, semiancho del intervalo del 95 %) de una columna de aciertos 0/1 o de diferencias."""
    a = np.asarray(aciertos, dtype=float)
    return float(a.mean()), float(1.96 * a.std() / np.sqrt(len(a)))


def aciertos(casos, recomendar, ks=KS):
    """casos: [(historial_indices, objetivo)]; recomendar(historial, k) -> lista de índices."""
    tabla = np.zeros((len(casos), len(ks)))
    for u, (historial, objetivo) in enumerate(casos):
        mejores = recomendar(historial, max(ks))
        for c, k in enumerate(ks):
            tabla[u, c] = objetivo in mejores[:k]
    return tabla


def _bloom_del_cuaderno(historial):
    filtro = FiltroBloom(*FiltroBloom.tamano_para(len(historial), config.BLOOM_FPR))
    for i in historial:
        filtro.agregar(i)
    return filtro


def recomendador_global(orden, filtro=_bloom_del_cuaderno):
    def f(historial, k):
        visto = filtro(historial).__contains__
        return [j for j, _, _ in top_k([], [], orden, visto, k)]
    return f


def recomendador_markov(P, orden_respaldo, modo="ultima", decaimiento=1.0, filtro=_bloom_del_cuaderno):
    def f(historial, k):
        visto = filtro(historial).__contains__
        anclas = pesos_por_antiguedad(list(historial), modo, decaimiento)
        candidatos, puntajes = candidatos_markov(P, anclas)
        return [j for j, _, _ in top_k(candidatos, puntajes, orden_respaldo, visto, k)]
    return f


def desempate_del_cuaderno(P):
    """Copia de P con cada fila recorrida de mayor a menor columna.

    El cuaderno no ordenaba los índices tras `diags @ C`, y SciPy los deja descendentes: ese era,
    sin decirlo, su criterio de desempate entre probabilidades iguales. Solo sirve para diagnóstico.
    """
    Q = P.copy()
    for i in range(Q.shape[0]):
        s, e = Q.indptr[i], Q.indptr[i + 1]
        Q.indices[s:e] = P.indices[s:e][::-1]
        Q.data[s:e] = P.data[s:e][::-1]
    return Q


def _orden(valores):
    return np.argsort(-valores, kind="stable")


def _resumen(tabla):
    return {f"hit@{k}": dict(zip(("media", "ic95"), intervalo(tabla[:, c]))) for c, k in enumerate(KS)}


def _imprimir(titulo, filas, informar):
    informar(f"\n{titulo}")
    informar(f"{'Método':44s}" + "".join(f"{'hit@' + str(k):>16s}" for k in KS))
    for nombre, r in filas.items():
        informar(f"{nombre:44s}" + "".join(
            f"{100 * r[f'hit@{k}']['media']:8.2f} ± {100 * r[f'hit@{k}']['ic95']:4.2f} " for k in KS))


def evaluar(dataset=config.DATASET, memoria=config.MEMORIA_SPARK, dir_salida=config.DIR_RESULTADOS,
            informar=print):
    from . import entrenamiento as ent

    carpeta = datos.descargar(dataset)
    spark = ent.crear_spark(memoria)
    try:
        calificaciones = datos.leer_calificaciones_spark(spark, carpeta).cache()
        ids = np.array(sorted(r["movieId"] for r in calificaciones.select("movieId").distinct().collect()),
                       dtype=np.int64)
        secuencias = ent.preparar_secuencias(calificaciones).cache()
        n_usuarios = secuencias.count()
        indice = {int(m): i for i, m in enumerate(ids)}

        muestra = (secuencias.collect() if n_usuarios <= MAX_USUARIOS
                   else secuencias.takeSample(False, MAX_USUARIOS, config.SEED))
        muestra.sort(key=lambda kv: kv[0])

        matrices = {}
        for apartar in (1, 2):
            informar(f"Entrenando sin las últimas {apartar} película(s) por usuario (MapReduce)...")
            entreno = secuencias.map(lambda kv, a=apartar: kv[1][:len(kv[1]) - a]).cache()
            _, P_e, _ = ent.matrices_de(entreno, grafo.pares_estrictos, ids)
            matrices[apartar] = {"estricta": P_e}
            if apartar == 1:
                _, P_t, _ = ent.matrices_de(entreno.map(lambda s: [m for m, _ in s]), grafo.pares, ids)
                matrices[1]["total"] = P_t
                conteo = entreno.flatMap(lambda s: [(m, 1) for m, _ in s]).reduceByKey(lambda a, b: a + b)
                popularidad = np.zeros(len(ids))
                for m, c in conteo.collect():
                    popularidad[indice[m]] = c
            entreno.unpersist()
    finally:
        spark.stop()

    def casos(apartar, solo_estrictos=True):
        salida = []
        for _, s in muestra:
            if solo_estrictos and not es_estricto(s, apartar):
                continue
            historial, objetivo = partir(s, apartar)
            salida.append(([indice[m] for m, _ in historial], indice[objetivo[0]]))
        return salida

    P_t, P_e = matrices[1]["total"], matrices[1]["estricta"]
    pr_t = grafo.pagerank_potencias(P_t, config.BETA)[0]
    pr_e = grafo.pagerank_potencias(P_e, config.BETA)[0]
    orden_pop, orden_t, orden_e = _orden(popularidad), _orden(pr_t), _orden(pr_e)

    # ---- 1. Reproducción de la tabla del informe ----
    prueba = casos(1)
    metodos = {
        "Popularidad": recomendador_global(orden_pop),
        "PageRank global": recomendador_global(orden_t),
        "Markov (entrenado con todo)": recomendador_markov(P_t, orden_t),
        "Markov estricto": recomendador_markov(P_e, orden_t),
        "PageRank global (matriz estricta)": recomendador_global(orden_e),
        "Markov estricto (respaldo PR estricto)": recomendador_markov(P_e, orden_e),
        "Markov estricto (desempate del cuaderno)": recomendador_markov(desempate_del_cuaderno(P_e), orden_t),
    }
    informe = {n: _resumen(aciertos(prueba, f)) for n, f in metodos.items()}
    _imprimir(f"Evaluación estricta, {len(prueba):,} usuarios (porcentajes, ± IC 95 %)", informe, informar)

    todos = casos(1, solo_estrictos=False)
    inflada = {"Markov + PageRank (con empates)": _resumen(aciertos(todos, recomendador_markov(P_t, orden_t)))}
    _imprimir(f"Referencia NO estricta, {len(todos):,} usuarios (cifra inflada)", inflada, informar)

    # ---- 2. Varias películas contra solo la última ----
    validacion = casos(2)
    P_v = matrices[2]["estricta"]
    orden_v = _orden(grafo.pagerank_potencias(P_v, config.BETA)[0])
    informar(f"\nAjuste del decaimiento en validación ({len(validacion):,} usuarios)...")
    rejilla = {}
    for d in (None,) + DECAIMIENTOS:
        modo = "ultima" if d is None else "combinada"
        f = recomendador_markov(P_v, orden_v, modo, d or 1.0, filtro=filtro_de_vistas)
        t = aciertos(validacion, f)
        rejilla["ultima" if d is None else str(d)] = {"hit@5": float(t[:, 1].mean()),
                                                       "hit@10": float(t[:, 2].mean())}
        informar(f"  {'solo la última' if d is None else 'decaimiento ' + str(d):18s} "
                 f"hit@5 {100 * t[:, 1].mean():5.2f}  hit@10 {100 * t[:, 2].mean():5.2f}")
    mejor = max(DECAIMIENTOS, key=lambda d: (rejilla[str(d)]["hit@10"], rejilla[str(d)]["hit@5"]))

    ultima = aciertos(prueba, recomendador_markov(P_e, orden_e, "ultima", filtro=filtro_de_vistas))
    combinada = aciertos(prueba, recomendador_markov(P_e, orden_e, "combinada", mejor, filtro=filtro_de_vistas))
    comparacion = {"Solo la última": _resumen(ultima),
                   f"Combinada (decaimiento {mejor})": _resumen(combinada)}
    _imprimir(f"Prueba, mismos {len(prueba):,} usuarios", comparacion, informar)
    diferencia = {f"hit@{k}": dict(zip(("media", "ic95"), intervalo(combinada[:, c] - ultima[:, c])))
                  for c, k in enumerate(KS)}
    for k in (5, 10):
        d = diferencia[f"hit@{k}"]
        informar(f"Diferencia pareada hit@{k}: {100 * d['media']:+.2f} ± {100 * d['ic95']:.2f} puntos")
    mejora = diferencia["hit@10"]["media"] - diferencia["hit@10"]["ic95"] > 0
    recomendado = "combinada" if mejora else "ultima"
    informar(f"Modo recomendado por defecto: {recomendado}")

    resultado = {
        "dataset": dataset, "fecha": datetime.now().isoformat(timespec="seconds"),
        "usuarios_muestra": len(muestra), "usuarios_estrictos_prueba": len(prueba),
        "usuarios_estrictos_validacion": len(validacion),
        "informe": informe, "no_estricta": inflada, "usuarios_no_estricta": len(todos),
        "validacion": rejilla, "decaimiento_elegido": mejor, "comparacion": comparacion,
        "diferencia_pareada": diferencia, "modo_recomendado": recomendado,
    }
    dir_salida = Path(dir_salida)
    dir_salida.mkdir(parents=True, exist_ok=True)
    ruta = dir_salida / f"evaluacion_{dataset.replace('-', '_')}.json"
    ruta.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    informar(f"\nGuardado en {ruta}")
    return resultado
