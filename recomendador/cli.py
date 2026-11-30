"""Consola: modo directo y modo interactivo. Toda la lógica está en motor.py y busqueda.py."""
import argparse
import sys

from . import config
from .motor import MODOS, ModeloNoEncontrado, Motor

AYUDA_INTERACTIVO = """Comandos:
  <título>     busca y agrega una película vista (ej.: matrix, toy stroy, heat 1995)
  lista        muestra tus vistas en orden
  quitar N     quita la número N de la lista
  limpiar      vacía la lista
  recomendar   pide recomendaciones (o pulsa Enter)
  k N          cambia la cantidad (1 a 20)
  ayuda, salir"""


def _opcion(c, motor):
    p = motor.pelicula(c.movie_id)
    return f"{p.etiqueta} — {p.generos}" if p.generos else p.etiqueta


def elegir(motor, texto, anio=None, entrada=input, salida=print, preguntar=True):
    """Resuelve un texto a un movieId. Nunca adivina: si hay dudas, pregunta o devuelve None."""
    b = motor.buscador.buscar(texto, anio=anio)
    if not b.coincidencias:
        salida(motor.mensaje_no_encontrada(texto))
        return None
    segura = b.segura
    if segura:
        salida(f"«{texto}» → {motor.pelicula(segura.movie_id).etiqueta}")
        return segura.movie_id
    aproximada = b.coincidencias[0].nivel == 2
    salida(f"{'¿Quisiste decir' if aproximada else 'Coincidencias para'} «{texto}»{'?' if aproximada else ':'}")
    for n, c in enumerate(b.coincidencias, 1):
        salida(f"  {n}. {_opcion(c, motor)}")
    if b.total > len(b.coincidencias):
        salida(f"  ... y {b.total - len(b.coincidencias)} más; escribe un título más completo o agrega el año.")
    if motor.nota_sin_exacta(b):
        salida(motor.nota_sin_exacta(b))
    if not preguntar:
        return None
    while True:
        try:
            respuesta = entrada("Número (Enter si no es ninguna): ").strip()
        except EOFError:
            salida("")
            return None
        if not respuesta:
            return None
        if respuesta.isdigit() and 1 <= int(respuesta) <= len(b.coincidencias):
            return b.coincidencias[int(respuesta) - 1].movie_id
        salida(f"Escribe un número entre 1 y {len(b.coincidencias)}.")


def mostrar(motor, vistas, resultado, salida=print):
    salida("\nVistas (en orden): " + " → ".join(motor.pelicula(m).etiqueta for m in vistas))
    if len(vistas) > 1:
        salida("Se usa solo la última como punto de partida; las demás se excluyen."
               if resultado.modo == "ultima" else
               "Se combinan todas, con más peso para las más recientes.")
    salida(f"\n{len(resultado.recomendaciones)} recomendaciones:")
    for n, r in enumerate(resultado.recomendaciones, 1):
        salida(f"{n:2d}. {r.pelicula.etiqueta}  [{r.pelicula.generos or 'sin géneros'}]")
        salida(f"    {r.razon}")
    for aviso in resultado.avisos:
        salida(f"Aviso: {aviso}")
    salida("(«Después» se refiere al orden de las fechas de calificación, no al de visualización.)")


def interactivo(motor, k, modo, decaimiento, entrada=input, salida=print):
    vistas = []
    salida(f"Recomendador de películas ({motor.metadatos.get('dataset')}). Escribe una película que viste.")
    salida(AYUDA_INTERACTIVO)
    while True:
        try:
            linea = entrada("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            salida("")
            return 0
        orden, _, resto = linea.partition(" ")
        orden = orden.lower()
        if linea.lower() in ("salir", "exit"):
            return 0
        if linea.lower() == "ayuda":
            salida(AYUDA_INTERACTIVO)
        elif linea.lower() == "lista":
            for n, m in enumerate(vistas, 1):
                salida(f"  {n}. {motor.pelicula(m).etiqueta}")
            if not vistas:
                salida("  (vacía)")
        elif orden == "quitar" and resto.strip().isdigit():
            n = int(resto)
            if 1 <= n <= len(vistas):
                salida(f"Quitada: {motor.pelicula(vistas.pop(n - 1)).etiqueta}")
            else:
                salida("No hay una película con ese número.")
        elif linea.lower() == "limpiar":
            vistas.clear()
            salida("Lista vacía.")
        elif orden == "k" and resto.strip().isdigit():
            if 1 <= int(resto) <= config.K_MAXIMO:
                k = int(resto)
                salida(f"Cantidad: {k}")
            else:
                salida(f"La cantidad debe estar entre 1 y {config.K_MAXIMO}.")
        elif linea.lower() in ("", "recomendar"):
            if vistas:
                mostrar(motor, vistas, motor.recomendar(vistas, k, modo, decaimiento), salida)
            else:
                salida("Primero agrega al menos una película.")
        else:
            movie_id = elegir(motor, linea, entrada=entrada, salida=salida)
            if movie_id is not None:
                if movie_id in vistas:        # volver a agregarla la pone como la más reciente
                    vistas.remove(movie_id)
                vistas.append(movie_id)
                salida(f"Agregada: {motor.pelicula(movie_id).etiqueta} ({len(vistas)} en la lista). "
                       "Agrega otra o pulsa Enter para recomendar.")


def _cantidad(texto):
    k = int(texto)
    if not 1 <= k <= config.K_MAXIMO:
        raise argparse.ArgumentTypeError(f"debe estar entre 1 y {config.K_MAXIMO}")
    return k


def _decaimiento(texto):
    d = float(texto)
    if not 0 < d <= 1:
        raise argparse.ArgumentTypeError("debe estar en (0, 1]")
    return d


def construir_parser():
    comun = argparse.ArgumentParser(add_help=False)
    comun.add_argument("--modelo", default=str(config.DIR_MODELO), help="carpeta del modelo")
    comun.add_argument("-k", type=_cantidad, default=config.K_DEFECTO, help="cantidad (1-20)")
    comun.add_argument("--modo", choices=MODOS, default=config.MODO_DEFECTO)
    comun.add_argument("--decaimiento", type=_decaimiento, default=config.DECAIMIENTO)
    comun.add_argument("--matriz", choices=("estricta", "total"), default="estricta")

    p = argparse.ArgumentParser(prog="python -m recomendador", description="Recomendador de películas")
    sub = p.add_subparsers(dest="comando")
    r = sub.add_parser("recomendar", parents=[comun], help="recomienda a partir de películas vistas (en orden)")
    r.add_argument("peliculas", nargs="+")
    sub.add_parser("interactivo", parents=[comun], help="modo interactivo (por defecto)")
    b = sub.add_parser("buscar", parents=[comun], help="busca un título en el catálogo")
    b.add_argument("texto")
    b.add_argument("--anio", type=int)
    for nombre, ayuda in (("entrenar", "entrena y guarda el modelo (usa Spark)"),
                          ("evaluar", "mide la calidad sin fuga (usa Spark)")):
        s = sub.add_parser(nombre, help=ayuda)
        s.add_argument("--dataset", choices=config.DATASETS, default=config.DATASET)
        s.add_argument("--memoria", default=config.MEMORIA_SPARK, help="memoria de Spark, ej. 3g")
        if nombre == "entrenar":
            s.add_argument("--min-transiciones", type=int, default=config.MIN_TRANSITION_COUNT)
            s.add_argument("--modelo", default=str(config.DIR_MODELO))
    return p


def main(argv=None, entrada=input):
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(errors="replace")   # consolas de Windows sin UTF-8
    argv = sys.argv[1:] if argv is None else argv
    args = construir_parser().parse_args(argv or ["interactivo"])

    if args.comando == "entrenar":
        from .entrenamiento import entrenar
        entrenar(args.dataset, args.modelo, args.min_transiciones, args.memoria)
        return 0
    if args.comando == "evaluar":
        from .evaluacion import evaluar
        evaluar(args.dataset, args.memoria)
        return 0

    try:
        motor = Motor.cargar(args.modelo, args.matriz)
    except ModeloNoEncontrado as error:
        print(error, file=sys.stderr)
        return 1

    if args.comando == "interactivo":
        return interactivo(motor, args.k, args.modo, args.decaimiento, entrada=entrada)
    if args.comando == "buscar":
        b = motor.buscador.buscar(args.texto, anio=args.anio, limite=20)
        if not b.coincidencias:
            print(motor.mensaje_no_encontrada(args.texto))
            return 1
        for c in b.coincidencias:
            print(_opcion(c, motor))
        return 0

    preguntar = entrada is not input or sys.stdin.isatty()
    vistas, pendientes = [], []
    for texto in args.peliculas:
        movie_id = elegir(motor, texto, entrada=entrada, preguntar=preguntar)
        if movie_id is None:
            pendientes.append(texto)
        else:
            vistas.append(movie_id)
    if pendientes:
        print("\nNo se generaron recomendaciones. Sin resolver: " + ", ".join(f"«{t}»" for t in pendientes)
              + ". Escribe el título exacto, por ejemplo con el año: \"toy story (1995)\".")
        return 2
    mostrar(motor, vistas, motor.recomendar(vistas, args.k, args.modo, args.decaimiento))
    return 0
