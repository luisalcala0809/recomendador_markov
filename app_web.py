"""Interfaz web local:  streamlit run app_web.py

Solo presenta datos: la búsqueda y la recomendación son las mismas de la consola (recomendador/).
"""
import re

import streamlit as st

from recomendador import config
from recomendador.motor import RESPALDO, ModeloNoEncontrado, Motor

st.set_page_config(page_title="¿Qué veo después?", page_icon=":material/movie:", layout="centered")


@st.cache_resource(show_spinner="Cargando el modelo...")
def cargar_motor():
    return Motor.cargar()


def md(texto):
    """Escapa caracteres de Markdown presentes en algunos títulos."""
    return re.sub(r"([\\`*_\[\]<>#$~|:])", r"\\\1", str(texto))


# ---------- Acciones sobre la lista de vistas ----------
def agregar(movie_id):
    vistas = st.session_state.vistas
    if movie_id in vistas:
        vistas.remove(movie_id)      # volver a agregarla la pone como la más reciente
    vistas.append(movie_id)
    st.session_state.texto = ""
    st.session_state.anio = None


def quitar(movie_id):
    st.session_state.vistas.remove(movie_id)


def mover(movie_id, paso):
    vistas = st.session_state.vistas
    i = vistas.index(movie_id)
    vistas[i], vistas[i + paso] = vistas[i + paso], vistas[i]


def limpiar():
    st.session_state.vistas = []


try:
    motor = cargar_motor()
except ModeloNoEncontrado as error:
    st.error(str(error))
    st.stop()

st.session_state.setdefault("vistas", [])

with st.sidebar:
    st.header("Opciones")
    k = st.slider("Cantidad de recomendaciones", 1, config.K_MAXIMO, config.K_DEFECTO, key="k")
    combinar = st.toggle("Combinar todas las vistas", value=config.MODO_DEFECTO == "combinada", key="combinar",
                         help="Apagado: se parte solo de la última película de la lista.")
    decaimiento = st.slider("Peso de las anteriores (decaimiento)", 0.1, 1.0, config.DECAIMIENTO, 0.05,
                            key="decaimiento", disabled=not combinar,
                            help="Cada película más antigua pesa este factor respecto a la siguiente.")
    st.caption(f"Modelo: {motor.metadatos.get('dataset')}, entrenado el "
               f"{str(motor.metadatos.get('fecha', '?'))[:10]}.")

st.title("¿Qué veo después?")
st.write("Escribe una película que hayas visto, tal como la recuerdes, y agrégala a tu lista.")

# ---------- Buscador ----------
col_texto, col_anio = st.columns([3, 1], vertical_alignment="bottom")
texto = col_texto.text_input("Película", key="texto", placeholder="matrix, toy stroy, el padrino...")
anio = col_anio.number_input("Año (opcional)", min_value=1880, max_value=2100, value=None, step=1, key="anio")

if texto.strip():
    busqueda = motor.buscador.buscar(texto, anio=int(anio) if anio else None)
    if not busqueda.coincidencias:
        st.warning(md(motor.mensaje_no_encontrada(texto)))
    else:
        segura = busqueda.segura
        if segura:
            pelicula = motor.pelicula(segura.movie_id)
            st.button(f"Agregar {md(pelicula.etiqueta)}", icon=":material/add:", type="primary",
                      key="agregar", on_click=agregar, args=(segura.movie_id,))
        else:
            aproximada = busqueda.coincidencias[0].nivel == 2
            etiquetas = {}
            for c in busqueda.coincidencias:
                p = motor.pelicula(c.movie_id)
                etiquetas[c.movie_id] = md(p.etiqueta) + (f" — {md(p.generos)}" if p.generos else "")
            # index=None: nada preseleccionado, la persona decide
            elegida = st.radio("¿Quisiste decir alguna de estas?" if aproximada else "Elige cuál viste",
                               list(etiquetas), format_func=etiquetas.get, index=None, key="opcion")
            st.button("Agregar la elegida", icon=":material/add:", type="primary", key="agregar",
                      disabled=elegida is None, on_click=agregar, args=(elegida,))
            if motor.nota_sin_exacta(busqueda):
                st.caption(md(motor.nota_sin_exacta(busqueda)))
            if busqueda.total > len(busqueda.coincidencias):
                st.caption(f"Hay {busqueda.total - len(busqueda.coincidencias)} coincidencias más: "
                           "escribe un título más completo o indica el año.")

# ---------- Lista de vistas ----------
st.subheader("Películas vistas")
vistas = st.session_state.vistas
if not vistas:
    st.info("Tu lista está vacía.")
    st.stop()

st.caption("En orden: la de abajo es la más reciente.")
for i, movie_id in enumerate(vistas):
    with st.container(border=True):
        nombre, subir, bajar, borrar = st.columns([8, 1, 1, 1], vertical_alignment="center")
        nombre.markdown(f"{i + 1}. {md(motor.pelicula(movie_id).etiqueta)}")
        subir.button("", icon=":material/arrow_upward:", key=f"subir_{movie_id}", help="Más antigua",
                     disabled=i == 0, on_click=mover, args=(movie_id, -1))
        bajar.button("", icon=":material/arrow_downward:", key=f"bajar_{movie_id}", help="Más reciente",
                     disabled=i == len(vistas) - 1, on_click=mover, args=(movie_id, 1))
        borrar.button("", icon=":material/delete:", key=f"quitar_{movie_id}", help="Quitar",
                      on_click=quitar, args=(movie_id,))
st.button("Vaciar lista", key="limpiar", on_click=limpiar)

# ---------- Recomendaciones ----------
resultado = motor.recomendar(vistas, k, "combinada" if combinar else "ultima", decaimiento)
st.subheader("Te recomendamos")
if len(vistas) > 1:
    st.caption("Se combinan todas tus vistas, con más peso para las más recientes." if combinar else
               "Se parte de la última de la lista; las demás solo se excluyen.")
for aviso in resultado.avisos:
    st.warning(md(aviso))
for n, r in enumerate(resultado.recomendaciones, 1):
    with st.container(border=True):
        st.markdown(f"**{n}. {md(r.pelicula.etiqueta)}**")
        st.caption(md(r.pelicula.generos or "Sin géneros"))
        if r.origen == RESPALDO:
            st.badge("Respaldo PageRank", icon=":material/info:", color="orange")
        st.write(md(r.razon))
st.caption("«Después» se refiere al orden de las fechas de calificación en MovieLens, no al de visualización.")
