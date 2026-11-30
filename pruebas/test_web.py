"""Interfaz web con el modelo real (se omite si todavía no se ha entrenado)."""
import pytest

from recomendador import config

pytestmark = pytest.mark.skipif(not (config.DIR_MODELO / "metadatos.json").exists(),
                                reason="no hay modelo entrenado")


def app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(config.RAIZ / "app_web.py"), default_timeout=60).run()
    assert not at.exception
    return at


def test_agregar_recomendar_y_quitar():
    at = app()
    at.text_input(key="texto").set_value("the matrix").run()
    at.button(key="agregar").click().run()
    assert not at.exception
    matrix = at.session_state["vistas"][0]
    assert sum(m.value.startswith("**") for m in at.markdown) == config.K_DEFECTO
    at.slider(key="k").set_value(8).run()
    assert sum(m.value.startswith("**") for m in at.markdown) == 8
    at.button(key=f"quitar_{matrix}").click().run()
    assert at.session_state["vistas"] == [] and not at.exception


def test_ambigua_no_preselecciona():
    at = app()
    at.text_input(key="texto").set_value("toy story").run()
    assert at.radio(key="opcion").value is None
    assert at.button(key="agregar").disabled
    assert at.session_state["vistas"] == []


def test_inexistente():
    at = app()
    at.text_input(key="texto").set_value("interstellar").run()
    assert not at.exception
    assert any("no está en el catálogo" in w.value for w in at.warning)
