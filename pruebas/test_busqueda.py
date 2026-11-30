import pandas as pd
import pytest

from recomendador import config, datos
from recomendador.busqueda import Buscador, cargar_alias, normalizar, separar_titulo

CATALOGO = pd.DataFrame(
    [(1, "Toy Story (1995)", "Animation"), (3114, "Toy Story 2 (1999)", "Animation"),
     (2571, "Matrix, The (1999)", "Action"), (29, "City of Lost Children, The (1995)", "Adventure"),
     (47, "Seven (Se7en) (1995)", "Crime"), (2324, "Life Is Beautiful (La Vita è bella) (1997)", "Comedy"),
     (364, "Lion King, The (1994)", "Animation"), (6, "Heat (1995)", "Action"),
     (901, "Hamlet (1990)", "Drama"), (902, "Hamlet (1996)", "Drama"),
     (903, "Amélie (Fabuleux destin d'Amélie Poulain, Le) (2001)", "Comedy")],
    columns=["movieId", "title", "genres"])


@pytest.fixture(scope="module")
def buscador():
    return Buscador(CATALOGO, alias={364: ["El rey león"]})


def ids(busqueda):
    return [c.movie_id for c in busqueda.coincidencias]


def test_normalizar():
    assert normalizar("  Amélie: ¡Schindler's  LIST! ") == "amelie schindlers list"


def test_separar_titulo_con_articulo_alternativo_y_anio():
    assert separar_titulo("Matrix, The (1999)") == (["The Matrix"], 1999)
    nombres, anio = separar_titulo("Life Is Beautiful (La Vita è bella) (1997)")
    assert (nombres, anio) == (["Life Is Beautiful", "La Vita è bella"], 1997)


@pytest.mark.parametrize("texto", ["matrix", "the matrix", "The Matrix", "MATRIX!!", "Matrix, The",
                                   "matrix (1999)", "matrix 1999", "matrx", "the matirx"])
def test_matrix_de_muchas_formas(buscador, texto):
    assert ids(buscador.buscar(texto))[0] == 2571


def test_exacta_unica_se_acepta(buscador):
    assert buscador.buscar("the matrix").segura.movie_id == 2571


@pytest.mark.parametrize("texto", ["toy stroy", "matrx"])
def test_error_de_escritura_nunca_se_acepta_solo(buscador, texto):
    b = buscador.buscar(texto)
    assert b.coincidencias and b.segura is None


def test_error_de_escritura_encuentra(buscador):
    assert set(ids(buscador.buscar("toy stroy"))) == {1, 3114}


@pytest.mark.parametrize("texto,esperados", [("toy story", {1, 3114}), ("hamlet", {901, 902})])
def test_ambiguedad_no_se_resuelve_sola(buscador, texto, esperados):
    b = buscador.buscar(texto)
    assert set(ids(b)) == esperados and b.segura is None


def test_filtro_por_anio(buscador):
    assert buscador.buscar("hamlet", anio=1996).segura.movie_id == 902
    assert buscador.buscar("hamlet (1990)").segura.movie_id == 901
    assert ids(buscador.buscar("hamlet 1996")) == [902]
    assert ids(buscador.buscar("matrix", anio=1990)) == []


@pytest.mark.parametrize("texto,esperado", [("se7en", 47), ("la vita e bella", 2324), ("amelie", 903),
                                            ("el rey leon", 364), ("rey león", 364),
                                            ("city of lost children", 29)])
def test_titulos_alternativos_tildes_y_alias(buscador, texto, esperado):
    assert ids(buscador.buscar(texto))[0] == esperado


@pytest.mark.parametrize("texto", ["interstellar", "qwertyuiop", "", "   ", "!!!"])
def test_pelicula_inexistente(buscador, texto):
    assert buscador.buscar(texto).coincidencias == []


def test_alias_apuntan_a_las_peliculas_correctas():
    """Comprueba alias_titulos.csv contra el catálogo real (se omite si no se ha descargado ml-1m)."""
    carpeta = config.DIR_DATOS / "ml-1m"
    if not (carpeta / "movies.dat").exists():
        pytest.skip("ml-1m no descargado")
    titulos = datos.leer_peliculas(carpeta).set_index("movieId")["title"]
    esperados = {364: "Lion King", 595: "Beauty and the Beast", 593: "Silence of the Lambs",
                 858: "Godfather, The", 1270: "Back to the Future (", 1387: "Jaws (", 586: "Home Alone (",
                 260: "Star Wars: Episode IV", 1198: "Raiders of the Lost Ark", 2762: "Sixth Sense",
                 919: "Wizard of Oz", 1035: "Sound of Music", 527: "Schindler", 2081: "Little Mermaid",
                 2324: "Life Is Beautiful", 1265: "Groundhog Day"}
    alias = cargar_alias(config.ARCHIVO_ALIAS)
    assert set(alias) == set(esperados)
    for movie_id, trozo in esperados.items():
        assert titulos[movie_id].startswith(trozo), (movie_id, titulos[movie_id])
