# ¿Qué veo después? Recomendador de películas con cadenas de Markov

Proyecto final de Lógica y Representación III. Escribes las películas que viste y recibes una lista
corta y explicada de qué ver después, a partir de MovieLens.

- **Entrenamiento** (una vez): Spark prepara las secuencias, cuenta transiciones con MapReduce,
  normaliza y calcula PageRank. Guarda los artefactos en `modelo/`.
- **Uso diario**: consola o web. Carga los artefactos y no usa Spark.

## 1. Requisitos

| Para | Necesitas |
|---|---|
| Todo | Python 3.13 (es la versión probada) |
| Entrenar y evaluar | Java 17 (probado) o 21, y `JAVA_HOME` apuntando a él |
| Memoria | ML-1M: unos 4 GB libres para entrenar. Cierra el navegador si tienes poca RAM |
| Disco | Cerca de 1,1 GB: el entorno virtual ocupa 1 GB y los datos y el modelo unos 40 MB |

No se necesita instalar Spark, Hadoop ni `winutils`.

## 2. Instalación

Abre una terminal en la carpeta del proyecto.

### Windows (PowerShell)

```powershell
py -3.13 -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
python -m pip install -r requirements.txt
```

Si PowerShell no deja activar el entorno, usa directamente `.\.venv\Scripts\python.exe` en lugar de
`python`.

### Linux

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

En Linux los comandos son los mismos, pero la instalación en Linux **no se ha probado**.

## 3. Entrenamiento

```powershell
python -m recomendador entrenar
```

Descarga `ml-1m` en `data/` si no existe y guarda en `modelo/`:

| Archivo | Contenido |
|---|---|
| `conteos_estricta.npz`, `transicion_estricta.npz`, `pagerank_estricta.npy` | modelo que usa la aplicación |
| `conteos_total.npz`, `transicion_total.npz`, `pagerank_total.npy` | variante con empates (`--matriz total`) |
| `popularidad.npy` | usuarios por película |
| `catalogo.csv` | títulos, géneros e índice de cada película |
| `metadatos.json` | dataset, fecha, parámetros y tamaños |

No se usa `pickle`. Todo se escribe desde el *driver* con SciPy, NumPy y pandas.

**Estricta** significa que se ignoran los pares consecutivos con la misma marca de tiempo.

## 4. Uso

### Web

```powershell
streamlit run app_web.py
```

Se abre en `http://localhost:8501`. Escribe un título, elige la película, agrégala y repite. La lista se
puede reordenar y editar; la cantidad (1 a 20) y el modo se cambian en la barra lateral.

### Consola, modo directo

Las películas van **en el orden en que las viste**.

```powershell
python -m recomendador recomendar "matrix" "toy story (1995)" -k 5
```

Si un título es ambiguo (`"toy story"` coincide con dos películas) te pregunta cuál. Nunca elige por ti.
Sin terminal interactiva, muestra las opciones y termina con código 2.

Opciones: `-k 1..20`, `--modo ultima|combinada`, `--decaimiento 0..1`, `--matriz estricta|total`,
`--modelo CARPETA`.

### Consola, modo interactivo

```powershell
python -m recomendador
```

Comandos: escribe un título para agregarlo, `lista`, `quitar N`, `limpiar`, `k N`, Enter para recomendar,
`salir`.

### Buscar un título

```powershell
python -m recomendador buscar "star wars"
```

La búsqueda ignora mayúsculas, tildes y puntuación; entiende `Matrix, The (1999)` como `the matrix`;
considera los títulos alternativos entre paréntesis; tolera errores de escritura y acepta el año
(`heat 1995`, `heat (1995)` o `--anio 1995`).

### Nombres en español

`alias_titulos.csv` (`movieId,alias`) agrega nombres alternativos. Los títulos del catálogo no se
traducen. Los `movieId` del archivo de ejemplo se comprueban contra el catálogo en las pruebas; los
nombres en español son los de uso común y puedes corregirlos o ampliarlos.

## 5. Cómo decide

1. Combina las filas `P(siguiente | película)` de la matriz estricta de todas tus vistas; cada una pesa
   `0,7 ^ antigüedad` (modo `combinada`, por defecto). Con `--modo ultima` usa solo la última. Con una
   sola película ambos modos son iguales.
2. Descarta las vistas con un filtro de Bloom: nunca repite una vista; un falso positivo solo puede
   omitir una recomendación válida.
3. Si la fila no alcanza, completa con PageRank y lo indica.
4. Avisa cuando una película tiene menos de 20 transiciones salientes (señal débil).

La razón de cada resultado sale de los conteos: «N usuarios la calificaron justo después de X».
La marca de tiempo es la de la **calificación**, no la de visualización.

## 6. Pruebas

```powershell
python -m pytest pruebas
```

Las pruebas con Spark tardan uno o dos minutos en Windows. Las de la web se omiten si todavía no hay
modelo entrenado.

En la máquina de desarrollo (i5-210H, 16 GB, Windows 11) entrenar ML-1M tardó unos 4 minutos; la
evaluación tarda también varios minutos. Cargar el modelo toma 1,5 s.

## 7. Evaluación

```powershell
python -m recomendador evaluar
```

Entrena aparte **sin** la última película de cada usuario (y sin las dos últimas para elegir el
decaimiento). El modelo de la aplicación usa todos los datos y no se usa para medir. Los resultados se
guardan en `resultados/`.

### Resultados en ML-1M (medidos el 30/11/2026)

Evaluación estricta, 3.496 usuarios, porcentaje de aciertos ± intervalo del 95 %:

| Método | hit@1 | hit@5 | hit@10 | hit@20 |
|---|---|---|---|---|
| Popularidad | 0,69 ± 0,27 | 2,03 ± 0,47 | 3,86 ± 0,64 | 6,72 ± 0,83 |
| PageRank global | 0,63 ± 0,26 | 2,26 ± 0,49 | 4,09 ± 0,66 | 7,07 ± 0,85 |
| Markov entrenado con empates | 2,35 ± 0,50 | 7,69 ± 0,88 | 11,38 ± 1,05 | 16,25 ± 1,22 |
| **Markov estricto** (motor) | 2,72 ± 0,54 | 7,55 ± 0,88 | **10,44 ± 1,01** | 14,93 ± 1,18 |
| Markov estricto con el desempate del cuaderno | 2,92 ± 0,56 | 7,75 ± 0,89 | 11,07 ± 1,04 | 16,25 ± 1,22 |
| PageRank global de la matriz estricta | 0,31 ± 0,19 | 1,74 ± 0,43 | 3,23 ± 0,59 | 5,35 ± 0,75 |
| Markov estricto con respaldo PageRank estricto | 2,72 ± 0,54 | 7,55 ± 0,88 | 10,44 ± 1,01 | 14,96 ± 1,18 |

Sin evaluación estricta (6.040 usuarios, empates incluidos) sale 20,89 % en hit@10: una cifra inflada.

#### Por qué Markov estricto da 10,4 % y el informe dice 11,1 %

La única diferencia es el **orden entre probabilidades iguales**. En la matriz estricta hay muchos
conteos pequeños repetidos: el 76,9 % de los usuarios de prueba tiene un empate justo en el puesto 10.

- El motor ordena los empates por `movieId` ascendente.
- El cuaderno no ordenaba los índices después de `diags @ C`, y SciPy los deja de mayor a menor. Con
  esa regla se reproduce el informe (2,92 / 7,75 / 11,07 / 16,25).
- Ordenando los empates al azar (5 semillas), hit@10 queda entre 10,58 % y 11,04 %.

Es decir, el 11,1 % del informe es correcto para esa implementación, pero incluye alrededor de medio
punto que depende de un criterio arbitrario. Conviene mencionarlo en la sustentación. Las demás cifras
del informe (popularidad, PageRank, número de usuarios, 502.154 transiciones) coinciden.

Se comparó en **validación** (3.557 usuarios) si convenía cambiar el desempate. La regla se fijó antes:
solo se cambia si mejora hit@10 con el intervalo del 95 % de la diferencia pareada por encima de cero.

| Desempate (solo la última) | hit@10 | Diferencia frente al actual |
|---|---|---|
| `movieId` ascendente (actual) | 14,08 | |
| `movieId` descendente | 14,25 | +0,17 ± 0,57 |
| Popularidad | 14,11 | +0,03 ± 0,44 |
| PageRank | 14,11 | +0,03 ± 0,39 |

Ninguno cumple la regla, así que **se mantiene el actual**. En modo `combinada` los cuatro dan las mismas
cifras en hit@1, @5, @10 y @20 (17,80 en hit@10): para usuarios con historial largo los empates no
llegan a los primeros puestos. Con una o muy pocas películas en la lista sí pueden decidir qué aparece.
La ventaja del `movieId` descendente en la partición de prueba no se repite con claridad en validación.

#### Varias películas contra solo la última

El decaimiento se eligió en **validación** (penúltima película, 3.557 usuarios): 0,7. Después se midió
una vez en prueba, con los mismos 3.496 usuarios:

| Método | hit@5 | hit@10 |
|---|---|---|
| Solo la última | 7,52 ± 0,87 | 10,47 ± 1,01 |
| Combinada, decaimiento 0,7 | 8,90 ± 0,94 | 13,39 ± 1,13 |
| Diferencia pareada | +1,37 ± 0,75 | **+2,92 ± 0,90** |

La mejora se mantiene con otros criterios de desempate (entre +2,2 y +2,9 puntos en hit@10), así que
`combinada` con 0,7 es el modo por defecto. Con decaimiento 1 (todas pesan igual) empeora mucho: 7,51 %
en validación.

(La fila «solo la última» difiere en centésimas de la tabla anterior porque aquí se usa el filtro de
Bloom de la aplicación.)

## 8. Otros datasets

```powershell
python -m recomendador entrenar --dataset ml-latest-small
```

```powershell
python -m recomendador entrenar --dataset ml-25m --min-transiciones 2 --memoria 8g
```

`ml-latest-small` está probado: 100.836 calificaciones, 9.724 películas con datos y unos 5 minutos de
entrenamiento. Tiene títulos recientes (por ejemplo *Interstellar*), pero con solo 610 usuarios los
conteos son pequeños y las recomendaciones, menos fiables.

Cada entrenamiento **reemplaza** el contenido de `modelo/` (usa `--modelo OTRA_CARPETA` para conservar
ambos; la web siempre lee `modelo/`).

**`ml-25m` no se ha probado en este proyecto.** Estimaciones, no mediciones:

- Entrenamiento: reserva al menos 8 GB para Spark (`--memoria 8g`), 16 GB de RAM en la máquina o más, y
  varios GB de disco. En Windows puede tardar horas; Linux es preferible.
- Recomendación: cada transición guardada ocupa unos 20 bytes en memoria (probabilidad y conteo en
  formato disperso). 20 millones de transiciones serían unos 400 MB.
- `--min-transiciones 2` o más poda las transiciones raras y reduce ambas cosas.

Nunca se construyen estructuras densas de n × n.

## 9. Solución de problemas

| Problema | Qué hacer |
|---|---|
| `python` abre Microsoft Store | Usa `py -3.13` para crear el entorno y activa `.venv` |
| `No hay un modelo completo en ...` | Ejecuta `python -m recomendador entrenar` |
| `JAVA_HOME is not set` o error al iniciar Spark | Instala Java 17 y define `JAVA_HOME` |
| Aviso `Did not find winutils.exe` o `NativeCodeLoader` | Es normal en Windows; se puede ignorar |
| Entrenar es lento en Windows | PySpark abre un proceso de Python por tarea, de uno en uno; el antivirus lo empeora. Es de esperar que tarde varios minutos |
| `OutOfMemoryError` | Cierra programas o sube `--memoria` |
| `CERTIFICATE_VERIFY_FAILED` al descargar | La descarga ya añade las raíces de `certifi`. Si persiste, baja el zip desde grouplens.org con el navegador y descomprímelo en `data/` |
| El puerto 8501 está ocupado | `streamlit run app_web.py --server.port 8502` |

## 10. Conceptos del curso y dónde están

| Concepto | Archivo | Funciones |
|---|---|---|
| MapReduce: conteo de transiciones con *combiner* | `recomendador/grafo.py` | `pares`, `pares_estrictos`, `contar_transiciones` |
| Cadena de Markov: normalización por fila en MapReduce | `recomendador/grafo.py` | `normalizar_rdd`, `matriz_markov` |
| Preparación de secuencias con DataFrames | `recomendador/entrenamiento.py` | `preparar_secuencias` |
| PageRank distribuido (matriz-vector en MapReduce) | `recomendador/grafo.py` | `pagerank_spark` |
| PageRank por *power iteration* (referencia) | `recomendador/grafo.py` | `pagerank_potencias` |
| Caminata aleatoria y distribución estacionaria | `recomendador/grafo.py` | `caminata_aleatoria` |
| Filtro de Bloom | `recomendador/bloom.py` | `FiltroBloom` |
| Matrices dispersas y recomendación | `recomendador/motor.py` | `candidatos_markov`, `top_k`, `Motor` |
| Partición temporal y hit rate@k | `recomendador/evaluacion.py` | `partir`, `evaluar` |

**Cambio respecto al cuaderno:** `pagerank_spark` ya no usa `join` en cada iteración. El vector se
difunde (*broadcast*) y cada iteración hace una fase Map (aportes `r[a]·p`) y una Reduce (suma por
destino). El resultado es el mismo y se comprueba contra la referencia exacta; el motivo es que en
Windows cada tarea de PySpark cuesta cerca de un segundo.

## 11. Limitaciones

- La marca de tiempo es la de la calificación. Aun en la matriz estricta, en el borde entre dos tandas
  de calificaciones, cuál película queda última o primera depende del desempate por `movieId`.
- Modelo de primer orden: combinar filas no equivale a conocer la secuencia completa.
- Entre probabilidades iguales el orden es por `movieId`, un criterio arbitrario (ver resultados).
- Con ML-1M no hay películas posteriores a 2000.
- Un título de prueba por usuario y partición por usuario, no global en el tiempo.
