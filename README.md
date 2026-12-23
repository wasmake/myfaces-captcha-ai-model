MyFaces Captcha AI Model
===

Modelo OCR que lee captchas de 5 y 6 caracteres de Apache MyFaces Tomahawk.

Basado en [BoxFactura/sat-captcha-ai-model](https://github.com/BoxFactura/sat-captcha-ai-model) (licencia MIT), con otro dataset.

### Dataset

`dataset/` contiene 10 000 imágenes PNG sintéticas de 290x81, creadas con [myfaces-captcha-generator](https://github.com/danielgatis/myfaces-captcha-generator). El nombre de cada archivo es su solución.

Son solo textos de 5 caracteres sin ambiguos y con otra fuente. El modelo actual no usa estas imágenes: se entrenó con 240 000 captchas de 5 y 6 caracteres con el alfabeto completo del generador (60 caracteres; nunca emite `0` ni `a`), dos tercios con la fuente de los captchas reales y el resto con otras fuentes.

`demos/` viene del proyecto original y **no funciona con este modelo**: usa imágenes de 160x60 y salida CTC.

### Cómo responde el modelo

El modelo **no siempre da una respuesta**. Si no puede leer el captcha con seguridad, lo indica para que pidas otro en lugar de enviar un texto erróneo.

`predict(imagen)` devuelve:

| Resultado | Significado | Qué hacer |
|---|---|---|
| `"PrfGF"` | Lectura fiable | Enviar el texto |
| `None` | No es fiable | Pedir un captcha **nuevo** y repetir |

Devuelve `None` en cualquiera de estos casos:

1. **Hay una letra cortada.** El generador no comprueba si el texto cabe, y con 6 letras anchas la última puede quedar fuera por la derecha. El modelo lo marca con `_`: `zmedT_` significa que leyó `zmedT` y que la siguiente letra está cortada. El `_` nunca forma parte de la solución.
2. **No está seguro.** La confianza es la del carácter menos seguro, de 0 a 1, y tiene que llegar a `MIN_CONFIDENCE` (0.9). Si la subes, se equivoca menos pero pide más captchas.
3. **Lee menos de 5 caracteres.** El generador nunca hace textos tan cortos.

Volver a leer la misma imagen da siempre el mismo resultado: hay que pedir una nueva.

#### Reintentos en Python

`solve()` ya hace los reintentos. Solo tienes que pasarle una función que obtenga un captcha nuevo como imagen BGR de OpenCV:

```python
import cv2
from mltu.configs import BaseModelConfigs
from inferenceModel import ImageToWordModel, solve

configs = BaseModelConfigs.load("model/configs.yaml")
model = ImageToWordModel("model/model.onnx", configs.vocab)

def new_captcha():
    path = download_captcha()  # tu código: pide un captcha nuevo y lo guarda
    return cv2.imread(path)

text = solve(model, new_captcha, attempts=5)
if text is None:
    ...  # ningún intento fue fiable: avisa o prueba más tarde
```

Si pides captchas nuevos en la misma sesión, envía siempre el texto del **último** que obtuviste.

Para saber por qué se rechazó una imagen, usa `read()`, que devuelve la lectura sin filtrar y su confianza:

```python
text, confidence = model.read(image)  # ("zmedT_", 0.99)
```

#### En otros lenguajes

- **Entrada:** `[1, 81, 290, 3]`, imagen BGR en float32 con valores de 0 a 255, sin normalizar. El modelo endereza las letras por dentro, así que hay que darle la imagen original.
- **Salida:** `[1, 6, 62]`, la probabilidad de cada clase en cada una de las 6 posiciones. Las clases 0 a 60 siguen el orden de `vocab` en `model/configs.yaml`, que incluye `_`. La clase 61 significa "sin carácter".

```text
texto = "", confianza = 1
para cada una de las 6 posiciones:
    clase = la de mayor probabilidad
    confianza = mínimo(confianza, probabilidad de esa clase)
    si clase < 61: texto += vocab[clase]

si texto contiene "_" o tiene menos de 5 caracteres o confianza < 0.9:
    pedir un captcha nuevo y repetir (con un máximo de intentos)
si no:
    enviar texto
```

### Precisión

Medido con captchas que no usó para entrenar:

| Captchas | Pide otro | Aciertos cuando responde |
|---|---|---|
| 20 000 generados, con el texto completo | 2.2 % | 99.99 % (1 fallo de 19 555) |
| 90 reales | 3 de 90 | 87 de 87 |
| 3000 generados, con una letra cortada | 98.8 % | Los otros 35 cuentan como fallo |

72 de los 90 reales sirvieron para reproducir la fuente, así que la prueba más limpia son los otros 18: respondió 17 y acertó los 17. Los textos de los captchas reales se leyeron a mano.

Con el generador original, cerca del 4 % de los captchas tienen una letra cortada.

`MIN_CONFIDENCE` permite elegir entre pedir menos captchas y equivocarse menos (en los 20 000 completos):

| `MIN_CONFIDENCE` | Pide otro | Fallos |
|---|---|---|
| 0.8 | 1.3 % | 6 de 19 731 |
| **0.9** | 2.2 % | 1 de 19 555 |
| 0.95 | 3.5 % | 0 de 19 292 |

Si el texto de 5 letras llega justo hasta el borde, es imposible saber si hay una sexta letra fuera de la imagen. En esos casos también pide otro.

**Límite importante:** el generador pide Arial y, si no está instalada, Java usa otra fuente. El modelo está ajustado a la de los captchas reales, que se parece a Lucida Sans. Con una fuente distinta puede fallar más.

### Entrena tu modelo

Primero asegúrate de tener Python 3.10 instalado (lo requiere TensorFlow 2.10) localmente, después clona el repo.

```bash
git clone git@github.com:wasmake/myfaces-captcha-ai-model.git
```

Ahora instala los paquetes requeridos.

```bash
pip install -r requirements.txt
```

Genera las imágenes. No están en el repo por su tamaño (unos 3.5 GB). Necesitas Java 16 o posterior y el `generator.jar` de [myfaces-captcha-generator](https://github.com/danielgatis/myfaces-captcha-generator/tree/master/dist).

Crea antes `fonts.tsv` con las fuentes que quieras usar, una por línea y con tabuladores: peso, variación de tamaño y ruta del archivo. Las fuentes no se incluyen en el repo.

```text
1	0.02	/ruta/a/fuente-normal.ttf
1	0.02	/ruta/a/fuente-negrita.ttf
```

Los tres números tras la carpeta son la proporción de textos con una letra cortada, con letras repetidas y con letras muy anchas o estrechas. En los nombres de archivo, `_` marca la letra cortada.

```bash
java -Djava.awt.headless=true -cp generator.jar GenerateDataset.java 5000 dataset-val 0.1 0 0 502 fonts.tsv
```

```bash
java -Djava.awt.headless=true -cp generator.jar GenerateDataset.java 240000 dataset-extra 0.1 0.2 0.3 504 fonts.tsv dataset-val
```

Entrena tu modelo. Este proceso es intensivo y podría tomar horas en terminar.

```bash
python train.py dataset-extra
```

Una vez terminado, podrás verificar el resultado de tu modelo.

```bash
python inferenceModel.py dataset-val
```

#### Siguientes pasos

1. Afina tu modelo incluyendo más captchas en `dataset/`, asegúrate que el nombre del archivo sea la solución del captcha.
2. Ajusta los parámetros en `configs.py` para soportar diferentes captchas de distintas dimensiones.
3. Consume el modelo en tu lenguaje de preferencia mediante [Onnx Runtime](https://onnxruntime.ai/).

**Importante**: Al entrenar un nuevo modelo, además de generar el binario `model.onnx`, creará `model/configs.yaml`, de donde es necesario extraer el vocabulario para usarlo en tu implementación. `inferenceModel.py` sirve de ejemplo.

### Créditos

- **[Pylessons](https://pylessons.com/tensorflow-ocr-captcha)** • Por su excelente tutorial, que es la base de esta implementación.
- **[@eclipxe13](https://github.com/eclipxe13/)** • Por su ayuda al revisar y corregir la implementación de PHP.
