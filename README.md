MyFaces Captcha AI Model
===

Modelo OCR que lee captchas de 5 y 6 caracteres de Apache MyFaces Tomahawk.

Basado en [BoxFactura/sat-captcha-ai-model](https://github.com/BoxFactura/sat-captcha-ai-model) (licencia MIT), con otro dataset.

### Dataset

`dataset/` contiene 10 000 imágenes PNG sintéticas de 290x81, creadas con [myfaces-captcha-generator](https://github.com/danielgatis/myfaces-captcha-generator). El nombre de cada archivo es su solución.

Son solo textos de 5 caracteres sin ambiguos. El modelo se entrenó además con 230 000 imágenes de 5 y 6 caracteres con el alfabeto completo del generador (60 caracteres; nunca emite `0` ni `a`).

`demos/` viene del proyecto original y **no funciona con este modelo**: usa imágenes de 160x60 y salida CTC.

### Modelo

- **Entrada:** `[1, 81, 290, 3]`, imagen BGR en float32 con valores de 0 a 255, sin normalizar.
- **Salida:** `[1, 6, 61]`, la probabilidad de cada carácter en cada una de las 6 posiciones, según el orden de `vocab` en `model/configs.yaml`. La clase 60, la última, significa "sin carácter": aparece al final de los textos de 5.

### Precisión

Medida con 20 000 captchas nuevos, no usados para entrenar ni para elegir el modelo:

| Captchas | Completos acertados |
|---|---|
| 5 caracteres | 99.91 % |
| 6 caracteres | 99.60 % |

Son captchas de `GenerateDataset.java`, que descarta los textos que no caben en la imagen. El generador original no lo comprueba y a veces corta la última letra: con sus textos de 6 caracteres, el modelo acierta el 97.45 %.

**Límite importante:** el generador pide Arial y, si no está instalada, Java usa otra fuente. Estas cifras son con la fuente Inter. Con otra fuente el modelo falla mucho más: en 10 captchas generados en otro equipo acertó 6.

### Entrena tu modelo

Primero asegúrate de tener Python 3.10 instalado (lo requiere TensorFlow 2.10) localmente, después clona el repo.

```bash
git clone git@github.com:wasmake/myfaces-captcha-ai-model.git
```

Ahora instala los paquetes requeridos.

```bash
pip install -r requirements.txt
```

Genera las imágenes extra. No están en el repo por su tamaño (unos 3.5 GB). Necesitas Java y el `generator.jar` de [myfaces-captcha-generator](https://github.com/danielgatis/myfaces-captcha-generator/tree/master/dist). Los dos números tras la carpeta son la proporción de textos con letras repetidas y de textos muy anchos o muy estrechos, que son los casos difíciles.

```bash
java -Djava.awt.headless=true -cp generator.jar GenerateDataset.java 5000 dataset-val 0 0 302 dataset
```

```bash
java -Djava.awt.headless=true -cp generator.jar GenerateDataset.java 230000 dataset-extra 0.2 0.3 303 dataset dataset-val
```

Entrena tu modelo. Este proceso es intensivo y podría tomar horas en terminar.

```bash
python train.py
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
