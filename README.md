MyFaces Captcha AI Model
===

Modelo OCR que lee captchas de 5 caracteres de Apache MyFaces Tomahawk.

Basado en [BoxFactura/sat-captcha-ai-model](https://github.com/BoxFactura/sat-captcha-ai-model) (licencia MIT), con otro dataset.

### Dataset

`dataset/` contiene 10 000 imágenes PNG sintéticas de 290x81, creadas con [myfaces-captcha-generator](https://github.com/danielgatis/myfaces-captcha-generator). El nombre de cada archivo es su solución.

Caracteres usados: `23456789ABCDEFGHJKLMNPRTUVWXYdefhmnrt`. Se excluyeron los ambiguos.

`demos/` viene del proyecto original y **no funciona con este modelo**: usa imágenes de 160x60 y salida CTC.

### Modelo

- **Entrada:** `[1, 81, 290, 3]`, imagen BGR en float32 con valores de 0 a 255, sin normalizar.
- **Salida:** `[1, 5, 37]`, la probabilidad de cada carácter en cada una de las 5 posiciones. El texto es el carácter más probable de cada posición, según el orden de `vocab` en `model/configs.yaml`.

### Precisión

Medida con 10 000 captchas nuevos que no están en `dataset/`: **99.89 %** de captchas completos acertados (11 fallos) con `model/model.onnx`.

### Entrena tu modelo

Primero asegúrate de tener Python 3.10 instalado (lo requiere TensorFlow 2.10) localmente, después clona el repo.

```bash
git clone git@github.com:wasmake/myfaces-captcha-ai-model.git
```

Ahora instala los paquetes requeridos.

```bash
pip install -r requirements.txt
```

Genera las imágenes extra. Este modelo se entrenó con `dataset/` más 50 000 imágenes adicionales, que no están en el repo por su tamaño (unos 700 MB). Necesitas Java y el `generator.jar` de [myfaces-captcha-generator](https://github.com/danielgatis/myfaces-captcha-generator/tree/master/dist). El `0.4` fuerza letras repetidas en el 40 % de los textos, que son el caso difícil.

```bash
java -Djava.awt.headless=true -cp generator.jar GenerateDataset.java 2000 dataset-val 0 102 dataset
```

```bash
java -Djava.awt.headless=true -cp generator.jar GenerateDataset.java 50000 dataset-extra 0.4 103 dataset dataset-val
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
