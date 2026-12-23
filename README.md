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

Medida con 20 000 captchas nuevos, no usados para entrenar ni para elegir el modelo: **99.98 %** de captchas completos acertados (4 fallos) con `model/model.onnx`. Solo vale para captchas de este generador y con estos caracteres.

### Entrena tu modelo

Primero asegúrate de tener Python 3.10 instalado (lo requiere TensorFlow 2.10) localmente, después clona el repo.

```bash
git clone git@github.com:wasmake/myfaces-captcha-ai-model.git
```

Ahora instala los paquetes requeridos.

```bash
pip install -r requirements.txt
```

Genera las imágenes extra. Este modelo se entrenó con `dataset/` más 90 000 imágenes adicionales, que no están en el repo por su tamaño (más de 1 GB). Necesitas Java y el `generator.jar` de [myfaces-captcha-generator](https://github.com/danielgatis/myfaces-captcha-generator/tree/master/dist). Los dos números tras la carpeta son la proporción de textos con letras repetidas y de textos muy anchos o muy estrechos, que son los casos difíciles.

```bash
java -Djava.awt.headless=true -cp generator.jar GenerateDataset.java 2000 dataset-val 0 0 102 dataset
```

```bash
java -Djava.awt.headless=true -cp generator.jar GenerateDataset.java 50000 dataset-extra 0.4 0 103 dataset dataset-val
```

Entrena tu modelo. Este proceso es intensivo y podría tomar horas en terminar.

```bash
python train.py
```

Después, el ajuste fino: genera más textos muy anchos o estrechos, cambia en `configs.py` `learning_rate` a `3e-4` y `train_epochs` a `8`, y continúa desde el modelo anterior.

```bash
java -Djava.awt.headless=true -cp generator.jar GenerateDataset.java 40000 dataset-extra 0.2 0.6 202 dataset dataset-val dataset-extra
```

```bash
INIT_MODEL=model/model.h5 python train.py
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
