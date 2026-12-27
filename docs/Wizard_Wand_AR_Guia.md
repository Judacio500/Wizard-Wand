# Wizard Wand AR v2 — Guía integral de desarrollo TinyML

Esta guía desarrolla la segunda versión de la varita interactiva, desde la adquisición de señales inerciales hasta la inferencia autónoma en ESP32-S3, la comunicación BLE y el banco de pruebas local FastAPI. Está basada en la guía del chat y en los contratos de interfaz acordados. Se han reemplazado los diagramas interactivos por explicaciones, tablas y diagramas de texto, y se ha consolidado la corrección de los conteos de parámetros. El firmware y el entrenamiento todavía deben probarse con el hardware y el nuevo dataset; las métricas y mensajes de ejemplo no son resultados experimentales.

## 0. Arquitectura y decisiones

- 16 hechizos, etiquetas internas 0–15 e IDs externos 1–16.
- MPU6050, seis canales: Ax, Ay, Az, Gx, Gy, Gz.
- 80 muestras por captura, ventana de 1.5 s, frecuencia nominal 53.333 Hz, periodo 18 750 µs.
- 40 capturas por clase inicialmente, 640 ventanas.
- Conv1D entrenada en TensorFlow/Keras, pesos Float32 exportados a `modelo_cnn.h`.
- Forward pass manual en C++ (sin TensorFlow Lite Micro).
- USB Serial para recolección, experimentación y banco de pruebas.
- BLE para la aplicación móvil, únicamente se notifican eventos si hay un cliente conectado y suscrito.
- Sin Wi-Fi en la varita ni audio en FastAPI.

```text
RECOLECCIÓN
MPU6050 → ESP32-S3 → USB Serial → Python/PySerial → CSV

ENTRENAMIENTO
CSV → Jupyter → normalización → CNN → evaluación → pesos .h

PRODUCTO FINAL
MPU6050 → ventana 80×6 → CNN embebida → argmax + 1
                                      ├─ USB Serial → puente → FastAPI → navegador
                                      └─ BLE NOTIFY → Unity/Cardboard (si hay suscripción)
```

La inferencia se realiza una sola vez. Los dos transportes son independientes; la aplicación web no es necesaria para la aplicación móvil. El puerto COM solo puede ser abierto por un consumidor a la vez (recolector, notebook, monitor o puente).

# Parte I — Entorno y organización

## 1. Instalar dependencias

Desde Git Bash, en la raíz del proyecto:

```bash
source front/front_wand/Scripts/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib seaborn scipy scikit-learn tensorflow notebook ipykernel pyserial fastapi uvicorn
python -m pip check
python -m ipykernel install --user --name wizard_wand --display-name "Python (Wizard Wand)"
python -c "import tensorflow as tf; print(tf.__version__); print(tf.reduce_sum(tf.ones((3,3))))"
```

No necesitamos CUDA: la red es suficientemente pequeña para entrenar en CPU. Mantén el venv en su ubicación original; si no funciona por haber sido copiado desde otra máquina, recréalo con Python 3.12 en lugar de moverlo.

## 2. Estructura del proyecto

```text
Wizard_Wand/
├── firmware_esp32/
│   ├── platformio.ini
│   ├── include/
│   │   ├── config.h
│   │   ├── imu.h
│   │   ├── cnn.h
│   │   ├── ble_wand.h
│   │   ├── modelo_cnn.h       # Generado en Jupyter
│   │   └── model_check.h      # Generado en Jupyter
│   └── src/main.cpp
├── ml_training/
│   ├── __init__.py
│   ├── spells.py
│   ├── serial_io.py
│   ├── recolectar.py
│   ├── entrenamiento.ipynb
│   ├── dataset_cnn.csv
│   └── modelos/
├── front/
│   ├── __init__.py
│   ├── front_wand/
│   ├── server.py
│   ├── puente_serial.py
│   └── index.html
├── mobile_ar_app/
├── hardware_visor/
└── docs/
```

Mueve `platformio.ini`, `src` e `include` a `firmware_esp32/`. Crea los `__init__.py` vacíos para poder ejecutar los scripts como módulos de Python. Conserva el dataset y modelo MLP originales como respaldo. No muevas el entorno virtual.

## 3. Tabla maestra: `ml_training/spells.py`

```python
SPELLS = (
    "Descendo", "Ascendio", "Incendio", "Aguamenti",
    "Wingardium Leviosa", "Expelliarmus", "Stupefy", "Expecto Patronum",
    "Avada Kedavra", "Arresto Momentum", "Herbivicus", "Specialis Revelio",
    "Flipendo", "Locomotor", "Lumos", "Nox",
)
NUM_CLASSES = len(SPELLS)
SAMPLES = 80
CHANNELS = 6
PERIOD_US = 18750
SAMPLE_RATE = 1_000_000 / PERIOD_US
AXES = ("ax", "ay", "az", "gx", "gy", "gz")
FEATURE_COLUMNS = [
    f"{axis}_{t:02d}"
    for t in range(SAMPLES)
    for axis in AXES
]
```

Este módulo centraliza la configuración y el orden de las clases. `FEATURE_COLUMNS` enumera las columnas en orden temporal: primero seis ejes de t=0, después seis ejes de t=1, etc. El mismo orden debe conservarse al reconstruir una matriz de 80×6 y al exportar pesos.

| Clase ML | ID BLE | Hechizo | Movimiento |
|---:|---:|---|---|
| 0 | 1 | Descendo | Bucle superior y descenso |
| 1 | 2 | Ascendio | Bucle inferior y ascenso |
| 2 | 3 | Incendio | Triángulo con gancho interior |
| 3 | 4 | Aguamenti | Arco ascendente |
| 4 | 5 | Wingardium Leviosa | Onda con latigazo final |
| 5 | 6 | Expelliarmus | Ángulo recto descendente |
| 6 | 7 | Stupefy | Diagonal descendente y horizontal |
| 7 | 8 | Expecto Patronum | Círculo amplio |
| 8 | 9 | Avada Kedavra | Relámpago descendente |
| 9 | 10 | Arresto Momentum | M |
| 10 | 11 | Herbivicus | h |
| 11 | 12 | Specialis Revelio | Espiral interior |
| 12 | 13 | Flipendo | Zigzag ascendente |
| 13 | 14 | Locomotor | 4 |
| 14 | 15 | Lumos | Recta ascendente |
| 15 | 16 | Nox | Recta descendente |

# Parte II — Firmware de adquisición

## 4. `firmware_esp32/platformio.ini`

```ini
[platformio]
default_envs = captura

[env]
platform = espressif32@6.10.0
board = esp32-s3-devkitc-1
framework = arduino
monitor_speed = 115200

[env:captura]
build_flags =
    -D WAND_CAPTURE=1

[env:final]
build_flags =
    -D WAND_CAPTURE=0

[env:verificacion]
build_flags =
    -D WAND_CAPTURE=0
    -D WAND_SELF_TEST=1
```

Los entornos de PlatformIO controlan qué código se compila mediante macros. `captura` excluye CNN y BLE; `final` incorpora ambos; `verificacion` añade una prueba numérica al arranque. La versión fijada de la plataforma utiliza una API BLE conocida de Arduino ESP32 2.x. Comprueba que la placa y la configuración USB de tu hardware coincidan con las del proyecto original; si usabas USB CDC nativo, conserva los flags correspondientes.

## 5. `firmware_esp32/include/config.h`

```cpp
#pragma once
#include <Arduino.h>

#ifndef WAND_CAPTURE
#define WAND_CAPTURE 1
#endif
#ifndef WAND_SELF_TEST
#define WAND_SELF_TEST 0
#endif

constexpr int PIN_SDA = 8;
constexpr int PIN_SCL = 9;
constexpr int PIN_BOTON = 4;
constexpr uint8_t MPU_ADDR = 0x68;
constexpr int SAMPLES = 80;
constexpr int CHANNELS = 6;
constexpr int NUM_CLASSES = 16;
constexpr uint32_t PERIOD_US = 18750;
constexpr uint32_t BAUD_RATE = 115200;
constexpr uint8_t STATE_IDLE = 0x00;
constexpr uint8_t STATE_CAPTURE = 0xFF;
```

`constexpr` establece constantes conocidas durante la compilación, que podemos utilizar como dimensiones de arreglos. El periodo se obtiene dividiendo 1.5 segundos entre 80: 0.01875 s. La primera muestra se toma en t=0, la última en t=1.48125 s, y la ventana termina en t=1.5 s. Mantener este periodo durante entrenamiento e inferencia es importante porque los kernels se desplazan sobre muestras, no sobre segundos absolutos.

## 6. Conexiones y orientación

| GY-521 | ESP32-S3 |
|---|---|
| VCC | 3V3 |
| GND | GND |
| SDA | GPIO 8 |
| SCL | GPIO 9 |
| AD0 | GND, si no está ya fijado a LOW |
| Pulsador | GPIO 4 y GND |

El pulsador se configura con pull-up interno: reposo HIGH, pulsación LOW. Se mantiene la orientación del contrato de hardware: +X hacia la punta, +Y hacia la izquierda del usuario, +Z hacia arriba. Verifica las marcas físicas del módulo. La CNN aprende respecto al sistema de referencia local; rotar el sensor después de entrenar cambia la distribución de las entradas.

## 7. Configuración y lectura del MPU6050

### Archivo: `firmware_esp32/include/imu.h` (primera parte)

```cpp
#pragma once
#include <Wire.h>
#include <esp_timer.h>
#include "config.h"

inline bool escribirRegistroMPU(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(reg);
    Wire.write(val);
    return Wire.endTransmission(true) == 0;
}

inline bool inicializarMPU() {
    Wire.begin(PIN_SDA, PIN_SCL);
    Wire.setClock(400000);
    Wire.setTimeOut(10);
    if (!escribirRegistroMPU(0x6B, 0x01)) return false;
    delay(100);
    return escribirRegistroMPU(0x6C, 0x00) &&
           escribirRegistroMPU(0x1A, 0x04) &&
           escribirRegistroMPU(0x19, 0x04) &&
           escribirRegistroMPU(0x1B, 0x10) &&
           escribirRegistroMPU(0x1C, 0x08);
}

inline int16_t leerInt16MPU() {
    uint16_t high = static_cast<uint8_t>(Wire.read());
    uint16_t low = static_cast<uint8_t>(Wire.read());
    return static_cast<int16_t>((high << 8) | low);
}

inline bool leerMuestraMPU(float (&dst)[CHANNELS]) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x3B);
    if (Wire.endTransmission(false) != 0) return false;
    uint8_t recibidos = Wire.requestFrom(
        MPU_ADDR, static_cast<uint8_t>(14), static_cast<uint8_t>(true)
    );
    if (recibidos != 14) {
        while (Wire.available()) Wire.read();
        return false;
    }
    int16_t rawAx = leerInt16MPU();
    int16_t rawAy = leerInt16MPU();
    int16_t rawAz = leerInt16MPU();
    leerInt16MPU(); // Temperatura descartada
    int16_t rawGx = leerInt16MPU();
    int16_t rawGy = leerInt16MPU();
    int16_t rawGz = leerInt16MPU();
    constexpr float ACC_SCALE = 1.0f / 8192.0f;
    constexpr float GYR_SCALE = (1.0f / 32.8f) * 0.0174532925199433f;
    dst[0] = rawAx * ACC_SCALE;
    dst[1] = rawAy * ACC_SCALE;
    dst[2] = rawAz * ACC_SCALE;
    dst[3] = rawGx * GYR_SCALE;
    dst[4] = rawGy * GYR_SCALE;
    dst[5] = rawGz * GYR_SCALE;
    return true;
}
```

### 7.1. Registros y comunicación I2C

`beginTransmission` selecciona la dirección del sensor. El primer byte enviado es la dirección del registro interno; el segundo es su nuevo valor. Un código de retorno cero indica éxito. Para lectura, `endTransmission(false)` conserva el bus para un repeated start y `requestFrom` obtiene los datos consecutivos. Si no llegan los 14 bytes, descartamos la lectura.

| Registro | Valor | Función |
|---|---|---|
| 0x6B | 0x01 | Despertar y elegir reloj PLL del giroscopio X |
| 0x6C | 0x00 | Habilitar todos los ejes |
| 0x1A | 0x04 | Filtro digital paso bajo (DLPF) |
| 0x19 | 0x04 | Divisor de frecuencia interna |
| 0x1B | 0x10 | Giroscopio ±1000 °/s |
| 0x1C | 0x08 | Acelerómetro ±4 g |

Mantener el sensor despierto evita introducir tiempos de arranque distintos entre capturas. El DLPF en esta configuración ofrece anchos de banda aproximados de 21 Hz (acelerómetro) y 20 Hz (giroscopio). Nyquist para nuestro muestreo es 26.67 Hz. Atenuar frecuencias superiores reduce aliasing, aunque no lo elimina; también suaviza movimientos muy rápidos. Comprueba el efecto con el piloto antes de fijar el dataset.

Con DLPF habilitado, la frecuencia interna del sensor es 1000/(1+4)=200 Hz. El microcontrolador toma muestras de sus registros a 53.33 Hz. Son dos frecuencias diferentes.

### 7.2. Reconstrucción de enteros y unidades

Se leen siete mediciones de dos bytes, empezando en 0x3B: tres aceleraciones, temperatura y tres velocidades angulares. El sensor entrega el byte alto antes del bajo. `(high << 8) | low` reconstruye los 16 bits; el cast a `int16_t` interpreta el signo (−32768 a 32767). Por ejemplo, 0x2000 = 8192.

- Aceleración: `raw / 8192` produce unidades g. Una lectura de 8192 corresponde aproximadamente a 1 g.
- Giroscopio: `raw / 32.8` produce grados por segundo. Multiplicar por π/180 convierte a rad/s.
- No integramos la aceleración ni calculamos coordenadas absolutas. El acelerómetro mide fuerza específica, incluyendo el efecto de la gravedad; el giroscopio mide velocidad angular.

## 8. Captura temporal (agregar a `imu.h`)

```cpp
inline void esperarHasta(int64_t objetivo) {
    while (true) {
        int64_t restante = objetivo - esp_timer_get_time();
        if (restante <= 0) return;
        if (restante > 2000) delay(1);
        else delayMicroseconds(static_cast<uint32_t>(restante));
    }
}

inline bool capturarVentana(float (&ventana)[SAMPLES][CHANNELS]) {
    const int64_t inicio = esp_timer_get_time();
    for (int t = 0; t < SAMPLES; t++) {
        int64_t objetivo = inicio + static_cast<int64_t>(t) * PERIOD_US;
        esperarHasta(objetivo);
        if (esp_timer_get_time() - objetivo > 4000) return false;
        if (!leerMuestraMPU(ventana[t])) return false;
        if (esp_timer_get_time() > objetivo + PERIOD_US) return false;
    }
    esperarHasta(inicio + static_cast<int64_t>(SAMPLES) * PERIOD_US);
    return true;
}
```

El buffer `float ventana[80][6]` ocupa 1920 bytes. Cada fila contiene los seis ejes en un instante. En vez de hacer `delay(18)` después de cada lectura (lo que acumularía el tiempo de I2C y otros retrasos), calculamos el objetivo absoluto `t0 + t * PERIOD_US`. `esp_timer_get_time` mide microsegundos. El sistema no es estrictamente determinista, de modo que rechazamos capturas con retrasos excesivos o errores I2C. No transmitimos los datos durante la adquisición.

## 9. Firmware inicial: `firmware_esp32/src/main.cpp`

```cpp
#include <Arduino.h>
#include "config.h"
#include "imu.h"

static float ventana[SAMPLES][CHANNELS];

void enviarVentanaSerial() {
    Serial.print("RAW");
    for (int t = 0; t < SAMPLES; t++) {
        for (int c = 0; c < CHANNELS; c++) {
            Serial.printf(",%.7f", ventana[t][c]);
        }
    }
    Serial.println();
}

void setup() {
    Serial.begin(BAUD_RATE);
    delay(800);
    pinMode(PIN_BOTON, INPUT_PULLUP);
    if (!inicializarMPU()) {
        Serial.println("ERROR,MPU6050");
        while (true) delay(500);
    }
    Serial.println("READY,CAPTURE");
}

void loop() {
    if (digitalRead(PIN_BOTON) != LOW) {
        delay(2);
        return;
    }
    delay(15); // Antirrebote
    if (digitalRead(PIN_BOTON) != LOW) return;
    Serial.println("STATE,255");
    if (capturarVentana(ventana)) enviarVentanaSerial();
    else Serial.println("ERROR,CAPTURE");
    while (digitalRead(PIN_BOTON) == LOW) delay(5);
    delay(30);
    Serial.println("STATE,0");
}
```

`setup` inicializa el hardware y `loop` detecta una pulsación válida, captura la ventana, emite una línea `RAW,` con 480 valores y espera la liberación del botón. El antirrebote de 15 ms evita activaciones mecánicas espurias. No se ejecuta ninguna red neuronal ni BLE en esta etapa. Mantén la varita quieta antes de iniciar el trazo y después de terminarlo.

```bash
pio run -d firmware_esp32 -e captura -t upload
pio device monitor -b 115200
```

Deberías observar `READY,CAPTURE`, `STATE,255`, `RAW,...` y `STATE,0`. En reposo, la magnitud de la aceleración debe aproximarse a 1 g, y el giroscopio a cero (con ruido y sesgo). Cierra el monitor antes de utilizar PySerial.

# Parte III — Recolección de datos

## 10. `ml_training/serial_io.py`

```python
import numpy as np
import serial
from serial.tools import list_ports


def mostrar_puertos():
    for port in list_ports.comports():
        print(port.device, "-", port.description)


def abrir_serial(puerto):
    return serial.Serial(port=puerto, baudrate=115200, timeout=0.5)


def leer_lineas(ser):
    buffer = bytearray()
    while True:
        fragmento = ser.read_until(b"\n")
        if not fragmento:
            continue
        buffer.extend(fragmento)
        if len(buffer) > 32768:
            buffer.clear()
            continue
        if buffer.endswith(b"\n"):
            linea = buffer.decode("utf-8", errors="replace").strip()
            buffer.clear()
            yield linea


def parsear_ventana(linea):
    if not linea.startswith("RAW,"):
        return None
    valores = linea.split(",")[1:]
    if len(valores) != 480:
        return None
    try:
        datos = np.array(valores, dtype=np.float32)
    except ValueError:
        return None
    if not np.isfinite(datos).all():
        return None
    return datos.reshape(80, 6)


def siguiente_ventana(lineas):
    for linea in lineas:
        if linea.startswith("ERROR,"):
            print("Error del firmware:", linea)
            continue
        ventana = parsear_ventana(linea)
        if ventana is not None:
            return ventana
```

`leer_lineas` es un generador: `yield` entrega una línea y conserva el estado del buffer para la siguiente llamada. Esto evita perder mensajes recibidos en fragmentos por timeout. `parsear_ventana` comprueba el prefijo, la cantidad de valores, la conversión a Float32 y la ausencia de NaN e infinitos. `reshape(80,6)` restaura exactamente el arreglo emitido por C++.

| Mensaje | Significado |
|---|---|
| READY,CAPTURE / READY,INFERENCE | Inicio del firmware |
| STATE,255 | Activación |
| RAW,... | 480 valores |
| STATE,0 | Reposo |
| ERROR,... | Fallo de adquisición o inferencia |
| JSON:{...} | Resultado del firmware final |

## 11. Formato CSV y recolector: `ml_training/recolectar.py`

Cada fila tiene 483 columnas: `session`, `operator`, `label` y los 480 valores. Los metadatos sirven para separar sesiones y operadores, no se entregan a la CNN.

```python
import csv
from pathlib import Path
from collections import Counter
from .spells import SPELLS, FEATURE_COLUMNS
from .serial_io import abrir_serial, leer_lineas, siguiente_ventana, mostrar_puertos

ARCHIVO = Path(__file__).parent / "dataset_cnn.csv"
HEADER = ["session", "operator", "label", *FEATURE_COLUMNS]


def preparar_dataset():
    if not ARCHIVO.exists():
        with ARCHIVO.open("w", newline="") as f:
            csv.writer(f).writerow(HEADER)
    with ARCHIVO.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != HEADER:
            raise RuntimeError("El CSV tiene una estructura incompatible")
        return list(reader)


def guardar_ventana(session, operator, label, ventana):
    fila = [session, operator, label, *ventana.flatten().tolist()]
    with ARCHIVO.open("a", newline="") as f:
        csv.writer(f).writerow(fila)


def main():
    registros = preparar_dataset()
    mostrar_puertos()
    puerto = input("Puerto COM: ").strip()
    session = input("Sesion (ej. s01): ").strip()
    operator = input("Operador: ").strip()
    if not session or not operator:
        raise ValueError("Sesion y operador obligatorios")
    cantidades = Counter(int(r["label"]) for r in registros if r["session"] == session)
    for registro in registros:
        if registro["session"] == session and registro["operator"] != operator:
            raise ValueError("Esta sesion pertenece a otro operador")
    meta = 8
    with abrir_serial(puerto) as ser:
        lineas = leer_lineas(ser)
        while True:
            print("\nHECHIZOS DISPONIBLES")
            for idx, nombre in enumerate(SPELLS):
                print(f"{idx + 1:02d}. {nombre:22s} [{cantidades[idx]}/{meta}]")
            opcion = input("\nID del hechizo o q: ").strip()
            if opcion.lower() == "q":
                break
            if not opcion.isdigit():
                continue
            label = int(opcion) - 1
            if not 0 <= label < len(SPELLS):
                continue
            if cantidades[label] >= meta:
                print("Clase completada en esta sesion")
                continue
            print(f"\nGrabando: {SPELLS[label]}")
            ser.reset_input_buffer()
            lineas = leer_lineas(ser)
            while cantidades[label] < meta:
                print("Presiona el pulsador y realiza el trazo")
                ventana = siguiente_ventana(lineas)
                print("Ventana recibida:", ventana.shape)
                aceptar = input("Guardar? [Enter = si / n = repetir]: ").strip().lower()
                if aceptar == "n":
                    print("Muestra descartada")
                    continue
                guardar_ventana(session, operator, label, ventana)
                cantidades[label] += 1
                print(f"Guardadas: {cantidades[label]}/{meta}")
    print("Dataset:", ARCHIVO)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nRecoleccion finalizada")
```

`Counter` permite reanudar una sesión sin duplicar innecesariamente el trabajo. `flatten` almacena los valores en orden C (tiempo, después canales). La etiqueta corresponde al ID menos uno. La confirmación manual permite descartar movimientos erróneos o incompletos; no presiones nuevamente el botón mientras decides si guardar. El CSV se añade en disco después de cada captura aceptada.

## 12. Plan de adquisición

```bash
python -m ml_training.recolectar
```

Selecciona el COM, sesión y operador. Completa ocho capturas de cada clase en cinco sesiones independientes:

| Sesiones | Uso | Registros |
|---|---|---:|
| s01, s02, s03 | Entrenamiento | 384 (60%) |
| s04 | Validación | 128 (20%) |
| s05 | Prueba | 128 (20%) |

Así evitamos que ejemplos casi idénticos de la misma sesión aparezcan repartidos por todos los conjuntos. Si se quiere evaluar generalización a personas distintas, reserva un operador nuevo para s05. Introduce variaciones naturales de velocidad, amplitud y agarre, pero conserva dirección y orden de los trazos. Descendo/Nox y Ascendio/Lumos requieren especial cuidado: los dos primeros hechizos con bucle deben incluirlo claramente.

Primero captura un piloto (unos pocos ejemplos por clase). Guárdalo por separado si cambias la configuración del sensor. No completes las 640 capturas hasta revisar gráficos y saturación.

# Parte IV — Jupyter y análisis de señales

## 13. Preparar la libreta

```bash
cd ml_training
jupyter notebook
```

Crea `entrenamiento.ipynb` y selecciona el kernel `Python (Wizard Wand)`. Cada bloque numerado a continuación corresponde a una celda independiente. Ejecuta en orden.

### Celda 1 — Importaciones

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier
from pathlib import Path
from spells import SPELLS, SAMPLES, CHANNELS, NUM_CLASSES, SAMPLE_RATE, AXES, FEATURE_COLUMNS

SEED = 42
keras.utils.set_random_seed(SEED)
sns.set_theme(style="whitegrid")
MODEL_DIR = Path("modelos")
MODEL_DIR.mkdir(exist_ok=True)
print("TensorFlow:", tf.__version__)
print("NumPy:", np.__version__)
print("Frecuencia:", SAMPLE_RATE)
```

La semilla facilita reproducir inicializaciones y experimentos, aunque distintas versiones y dispositivos pueden producir resultados ligeramente diferentes. El directorio `modelos` alojará los artefactos entrenados.

### Celda 2 — Carga del CSV

```python
df = pd.read_csv("dataset_cnn.csv")
required = {"session", "operator", "label", *FEATURE_COLUMNS}
assert required.issubset(df.columns)
assert df["label"].isin(range(NUM_CLASSES)).all()
X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32).reshape(-1, SAMPLES, CHANNELS)
y = df["label"].to_numpy(dtype=np.int32)
assert np.isfinite(X).all()
print("Entradas:", X.shape)
print("Etiquetas:", y.shape)
print("Tipo:", X.dtype)
df.head()
```

Con el dataset completo tendremos `X.shape=(640,80,6)` y `y.shape=(640,)`. Es un tensor de rango tres: ejemplos, tiempo, canales. Conv1D no significa que la entrada solo contenga una dimensión: significa que el kernel se desplaza en un solo eje, el tiempo.

### Celda 3 — Balance de clases y sesiones

```python
nombres = df["label"].map(dict(enumerate(SPELLS)))
conteos = nombres.value_counts().reindex(SPELLS, fill_value=0)
plt.figure(figsize=(13, 5))
conteos.plot(kind="bar", color="steelblue")
plt.title("Capturas por hechizo")
plt.ylabel("Cantidad")
plt.xticks(rotation=65)
plt.tight_layout()
plt.show()
tabla_sesiones = pd.crosstab(df["session"], df["label"]).reindex(columns=range(NUM_CLASSES), fill_value=0)
tabla_sesiones
```

Esperamos ocho registros por clase en cada sesión. Un dataset balanceado evita que el accuracy esté dominado por una clase mucho más frecuente.

### Celda 4 — Graficar un hechizo

```python
TIME = np.arange(SAMPLES) / SAMPLE_RATE


def graficar_hechizo(ventana, titulo="Captura"):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for c in range(3):
        axes[0].plot(TIME, ventana[:, c], label=AXES[c])
    for c in range(3, 6):
        axes[1].plot(TIME, ventana[:, c], label=AXES[c])
    axes[0].set_title("Acelerometro")
    axes[0].set_ylabel("Aceleracion (g)")
    axes[0].legend()
    axes[1].set_title("Giroscopio")
    axes[1].set_ylabel("Velocidad angular (rad/s)")
    axes[1].set_xlabel("Tiempo (s)")
    axes[1].legend()
    fig.suptitle(titulo)
    plt.tight_layout()
    plt.show()

idx = 0
graficar_hechizo(X[idx], SPELLS[y[idx]])
```

Las señales permiten observar inicio, fin, picos, cambios de dirección, ruido y saturaciones. Una Conv1D no impide reconstruir trayectorias, pero esa tarea es independiente del clasificador. Integrar el giroscopio puede estimar orientación; obtener posición absoluta de la punta con una IMU de seis ejes introduce deriva y errores por gravedad y condiciones iniciales. No lo necesitamos para clasificar.

### Celda 5 — Comparar varias ejecuciones de la misma clase

```python
def comparar_clase(label, channel=4, max_ejemplos=12):
    muestras = X[y == label]
    if len(muestras) == 0:
        return
    plt.figure(figsize=(12, 4))
    for ventana in muestras[:max_ejemplos]:
        plt.plot(TIME, ventana[:, channel], alpha=0.4)
    plt.title(f"{SPELLS[label]} - Canal {AXES[channel]}")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("g" if channel < 3 else "rad/s")
    plt.tight_layout()
    plt.show()

comparar_clase(label=2, channel=4)
```

Superponer capturas ayuda a detectar patrones repetidos, diferencias entre operadores y variaciones temporales. No esperamos ejecuciones idénticas; sí esperamos estructuras coherentes.

### Celda 6 — Mapas de calor promedio

```python
def mapa_patron(label):
    muestras = X[y == label]
    if len(muestras) == 0:
        return
    promedio = muestras.mean(axis=0)
    plt.figure(figsize=(12, 3))
    sns.heatmap(promedio.T, cmap="coolwarm", center=0, yticklabels=AXES, xticklabels=10)
    plt.title(f"Patron promedio - {SPELLS[label]}")
    plt.xlabel("Muestra temporal")
    plt.tight_layout()
    plt.show()

mapa_patron(2)
mapa_patron(8)
```

La transposición convierte la matriz en seis filas (canales) y 80 columnas (tiempo). El mapa permite observar las señales simultáneamente, aunque el promedio puede ocultar patrones desplazados temporalmente y mezclar escalas físicas. Usa también las curvas individuales.

### Celda 7 — Saturación

```python
acc_limits = 4.0
gyro_limits = np.deg2rad(1000)
acc_saturation = np.abs(X[:, :, :3]) >= 0.98 * acc_limits
gyro_saturation = np.abs(X[:, :, 3:]) >= 0.98 * gyro_limits
acc_bad = acc_saturation.any(axis=(1, 2))
gyro_bad = gyro_saturation.any(axis=(1, 2))
print("Capturas cercanas a saturacion del acelerometro:", acc_bad.sum())
print("Capturas cercanas a saturacion del giroscopio:", gyro_bad.sum())
for i, axis in enumerate(AXES):
    print(axis, np.abs(X[:, :, i]).max())
```

Una señal saturada no conserva la magnitud real más allá del límite. El 98% es una alerta preventiva, no una prueba de saturación. Si ocurre frecuentemente, ajusta el rango y repite la adquisición; no mezcles configuraciones de sensor sin un análisis específico.

# Parte V — Preprocesamiento y fundamentos de Conv1D

### Celda 8 — División por sesiones

```python
train_sessions = ["s01", "s02", "s03"]
val_sessions = ["s04"]
test_sessions = ["s05"]
mask_train = df["session"].isin(train_sessions).to_numpy()
mask_val = df["session"].isin(val_sessions).to_numpy()
mask_test = df["session"].isin(test_sessions).to_numpy()
X_train, y_train = X[mask_train], y[mask_train]
X_val, y_val = X[mask_val], y[mask_val]
X_test, y_test = X[mask_test], y[mask_test]
for nombre, data, labels in [("Train", X_train, y_train), ("Validation", X_val, y_val), ("Test", X_test, y_test)]:
    assert len(data) > 0
    assert set(labels) == set(range(NUM_CLASSES))
    print(nombre, data.shape, labels.shape)
```

El entrenamiento ajusta pesos, validación selecciona hiperparámetros y prueba estima generalización del modelo ya elegido. Evita ajustar decisiones usando el test. Esta celda requiere el dataset completo; para el piloto basta ejecutar hasta la celda 7.

### Celda 9 — Normalización por canal

```python
mean = X_train.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
std = X_train.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
std = np.maximum(std, np.float32(1e-6))


def normalizar(data):
    return ((data - mean) / std).astype(np.float32)

X_train_norm = normalizar(X_train)
X_val_norm = normalizar(X_val)
X_test_norm = normalizar(X_test)
for i, axis in enumerate(AXES):
    print(f"{axis}: media={mean[i]:.5f}, std={std[i]:.5f}")
```

Aplicamos `z[t,c]=(x[t,c]-mean[c])/std[c]`. Los seis canales tienen distintas escalas físicas. Estandarizarlos mejora el acondicionamiento numérico de la optimización. `axis=(0,1)` reduce ejemplos y tiempo, conservando seis medias y seis desviaciones. Se calculan exclusivamente sobre entrenamiento para evitar fuga de datos; las mismas se usan en validación, prueba y ESP32. El mínimo 1e-6 evita dividir por cero. No normalizamos cada ventana independientemente porque perderíamos información de intensidad.

## 14. Por qué una CNN utiliza ventanas

Una MLP sobre 48 estadísticas no tiene acceso explícito a la secuencia completa. Una convolución emplea conectividad local y pesos compartidos. Un kernel de tamaño 5 examina cinco instantes consecutivos, y todos los seis canales. Se desplaza de t=0 a t=75 con stride 1. El mismo filtro puede responder a un patrón local aunque ocurra algo antes o después.

La operación de Keras es una correlación cruzada (no invierte el kernel):

$$z_{t,f}=b_f+\sum_{k=0}^{K-1}\sum_{c=0}^{C-1}x_{t+k,c}W_{k,c,f}$$

`t`: posición temporal; `f`: filtro; `k`: posición dentro del kernel; `c`: canal; `K`: tamaño del kernel; `C`: canales de entrada. Cada filtro tiene un sesgo. Con 16 filtros de tamaño 5 y seis canales: 5×6×16 +16 =496 parámetros, independientemente de cuántas posiciones temporales se evalúen. Cinco muestras abarcan 93.75 ms nominales, con 75 ms entre la primera y la última.

Los kernels aprenden combinaciones de aceleraciones y velocidades angulares locales. Al compartir pesos, la operación es aproximadamente equivariante frente a desplazamientos (con limitaciones en bordes y stride). No garantiza invariancia total a velocidad, orientación o desplazamiento; la variedad de datos y el pooling ayudan.

Para padding `valid`, stride 1 y dilatación 1: `T_out=T_in-K+1`. Primera convolución: 80−5+1=76. La salida es 76×16, una respuesta por filtro y posición.

### ReLU

$$\mathrm{ReLU}(z)=\max(0,z)$$

Introduce no linealidad. Sin activaciones no lineales, una composición de transformaciones afines seguiría siendo afín. En la ESP32 basta comparar contra cero.

### MaxPooling1D

$$p_{t,f}=\max(a_{2t,f},a_{2t+1,f})$$

Con pool 2, stride 2, conserva la respuesta máxima de cada par de posiciones y reduce el eje temporal a la mitad. Ejemplo: `[1.2,2.8,0.4,1.6] → [2.8,1.6]`. No tiene pesos. Reduce operaciones y da cierta tolerancia a desplazamientos locales.

### Arquitectura mediana de referencia

| Capa | Salida | Parámetros |
|---|---|---:|
| Input | 80×6 | 0 |
| Conv1D (16 filtros, K=5) + ReLU | 76×16 | 496 |
| MaxPooling1D | 38×16 | 0 |
| Conv1D (32 filtros, K=3) + ReLU | 36×32 | 1568 |
| MaxPooling1D | 18×32 | 0 |
| Flatten | 576 | 0 |
| Dense + ReLU | 32 | 18464 |
| Dropout | 32 | 0 |
| Dense + Softmax | 16 | 528 |
| Total | | 21056 |

Pesos y sesgos: 84224 bytes (82.25 KiB). Operaciones MAC: 110720 por inferencia, sin contar comparaciones, normalización ni Softmax. El campo receptivo de cada posición después del segundo pooling abarca 12 muestras de entrada. Flatten conserva el orden temporal y permite que la capa densa combine información de la secuencia completa.

# Parte VI — Entrenamiento experimental

### Celda 10 — MLP de referencia

```python
def extraer_features(data):
    mitad = data.shape[1] // 2
    segmentos = [data[:, :mitad, :], data[:, mitad:, :]]
    features = []
    for segmento in segmentos:
        stats = np.stack([
            segmento.mean(axis=1), segmento.std(axis=1),
            segmento.min(axis=1), segmento.max(axis=1)
        ], axis=-1)
        features.append(stats.reshape(len(data), -1))
    return np.concatenate(features, axis=1)

X_train_mlp = extraer_features(X_train)
X_val_mlp = extraer_features(X_val)
baseline = make_pipeline(
    StandardScaler(),
    MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
                  alpha=0.02, max_iter=1500, random_state=SEED)
)
baseline.fit(X_train_mlp, y_train)
pred_mlp = baseline.predict(X_val_mlp)
print("Features:", X_train_mlp.shape)
print("MLP Accuracy:", accuracy_score(y_val, pred_mlp))
print("MLP F1 macro:", f1_score(y_val, pred_mlp, average="macro"))
```

La MLP utiliza 48 estadísticas (2 mitades×6 canales×4 estadísticas) como el enfoque anterior. Es un baseline: permite comprobar si conservar la estructura temporal realmente mejora el rendimiento. No se presupone que la CNN gane.

### Celda 11 — Constructor de CNN

```python
def construir_cnn(filtros1=16, filtros2=32, neuronas=32, dropout=0.20, learning_rate=0.001):
    model = keras.Sequential([
        keras.Input(shape=(SAMPLES, CHANNELS)),
        layers.Conv1D(filtros1, 5, strides=1, padding="valid", activation="relu", name="conv1"),
        layers.MaxPooling1D(pool_size=2, strides=2, padding="valid"),
        layers.Conv1D(filtros2, 3, strides=1, padding="valid", activation="relu", name="conv2"),
        layers.MaxPooling1D(pool_size=2, strides=2, padding="valid"),
        layers.Flatten(),
        layers.Dense(neuronas, activation="relu", name="dense1"),
        layers.Dropout(dropout),
        layers.Dense(NUM_CLASSES, activation="softmax", name="output")
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=keras.losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])
    return model

model = construir_cnn()
model.summary()
```

Conv1D y pooling extraen patrones; Flatten produce un vector; Dense realiza una transformación afín; Dropout desactiva aleatoriamente neuronas durante entrenamiento para reducir sobreajuste (no existe durante inferencia). Adam actualiza parámetros con estimaciones adaptativas de gradientes. SparseCategoricalCrossentropy permite usar etiquetas enteras de 0 a 15; para la clase correcta y, la pérdida es `-log(p[y])`.

### Softmax y argmax

Los logits son las 16 salidas de la última capa antes de la activación. Softmax transforma los logits en valores no negativos que suman uno:

$$p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}$$

`argmax` devuelve el índice de mayor probabilidad. `ID_BLE=argmax+1`. El máximo Softmax no es una garantía de que un movimiento corresponda a una clase conocida; el modelo cerrado siempre elegirá una de las 16 clases.

### Celda 12 — Entrenar tres arquitecturas

```python
configuraciones = {"pequena": (8, 16, 16), "mediana": (16, 32, 32), "amplia": (32, 64, 32)}
experimentos = {}
resultados = []
for nombre, config in configuraciones.items():
    keras.utils.set_random_seed(SEED)
    print("\nEntrenando:", nombre)
    cnn = construir_cnn(filtros1=config[0], filtros2=config[1], neuronas=config[2])
    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    history = cnn.fit(X_train_norm, y_train,
                      validation_data=(X_val_norm, y_val),
                      epochs=150, batch_size=32, callbacks=[early_stop], verbose=0)
    probs_val = cnn.predict(X_val_norm, verbose=0)
    pred_val = probs_val.argmax(axis=1)
    accuracy = accuracy_score(y_val, pred_val)
    f1 = f1_score(y_val, pred_val, average="macro", zero_division=0)
    experimentos[nombre] = {"model": cnn, "history": history, "pred": pred_val}
    resultados.append({"modelo": nombre, "parametros": cnn.count_params(),
                       "val_accuracy": accuracy, "val_f1_macro": f1})
    print("Accuracy:", accuracy, "F1 macro:", f1)
resultados_df = pd.DataFrame(resultados)
resultados_df.sort_values("val_f1_macro", ascending=False)
```

| Arquitectura | Conv1 | Conv2 | Dense | Parámetros |
|---|---:|---:|---:|---:|
| Pequeña | 8 | 16 | 16 | 5544 |
| Mediana | 16 | 32 | 32 | 21056 |
| Amplia | 32 | 64 | 32 | 44624 |

Cada época recorre todo el conjunto de entrenamiento. Con 384 registros y batch 32, se hacen 12 actualizaciones por época: forward, pérdida, backpropagation y optimización. Early stopping recupera los pesos de menor pérdida de validación y detiene el entrenamiento tras 15 épocas sin mejora. La ESP32 no necesita calcular gradientes.

### Celda 13 — Curvas de entrenamiento

```python
for nombre, experimento in experimentos.items():
    h = experimento["history"].history
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h["accuracy"], label="Train")
    ax[0].plot(h["val_accuracy"], label="Validation")
    ax[0].set_title("Accuracy")
    ax[0].set_xlabel("Epoca")
    ax[0].legend()
    ax[1].plot(h["loss"], label="Train")
    ax[1].plot(h["val_loss"], label="Validation")
    ax[1].set_title("Loss")
    ax[1].set_xlabel("Epoca")
    ax[1].legend()
    fig.suptitle(f"CNN {nombre}")
    plt.tight_layout()
    plt.show()
```

Un accuracy de entrenamiento alto con validación estancada o empeorando indica posible sobreajuste. Antes de aumentar capas, revisa etiquetas, variedad de datos, cantidad de filtros y dropout.

### Celda 14 — Tabla comparativa

```python
comparacion = pd.concat([
    pd.DataFrame([{"modelo": "MLP estadistica", "parametros": np.nan,
                   "val_accuracy": accuracy_score(y_val, pred_mlp),
                   "val_f1_macro": f1_score(y_val, pred_mlp, average="macro")}]),
    resultados_df
], ignore_index=True)
comparacion
```

Todos los modelos se comparan sobre la misma validación. F1 macro promedia el F1 de las clases sin privilegiar las más frecuentes.

### Celda 15 — Gráfica comparativa

```python
plt.figure(figsize=(9, 4))
sns.barplot(data=comparacion, x="modelo", y="val_f1_macro")
plt.ylim(0, 1)
plt.ylabel("F1 macro")
plt.xlabel("Arquitectura")
plt.title("Comparacion experimental")
plt.tight_layout()
plt.show()
```

La gráfica ayuda a comparar rendimiento contra complejidad. No hay resultados asumidos de antemano.

### Celda 16 — Elegir y guardar el modelo

```python
ordenados = resultados_df.sort_values(["val_f1_macro", "parametros"], ascending=[False, True])
mejor_f1 = ordenados.iloc[0]["val_f1_macro"]
candidatos = ordenados[ordenados["val_f1_macro"] >= mejor_f1 - 0.01]
elegido = candidatos.sort_values("parametros").iloc[0]
nombre_elegido = elegido["modelo"]
model = experimentos[nombre_elegido]["model"]
print(elegido)
model.save(MODEL_DIR / "wizard_cnn.keras")
np.savez(MODEL_DIR / "normalizacion.npz", mean=mean, std=std)
model.summary()
```

Elegimos el modelo más pequeño entre los que están a no más de un punto porcentual del mejor F1 macro de validación. Esta decisión prioriza eficiencia embebida cuando la diferencia de rendimiento es pequeña. Guardamos modelo y normalización por separado; el exportador admite las tres configuraciones.

# Parte VII — Evaluación y pruebas en vivo

### Celda 17 — Evaluación definitiva

```python
prob_test = model.predict(X_test_norm, verbose=0)
pred_test = prob_test.argmax(axis=1)
print("Accuracy CNN:", accuracy_score(y_test, pred_test))
print("F1 macro CNN:", f1_score(y_test, pred_test, average="macro", zero_division=0))
print(classification_report(y_test, pred_test, labels=range(NUM_CLASSES),
                            target_names=SPELLS, zero_division=0))
```

Precision=TP/(TP+FP): de todos los ejemplos que la red predijo como un hechizo, cuántos eran correctos. Recall=TP/(TP+FN): de todas las ejecuciones reales del hechizo, cuántas se detectaron correctamente. F1 es la media armónica de ambas métricas. El accuracy resume aciertos globales.

### Celda 18 — Matriz de confusión

```python
cm = confusion_matrix(y_test, pred_test, labels=range(NUM_CLASSES))
plt.figure(figsize=(13, 11))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=SPELLS, yticklabels=SPELLS)
plt.xlabel("Prediccion")
plt.ylabel("Clase real")
plt.title("Matriz de confusion - CNN")
plt.tight_layout()
plt.show()
```

Las filas representan clases reales y las columnas predicciones. La diagonal contiene aciertos; los elementos fuera de ella indican confusiones. Presta atención a Descendo/Nox, Ascendio/Lumos y los movimientos con trazos angulares parecidos. Si hay confusiones importantes, revisa la consistencia de los movimientos antes de cambiar toda la arquitectura.

### Celda 19 — Revisar errores individuales

```python
errores = np.where(pred_test != y_test)[0]
print("Errores:", len(errores))
for idx in errores[:5]:
    real = SPELLS[y_test[idx]]
    pred = SPELLS[pred_test[idx]]
    conf = prob_test[idx].max()
    graficar_hechizo(X_test[idx], titulo=f"Real: {real} | Pred: {pred} | Conf: {conf:.2%}")
```

Inspecciona si el movimiento fue incompleto, empezó tarde o saturó el sensor. Una meta razonable es superar 85% de accuracy, idealmente acercarse al 90%, pero son objetivos experimentales, no garantías. Con ocho ejemplos por clase en prueba, cada error cambia su recall en 12.5 puntos porcentuales. No ajustes el modelo repetidamente sobre el test: si lo haces, reserva una sesión nueva para la evaluación definitiva.

### Celda 20 — Cargar modelo para pruebas en vivo

```python
model = keras.models.load_model(MODEL_DIR / "wizard_cnn.keras")
normalizacion = np.load(MODEL_DIR / "normalizacion.npz")
mean = normalizacion["mean"]
std = normalizacion["std"]
from serial_io import abrir_serial, mostrar_puertos, leer_lineas, siguiente_ventana
mostrar_puertos()
```

No es necesario reentrenar para probar el modelo. Utiliza todavía el entorno `captura` en la ESP32, y cierra el recolector y el monitor serial. Si reinicias el kernel, ejecuta también las celdas que definen importaciones, normalización y graficación.

### Celda 21 — Predicción sobre una ventana

```python
def predecir_hechizo(ventana):
    assert ventana.shape == (SAMPLES, CHANNELS)
    entrada = normalizar(ventana)[np.newaxis, :, :]
    probabilidades = model.predict(entrada, verbose=0)[0]
    clase = int(np.argmax(probabilidades))
    return clase, probabilidades
```

La red espera una dimensión de batch: `np.newaxis` convierte 80×6 en 1×80×6 sin modificar los datos. La salida contiene 16 probabilidades, y argmax selecciona el índice más alto.

### Celda 22 — Captura y predicción en vivo

```python
from IPython.display import clear_output
PUERTO = "COM4"  # Cambiar por el COM real
try:
    with abrir_serial(PUERTO) as ser:
        lineas = leer_lineas(ser)
        for prueba in range(10):
            print("Ejecuta un hechizo...")
            ventana = siguiente_ventana(lineas)
            clase, probabilidades = predecir_hechizo(ventana)
            clear_output(wait=True)
            print("Prueba:", prueba + 1)
            print("Hechizo:", SPELLS[clase])
            print("ID BLE:", clase + 1)
            print("Confianza:", f"{probabilidades[clase]:.2%}")
            plt.figure(figsize=(10, 5))
            plt.barh(SPELLS, probabilidades)
            plt.xlim(0, 1)
            plt.xlabel("Probabilidad Softmax")
            plt.tight_layout()
            plt.show()
            graficar_hechizo(ventana, SPELLS[clase])
except KeyboardInterrupt:
    print("Pruebas finalizadas")
```

El notebook recibe una señal física directamente y ejecuta la CNN en la computadora. Es una etapa crucial: comprobamos el reconocimiento antes de introducir posibles errores de implementación C++. Prueba también movimientos desconocidos; observarás que la CNN cerrada siempre intenta asignar uno de los 16 hechizos. Por ahora no imponemos un umbral de rechazo; primero estudia la confianza empíricamente. El `with` cierra el puerto al terminar o interrumpir la prueba.

# Parte VIII — Forward pass manual en NumPy

## 15. Objetivo

Separamos la capacidad de aprendizaje de la corrección matemática del forward pass. Si Keras predice bien pero la ESP32 no, debemos detectar si el error está en los pesos, los índices, las dimensiones, las unidades o la normalización. Replicar en NumPy permite comparar con Keras sin depender del microcontrolador.

### Celda 23 — Extraer pesos

```python
W1, B1 = model.get_layer("conv1").get_weights()
W2, B2 = model.get_layer("conv2").get_weights()
W3, B3 = model.get_layer("dense1").get_weights()
W4, B4 = model.get_layer("output").get_weights()
for nombre, array in [("W1", W1), ("B1", B1), ("W2", W2), ("B2", B2),
                      ("W3", W3), ("B3", B3), ("W4", W4), ("B4", B4)]:
    print(nombre, array.shape)
```

Para la CNN mediana, las dimensiones son `(5,6,16)`, `(16,)`, `(3,16,32)`, `(32,)`, `(576,32)`, `(32,)`, `(32,16)` y `(16,)`. Los kernels siguen el orden `[posición del kernel][canal de entrada][filtro de salida]`. Las matrices densas siguen `[entrada][salida]`. Las otras arquitecturas modifican las cantidades de filtros y neuronas, pero no el orden.

### Celda 24 — Convolución manual

```python
def conv1d_manual(x, weights, bias):
    T, C = x.shape
    K, C_in, F = weights.shape
    assert C == C_in
    T_out = T - K + 1
    output = np.zeros((T_out, F), dtype=np.float32)
    for t in range(T_out):
        for f in range(F):
            acc = np.float32(bias[f])
            for k in range(K):
                for c in range(C):
                    acc += x[t + k, c] * weights[k, c, f]
            output[t, f] = max(0.0, acc)
    return output
```

`t` desplaza el kernel, `f` selecciona el filtro, `k` recorre el kernel y `c` los canales. Para cada respuesta acumulamos los productos más un sesgo y aplicamos ReLU. Es la traducción directa de la ecuación de correlación cruzada.

### Celda 25 — MaxPooling manual

```python
def maxpool_manual(x):
    T, C = x.shape
    T_out = T // 2
    output = np.zeros((T_out, C), dtype=np.float32)
    for t in range(T_out):
        for c in range(C):
            output[t, c] = max(x[t * 2, c], x[t * 2 + 1, c])
    return output
```

Pool size 2, stride 2 y padding valid: cada salida toma dos instantes de un canal. `//` realiza división entera, descartando un posible último instante sin pareja. No hay parámetros entrenables.

### Celda 26 — Dense y Softmax manuales

```python
def dense_manual(x, weights, bias, relu=False):
    output = np.zeros(len(bias), dtype=np.float32)
    for j in range(len(bias)):
        acc = np.float32(bias[j])
        for i in range(len(x)):
            acc += x[i] * weights[i, j]
        if relu:
            acc = max(0.0, acc)
        output[j] = acc
    return output


def softmax_manual(logits):
    stable = logits - logits.max()
    exp_values = np.exp(stable)
    return exp_values / exp_values.sum()
```

Dense calcula `z[j]=b[j]+sum(x[i]*W[i,j])`, aplicando ReLU solamente en la capa intermedia. Para Softmax restamos el mayor logit antes de calcular exponenciales. Esta transformación no cambia la distribución matemática y evita desbordamientos de exponenciales positivas.

### Celda 27 — Forward pass completo

```python
def forward_manual(ventana):
    x = normalizar(ventana)
    x = conv1d_manual(x, W1, B1)
    x = maxpool_manual(x)
    x = conv1d_manual(x, W2, B2)
    x = maxpool_manual(x)
    x = x.flatten()
    x = dense_manual(x, W3, B3, relu=True)
    logits = dense_manual(x, W4, B4)
    return softmax_manual(logits)
```

La función no llama TensorFlow. Solo depende de los pesos, normalización y operaciones propias. El orden de Flatten debe coincidir con canales al final. Dropout queda deshabilitado en inferencia.

### Celda 28 — Comparar con Keras

```python
errores_numericos = []
for i in range(min(16, len(X_val))):
    ventana = X_val[i]
    keras_probs = model.predict(normalizar(ventana)[None, :, :], verbose=0)[0]
    manual_probs = forward_manual(ventana)
    error = np.max(np.abs(keras_probs - manual_probs))
    errores_numericos.append(error)
    assert np.allclose(keras_probs, manual_probs, atol=1e-4, rtol=1e-4)
    assert keras_probs.argmax() == manual_probs.argmax()
print("Error maximo:", max(errores_numericos))
print("Forward pass manual verificado")
```

No esperamos igualdad bit a bit, ya que las operaciones pueden realizarse en distinto orden y con diferente redondeo. Exigimos cercanía numérica y coincidencia de clases. Si falla, corrige el forward antes de exportar.

# Parte IX — Exportación de pesos

### Celda 29 — Exportador de arreglos C++

```python
def formato_cpp(array):
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 0:
        return f"{float(array):.9e}f"
    elementos = [formato_cpp(elemento) for elemento in array]
    separador = ",\n" if array.ndim > 1 else ", "
    return "{ " + separador.join(elementos) + " }"


def declarar_array(nombre, array):
    array = np.asarray(array, dtype=np.float32)
    dimensiones = "".join(f"[{d}]" for d in array.shape)
    return f"static const float {nombre}{dimensiones} = {formato_cpp(array)};\n\n"
```

La recursividad conserva cada dimensión de los tensores. Al llegar a un escalar, se convierte a notación científica con sufijo `f` y suficiente precisión para representar Float32. Por ejemplo, una matriz tridimensional genera `static const float CONV1_W[5][6][16] = {...};`. Los pesos de solo lectura normalmente quedan en flash mapeada, no en RAM mutable.

### Celda 30 — Crear `modelo_cnn.h`

```python
INCLUDE_DIR = Path("../firmware_esp32/include")
INCLUDE_DIR.mkdir(parents=True, exist_ok=True)
params = {
    "SCALER_MEAN": mean, "SCALER_STD": std,
    "CONV1_W": W1, "CONV1_B": B1,
    "CONV2_W": W2, "CONV2_B": B2,
    "DENSE1_W": W3, "DENSE1_B": B3,
    "DENSE2_W": W4, "DENSE2_B": B4
}
constantes = {
    "MODEL_SAMPLES": SAMPLES, "MODEL_CHANNELS": CHANNELS,
    "MODEL_CLASSES": NUM_CLASSES,
    "MODEL_K1": W1.shape[0], "MODEL_F1": W1.shape[2],
    "MODEL_K2": W2.shape[0], "MODEL_F2": W2.shape[2],
    "MODEL_FLAT": W3.shape[0], "MODEL_DENSE": W3.shape[1]
}
ruta = INCLUDE_DIR / "modelo_cnn.h"
with ruta.open("w", encoding="utf-8") as f:
    f.write("#pragma once\n\n")
    for nombre, valor in constantes.items():
        f.write(f"constexpr int {nombre} = {valor};\n")
    f.write("\n")
    for nombre, array in params.items():
        f.write(declarar_array(nombre, array))
print("Header generado:", ruta.resolve())
print("Memoria de parametros:", sum(a.nbytes for a in params.values()), "bytes")
```

Exportamos seis medias y desviaciones, pesos y sesgos de cuatro capas y dimensiones del modelo. El encabezado es el puente entre el entrenamiento y el firmware. Las dimensiones permiten cambiar entre las tres CNN experimentales sin modificar manualmente los bucles C++.

### Celda 31 — Crear `model_check.h`

```python
golden_input = X_val[0].astype(np.float32)
golden_output = model.predict(normalizar(golden_input)[None, :, :], verbose=0)[0]
ruta_test = INCLUDE_DIR / "model_check.h"
with ruta_test.open("w", encoding="utf-8") as f:
    f.write("#pragma once\n\n")
    f.write(declarar_array("TEST_INPUT", golden_input))
    f.write(declarar_array("TEST_PROBS", golden_output))
print("Clase esperada:", golden_output.argmax())
print("Hechizo esperado:", SPELLS[golden_output.argmax()])
print("Probabilidades:", golden_output)
```

Guardamos una captura real de validación y sus probabilidades de Keras. Podremos entregar esa entrada directamente a la ESP32 sin depender del sensor físico. Una prueba con una ventana no demuestra equivalencia universal, pero detecta muchos errores de orden, normalización y cálculo; podemos ampliar el conjunto de vectores después.

# Parte X — CNN embebida en C++

## 16. `firmware_esp32/include/cnn.h` — Dimensiones y buffers

```cpp
#pragma once
#include <Arduino.h>
#include <math.h>
#include "config.h"
#include "modelo_cnn.h"

constexpr int C1_T = MODEL_SAMPLES - MODEL_K1 + 1;
constexpr int P1_T = C1_T / 2;
constexpr int C2_T = P1_T - MODEL_K2 + 1;
constexpr int P2_T = C2_T / 2;
static_assert(SAMPLES == MODEL_SAMPLES, "Cantidad de muestras incompatible");
static_assert(CHANNELS == MODEL_CHANNELS, "Cantidad de canales incompatible");
static_assert(NUM_CLASSES == MODEL_CLASSES, "Cantidad de clases incompatible");
static_assert(P2_T * MODEL_F2 == MODEL_FLAT, "Dimension Flatten incorrecta");

static float cnn_input[SAMPLES][CHANNELS];
static float cnn_conv1[C1_T][MODEL_F1];
static float cnn_pool1[P1_T][MODEL_F1];
static float cnn_conv2[C2_T][MODEL_F2];
static float cnn_pool2[P2_T][MODEL_F2];
static float cnn_flat[MODEL_FLAT];
static float cnn_dense[MODEL_DENSE];
static float cnn_logits[NUM_CLASSES];
```

Los buffers estáticos evitan grandes arreglos locales que puedan desbordar el stack de Arduino y evitan asignaciones dinámicas repetidas. `static_assert` detecta discrepancias en tiempo de compilación. El modelo debe ejecutarse secuencialmente desde una sola tarea porque estos buffers son compartidos. Se utiliza C++ con plantillas y referencias de arreglos, no C puro en sentido estricto, aunque las operaciones numéricas son elementales.

## 17. Conv1D (agregar a `cnn.h`)

```cpp
inline float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

template <int T, int C, int K, int F, int OUT_T>
void conv1d(const float (&input)[T][C],
            const float (&weights)[K][C][F],
            const float (&bias)[F],
            float (&output)[OUT_T][F]) {
    static_assert(OUT_T == T - K + 1, "Dimension de convolucion incorrecta");
    for (int t = 0; t < OUT_T; t++) {
        for (int f = 0; f < F; f++) {
            float acc = bias[f];
            for (int k = 0; k < K; k++) {
                for (int c = 0; c < C; c++) {
                    acc += input[t + k][c] * weights[k][c][f];
                }
            }
            output[t][f] = relu(acc);
        }
    }
}
```

Las plantillas permiten deducir las dimensiones a partir de las referencias a arreglos. Para la primera convolución mediana: T=80, C=6, K=5, F=16 y OUT_T=76. La misma función sirve para la segunda convolución. Conservamos exactamente los cuatro bucles de NumPy y el orden de índices de Keras.

## 18. MaxPooling1D (agregar a `cnn.h`)

```cpp
template <int T, int C, int OUT_T>
void maxpool1d(const float (&input)[T][C], float (&output)[OUT_T][C]) {
    static_assert(OUT_T == T / 2, "Dimension de pooling incorrecta");
    for (int t = 0; t < OUT_T; t++) {
        for (int c = 0; c < C; c++) {
            float a = input[2 * t][c];
            float b = input[2 * t + 1][c];
            output[t][c] = a > b ? a : b;
        }
    }
}
```

Se comparan dos posiciones temporales consecutivas del mismo canal. El compilador valida que la longitud de salida sea la mitad de la entrada con división entera.

## 19. Flatten (agregar a `cnn.h`)

```cpp
template <int T, int C, int OUT>
void flatten(const float (&input)[T][C], float (&output)[OUT]) {
    static_assert(OUT == T * C, "Dimension Flatten incorrecta");
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < C; c++) {
            output[t * C + c] = input[t][c];
        }
    }
}
```

El índice `t*C+c` preserva el orden temporal y de canales (row-major). Por ejemplo, `[[0,1,2],[3,4,5]]` se convierte en `[0,1,2,3,4,5]`. Un orden distinto inutilizaría la capa densa aun con pesos correctos.

## 20. Dense (agregar a `cnn.h`)

```cpp
template <int IN, int OUT>
void dense(const float (&input)[IN], const float (&weights)[IN][OUT],
           const float (&bias)[OUT], float (&output)[OUT], bool activarRelu) {
    for (int j = 0; j < OUT; j++) {
        float acc = bias[j];
        for (int i = 0; i < IN; i++) {
            acc += input[i] * weights[i][j];
        }
        output[j] = activarRelu ? relu(acc) : acc;
    }
}
```

Cada salida se calcula con un producto escalar de la entrada y una columna de pesos, más el sesgo. Activamos ReLU en la primera densa y la omitimos en la capa de logits.

## 21. Softmax (agregar a `cnn.h`)

```cpp
template <int N>
void softmax(const float (&logits)[N], float (&probs)[N]) {
    float maxLogit = logits[0];
    for (int i = 1; i < N; i++) {
        if (logits[i] > maxLogit) maxLogit = logits[i];
    }
    float suma = 0.0f;
    for (int i = 0; i < N; i++) {
        probs[i] = expf(logits[i] - maxLogit);
        suma += probs[i];
    }
    for (int i = 0; i < N; i++) probs[i] /= suma;
}
```

`expf` trabaja con Float32. Restar el máximo garantiza que, con logits finitos, al menos una exponencial sea 1 y las demás no superen 1, por lo que el denominador no será cero. Softmax no es necesario para el argmax en sí, pero sí para reportar confianza.

## 22. Forward pass definitivo (último bloque de `cnn.h`)

```cpp
inline void inferirCNN(const float (&ventana)[SAMPLES][CHANNELS],
                       float (&probs)[NUM_CLASSES]) {
    for (int t = 0; t < SAMPLES; t++) {
        for (int c = 0; c < CHANNELS; c++) {
            cnn_input[t][c] = (ventana[t][c] - SCALER_MEAN[c]) / SCALER_STD[c];
        }
    }
    conv1d(cnn_input, CONV1_W, CONV1_B, cnn_conv1);
    maxpool1d(cnn_conv1, cnn_pool1);
    conv1d(cnn_pool1, CONV2_W, CONV2_B, cnn_conv2);
    maxpool1d(cnn_conv2, cnn_pool2);
    flatten(cnn_pool2, cnn_flat);
    dense(cnn_flat, DENSE1_W, DENSE1_B, cnn_dense, true);
    dense(cnn_dense, DENSE2_W, DENSE2_B, cnn_logits, false);
    softmax(cnn_logits, probs);
}

inline int obtenerClase(const float (&probs)[NUM_CLASSES]) {
    int mejor = 0;
    for (int i = 1; i < NUM_CLASSES; i++) {
        if (probs[i] > probs[mejor]) mejor = i;
    }
    return mejor;
}
```

Reproducimos exactamente la secuencia del notebook: normalización, convolución, pooling, convolución, pooling, Flatten, Dense, logits y Softmax. `obtenerClase` implementa argmax mediante un recorrido lineal. No hay librería de ML embebida.

| Buffer para CNN mediana | Memoria |
|---|---:|
| Ventana original | 1920 B |
| Entrada normalizada | 1920 B |
| Conv1 | 4864 B |
| Pool1 | 2432 B |
| Conv2 | 4608 B |
| Pool2 | 2304 B |
| Flatten | 2304 B |
| Dense | 128 B |
| Logits | 64 B |
| Probabilidades | 64 B |
| Total | 20608 B (20.13 KiB) |

La estimación no incluye stack, librerías, BLE ni otras estructuras. Reutilizar buffers reduciría RAM, pero mantenerlos separados facilita la depuración y comprensión. Mediremos el consumo real después de compilar.

# Parte XI — Bluetooth Low Energy

## 23. Contrato GATT

| Parámetro | Valor |
|---|---|
| Nombre | `WizardWand_S3` |
| Servicio | `0000ffe0-0000-1000-8000-00805f9b34fb` |
| Característica | `0000ffe1-0000-1000-8000-00805f9b34fb` |
| Propiedad | NOTIFY |
| Descriptor CCCD | `0x2902` |
| Payload | 1 byte (`uint8_t`) |

| Código | Evento |
|---|---|
| 0x00 (0) | Reposo |
| 0x01–0x10 (1–16) | Hechizo |
| 0xFF (255) | Inicio de captura |

Se transmite el byte numérico, no texto ASCII: Incendio es `0x03`, no el carácter `3` (0x33). GATT organiza la información en servicios, características y descriptores. NOTIFY evita que Unity consulte continuamente la característica. Estar conectado no equivale a estar suscrito; el descriptor CCCD controla la suscripción.

## 24. `firmware_esp32/include/ble_wand.h`

```cpp
#pragma once
#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <atomic>

static BLEServer* wandServer = nullptr;
static BLECharacteristic* wandCharacteristic = nullptr;
static BLE2902* wandCCCD = nullptr;
static std::atomic<bool> bleConnected(false);
static std::atomic<bool> restartAdvertising(false);

class WandCallbacks : public BLEServerCallbacks {
public:
    void onConnect(BLEServer* server) override {
        bleConnected.store(true);
    }
    void onDisconnect(BLEServer* server) override {
        bleConnected.store(false);
        if (wandCCCD) wandCCCD->setNotifications(false);
        restartAdvertising.store(true);
    }
};

inline void inicializarBLE() {
    BLEDevice::init("WizardWand_S3");
    wandServer = BLEDevice::createServer();
    wandServer->setCallbacks(new WandCallbacks());
    BLEService* service = wandServer->createService("0000ffe0-0000-1000-8000-00805f9b34fb");
    wandCharacteristic = service->createCharacteristic(
        "0000ffe1-0000-1000-8000-00805f9b34fb", BLECharacteristic::PROPERTY_NOTIFY
    );
    wandCCCD = new BLE2902();
    wandCharacteristic->addDescriptor(wandCCCD);
    service->start();
    BLEAdvertising* advertising = BLEDevice::getAdvertising();
    advertising->addServiceUUID(service->getUUID());
    advertising->setScanResponse(true);
    BLEDevice::startAdvertising();
}

inline void atenderBLE() {
    if (restartAdvertising.exchange(false) && !bleConnected.load()) {
        BLEDevice::startAdvertising();
    }
}

inline bool enviarBLE(uint8_t codigo) {
    if (!bleConnected.load()) return false;
    if (!wandCharacteristic || !wandCCCD) return false;
    if (!wandCCCD->getNotifications()) return false;
    wandCharacteristic->setValue(&codigo, 1);
    wandCharacteristic->notify();
    return true;
}
```

Los callbacks se ejecutan cuando se conecta o desconecta el cliente. Los indicadores son atómicos porque pueden leerse desde tareas diferentes. `atenderBLE` reanuda advertising sin bloquear esperando un teléfono. `enviarBLE` comprueba conexión y suscripción antes de notificar; su retorno true indica un intento, no una confirmación de que Unity renderizó el efecto. No se acumulan hechizos atrasados para enviar al reconectar. Diseñado para un único teléfono.

# Parte XII — Firmware final integrado

## 25. Sustituir `firmware_esp32/src/main.cpp`

```cpp
#include <Arduino.h>
#include <math.h>
#include "config.h"
#include "imu.h"

#if !WAND_CAPTURE
#include "cnn.h"
#include "ble_wand.h"
#if WAND_SELF_TEST
#include "model_check.h"
#endif
#endif

static float ventana[SAMPLES][CHANNELS];

void enviarVentanaSerial() {
    Serial.print("RAW");
    for (int t = 0; t < SAMPLES; t++) {
        for (int c = 0; c < CHANNELS; c++) {
            Serial.printf(",%.7f", ventana[t][c]);
        }
    }
    Serial.println();
}

void notificarEstado(uint8_t estado) {
    Serial.printf("STATE,%u\n", static_cast<unsigned>(estado));
#if !WAND_CAPTURE
    enviarBLE(estado);
#endif
}

void atenderComunicaciones() {
#if !WAND_CAPTURE
    atenderBLE();
#endif
}

#if !WAND_CAPTURE
void calcularMetricas(float& accelMax, float& omegaMax) {
    accelMax = 0.0f;
    omegaMax = 0.0f;
    for (int t = 0; t < SAMPLES; t++) {
        const float* v = ventana[t];
        float accel = sqrtf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        float omega = sqrtf(v[3]*v[3] + v[4]*v[4] + v[5]*v[5]);
        if (accel > accelMax) accelMax = accel;
        if (omega > omegaMax) omegaMax = omega;
    }
}

void procesarHechizo() {
    float probs[NUM_CLASSES];
    int64_t inicio = esp_timer_get_time();
    inferirCNN(ventana, probs);
    int clase = obtenerClase(probs);
    float latencia = (esp_timer_get_time() - inicio) / 1000.0f;
    uint8_t id = static_cast<uint8_t>(clase + 1);
    float confianza = probs[clase] * 100.0f;
    if (!isfinite(confianza)) {
        Serial.println("ERROR,INFERENCE");
        return;
    }
    enviarBLE(id);
    float accelMax, omegaMax;
    calcularMetricas(accelMax, omegaMax);
    Serial.printf(
        "JSON:{"
        "\"id\":%u,"
        "\"confianza\":%.4f,"
        "\"latencia_ms\":%.4f,"
        "\"acel_max_g\":%.4f,"
        "\"omega_max_rad_s\":%.4f"
        "}\n",
        static_cast<unsigned>(id), confianza, latencia, accelMax, omegaMax
    );
}

#if WAND_SELF_TEST
void verificarModelo() {
    float probs[NUM_CLASSES];
    inferirCNN(TEST_INPUT, probs);
    float maxError = 0.0f;
    for (int i = 0; i < NUM_CLASSES; i++) {
        float error = fabsf(probs[i] - TEST_PROBS[i]);
        if (!isfinite(error)) {
            maxError = INFINITY;
            break;
        }
        if (error > maxError) maxError = error;
    }
    int esperada = 0;
    for (int i = 1; i < NUM_CLASSES; i++) {
        if (TEST_PROBS[i] > TEST_PROBS[esperada]) esperada = i;
    }
    int obtenida = obtenerClase(probs);
    bool passed = maxError < 0.0001f && obtenida == esperada;
    Serial.printf("SELFTEST,%s,error=%.8f,esperada=%d,obtenida=%d\n",
                  passed ? "PASS" : "FAIL", maxError, esperada, obtenida);
}
#endif
#endif

void setup() {
    Serial.begin(BAUD_RATE);
    delay(800);
    pinMode(PIN_BOTON, INPUT_PULLUP);
    if (!inicializarMPU()) {
        Serial.println("ERROR,MPU6050");
        while (true) delay(500);
    }
#if WAND_CAPTURE
    Serial.println("READY,CAPTURE");
#else
#if WAND_SELF_TEST
    verificarModelo();
#endif
    inicializarBLE();
    Serial.println("READY,INFERENCE");
#endif
    notificarEstado(STATE_IDLE);
}

void loop() {
    atenderComunicaciones();
    if (digitalRead(PIN_BOTON) != LOW) {
        delay(2);
        return;
    }
    delay(15);
    if (digitalRead(PIN_BOTON) != LOW) return;
    notificarEstado(STATE_CAPTURE);
    bool capturaCorrecta = capturarVentana(ventana);
    if (capturaCorrecta) {
#if WAND_CAPTURE
        enviarVentanaSerial();
#else
        procesarHechizo();
#endif
    } else {
        Serial.println("ERROR,CAPTURE");
    }
    while (digitalRead(PIN_BOTON) == LOW) {
        atenderComunicaciones();
        delay(5);
    }
    delay(30);
    notificarEstado(STATE_IDLE);
}
```

El firmware final comparte exactamente la configuración y captura con el modo de entrenamiento. La compilación condicional conserva el modo `captura`, así que no tendremos que volver al `main.cpp` temporal si deseamos ampliar el dataset.

Flujo: pulsación → estado 255 → adquisición → CNN → argmax+1 → resultado Serial y, si procede, BLE → esperar liberación → estado 0. Las métricas son máximos de la norma del acelerómetro y del giroscopio, más latencia de inferencia medida con `esp_timer_get_time`. La velocidad angular no es la velocidad absoluta de la punta. No intervienen en la predicción.

**Consideración de temporización:** aunque no hay peticiones HTTP bloqueantes en la varita, la notificación BLE de activación y las escrituras Serial ocurren antes de iniciar la captura. Comprueba durante integración que no introducen un retraso relevante respecto al modo de captura. Si se observa, conviene desacoplar la notificación mediante una cola y ejecutar la adquisición con prioridad sobre la comunicación. Es un punto de prueba pendiente, no un fallo medido.

## 26. Verificar la implementación

```bash
pio run -d firmware_esp32 -e verificacion -t upload
pio device monitor -b 115200
```

Salida ilustrativa al reiniciar:

```text
SELFTEST,PASS,error=0.00000012,esperada=2,obtenida=2
READY,INFERENCE
STATE,0
```

Si aparece FAIL, compara los resultados intermedios con NumPy. No avances hasta resolverlo. Si aparece PASS, el forward coincide con Keras para la entrada de referencia. Después cierra el monitor y carga el firmware final:

```bash
pio run -d firmware_esp32 -e final -t upload
```

El binario final no incluye el vector de prueba. La latencia se medirá con datos reales; todavía no se ha compilado ni probado físicamente este firmware.

# Parte XIII — Banco de pruebas FastAPI

## 27. Arquitectura local

```text
ESP32 → USB Serial → puente_serial.py → HTTP POST → FastAPI
                                                    ↑ HTTP GET
                                                    navegador
```

El puente es el único proceso que abre el COM. FastAPI recibe datos HTTP locales y puede probarse sin hardware. No hay Wi-Fi en la ESP32 ni se necesita acceso a la red externa. No se reproduce audio.

## 28. `front/server.py`

```python
from collections import deque
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Literal
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from ml_training.spells import SPELLS

app = FastAPI(title="Wizard Wand AR - Banco de pruebas")
BASE_DIR = Path(__file__).parent
lock = Lock()
historial = deque(maxlen=30)
estado = {"estado": "REPOSO", "contador": 0, "ultimo": None}


class Hechizo(BaseModel):
    id: int = Field(ge=1, le=16)
    confianza: float = Field(ge=0, le=100)
    latencia_ms: float = Field(ge=0)
    acel_max_g: float = Field(ge=0)
    omega_max_rad_s: float = Field(ge=0)
    origen: Literal["esp32", "simulacion"] = "esp32"


class EstadoVarita(BaseModel):
    codigo: Literal[0, 255]


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/hechizos")
def obtener_hechizos():
    return [{"id": i + 1, "nombre": nombre} for i, nombre in enumerate(SPELLS)]


@app.post("/estado")
def actualizar_estado(data: EstadoVarita):
    with lock:
        estado["estado"] = "ACTIVACION" if data.codigo == 255 else "REPOSO"
    return {"ok": True}


@app.post("/hechizo")
def registrar_hechizo(data: Hechizo):
    evento = data.model_dump()
    evento["nombre"] = SPELLS[data.id - 1]
    evento["timestamp"] = datetime.now().strftime("%H:%M:%S")
    with lock:
        estado["contador"] += 1
        evento["numero"] = estado["contador"]
        estado["estado"] = "HECHIZO DETECTADO"
        estado["ultimo"] = evento
        historial.appendleft(evento)
    return {"ok": True, "evento": evento}


@app.get("/api/ultimo")
def obtener_ultimo():
    with lock:
        return {"estado": estado["estado"], "contador": estado["contador"],
                "ultimo": estado["ultimo"], "historial": list(historial)}
```

Pydantic valida el ID, métricas y origen; los datos inválidos se rechazan automáticamente. `SPELLS[id-1]` resuelve el nombre. `deque(maxlen=30)` conserva los eventos más recientes y descarta los antiguos. `Lock` protege el estado compartido entre peticiones concurrentes. Distinguimos reposo/activación del último hechizo para que el nombre siga visible al regresar a reposo. El estado vive en memoria y se pierde al reiniciar el servidor; utiliza un solo proceso de Uvicorn para este banco.

## 29. `front/puente_serial.py`

```python
import json
import urllib.request
import urllib.error
from ml_training.serial_io import abrir_serial, leer_lineas, mostrar_puertos

SERVER = "http://127.0.0.1:8000"


def post(endpoint, payload):
    request = urllib.request.Request(
        SERVER + endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=1.0) as response:
            print("[HTTP]", response.status, payload)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        print("[SERVER ERROR]", error)


def main():
    mostrar_puertos()
    puerto = input("Puerto COM: ").strip()
    with abrir_serial(puerto) as ser:
        print("Puente serial activo")
        for linea in leer_lineas(ser):
            if linea.startswith("STATE,"):
                try:
                    codigo = int(linea.split(",", 1)[1])
                    if codigo in (0, 255):
                        post("/estado", {"codigo": codigo})
                except ValueError:
                    print("Estado invalido:", linea)
            elif linea.startswith("JSON:"):
                try:
                    evento = json.loads(linea[5:])
                    evento["origen"] = "esp32"
                    post("/hechizo", evento)
                except (json.JSONDecodeError, TypeError):
                    print("JSON invalido:", linea)
            elif linea.startswith("ERROR,"):
                print("[FIRMWARE]", linea)
            elif linea.startswith("READY,"):
                print("[ESP32]", linea)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPuente finalizado")
```

El puente lee líneas, interpreta su prefijo y llama al endpoint correspondiente. `urllib` pertenece a la biblioteca estándar; no requiere otro pip install. Si FastAPI está apagado, el puente registra el error y los eventos de ese periodo se pierden, pero la inferencia y BLE no dependen de él. Si se desconecta físicamente el USB, puede ser necesario reiniciar el puente al reconectarlo.

## 30. `front/index.html`

```html
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Wizard Wand AR</title>
    <style>
        * { box-sizing: border-box; }
        body { background: #101522; color: #e7edf7; font-family: system-ui, sans-serif; margin: 0; }
        main { max-width: 1100px; padding: 24px; margin: auto; }
        header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; }
        .status { border: 1px solid #53617c; padding: 8px 12px; border-radius: 20px; font-size: 12px; }
        .hero { text-align: center; background: linear-gradient(135deg, #182235, #262040);
                border: 1px solid #53617c; border-radius: 15px; padding: 35px 15px; margin: 20px 0; }
        #spellName { color: #f0ce83; font-size: clamp(28px, 5vw, 48px); margin: 15px 0; }
        .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
        .metric { background: #192235; border-radius: 10px; padding: 18px; }
        .metric small { color: #a0afc5; }
        .value { font-size: 27px; font-weight: bold; margin-top: 8px; }
        .bar { height: 8px; background: #101522; border-radius: 10px; overflow: hidden; margin-top: 10px; }
        #confidenceBar { background: #36b49a; height: 100%; width: 0%; transition: width .25s; }
        #buttons { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; }
        button { background: #192235; color: #e7edf7; border: 1px solid #53617c;
                 border-radius: 7px; padding: 12px; cursor: pointer; }
        button:hover { border-color: #f0ce83; }
        .event { padding: 10px; border-bottom: 1px solid #354057; }
        #connection { font-size: 12px; color: #a0afc5; }
    </style>
</head>
<body>
<main>
    <header><h2>Wizard Wand AR</h2><span class="status" id="estado">REPOSO</span></header>
    <p id="connection">Conectando con FastAPI...</p>
    <section class="hero">
        <small id="spellId">ESPERANDO HECHIZO</small>
        <h1 id="spellName">En espera...</h1>
        <p id="spellOrigin">Ejecuta un hechizo con la varita</p>
    </section>
    <section class="metrics">
        <div class="metric"><small>Confianza</small><div class="value" id="confidence">--</div>
            <div class="bar"><div id="confidenceBar"></div></div></div>
        <div class="metric"><small>Latencia de inferencia</small><div class="value" id="latency">--</div></div>
        <div class="metric"><small>Aceleración máxima</small><div class="value" id="accel">--</div></div>
        <div class="metric"><small>Velocidad angular máxima</small><div class="value" id="gyro">--</div></div>
    </section>
    <h3>Simulador de hechizos</h3><section id="buttons"></section>
    <h3>Historial de eventos: <span id="count">0</span></h3><section id="history"></section>
</main>
<script>
    const el = id => document.getElementById(id);
    function mostrarEvento(evento) {
        el("spellName").textContent = evento.nombre;
        el("spellId").textContent = `ID BLE: ${evento.id} · CLASE ML: ${evento.id - 1}`;
        el("spellOrigin").textContent = evento.origen.toUpperCase() + " · " + evento.timestamp;
        el("confidence").textContent = evento.confianza.toFixed(1) + "%";
        el("confidenceBar").style.width = evento.confianza + "%";
        el("latency").textContent = evento.latencia_ms.toFixed(3) + " ms";
        el("accel").textContent = evento.acel_max_g.toFixed(3) + " g";
        el("gyro").textContent = evento.omega_max_rad_s.toFixed(3) + " rad/s";
    }
    function mostrarHistorial(eventos) {
        const history = el("history");
        history.replaceChildren();
        for (const evento of eventos) {
            const row = document.createElement("div");
            row.className = "event";
            row.textContent = `#${evento.numero} | ${evento.timestamp} | ${evento.nombre} | ID ${evento.id} | ${evento.origen}`;
            history.appendChild(row);
        }
    }
    let consultando = false;
    async function actualizar() {
        if (consultando) return;
        consultando = true;
        try {
            const res = await fetch("/api/ultimo");
            if (!res.ok) throw new Error(res.status);
            const data = await res.json();
            el("connection").textContent = "FastAPI disponible";
            el("estado").textContent = data.estado;
            el("count").textContent = data.contador;
            if (data.ultimo) mostrarEvento(data.ultimo);
            mostrarHistorial(data.historial);
        } catch (error) {
            el("connection").textContent = "Servidor no disponible";
        } finally {
            consultando = false;
        }
    }
    async function simular(id) {
        try {
            const res = await fetch("/hechizo", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ id: id, confianza: 100, latencia_ms: 0,
                    acel_max_g: 0, omega_max_rad_s: 0, origen: "simulacion" })
            });
            if (!res.ok) throw new Error(res.status);
            await actualizar();
        } catch (error) { console.error(error); }
    }
    async function crearBotones() {
        const res = await fetch("/api/hechizos");
        const hechizos = await res.json();
        for (const hechizo of hechizos) {
            const button = document.createElement("button");
            button.textContent = `${hechizo.id}. ${hechizo.nombre}`;
            button.onclick = () => simular(hechizo.id);
            el("buttons").appendChild(button);
        }
    }
    crearBotones().catch(console.error);
    actualizar();
    setInterval(actualizar, 250);
</script>
</body>
</html>
```

La interfaz realiza polling cada 250 ms. `consultando` evita solapar peticiones. Los eventos se muestran mediante `textContent`, la barra visualiza confianza y el historial conserva origen y tiempo. Los botones se generan a partir de la tabla maestra del servidor; no duplicamos los nombres en JavaScript. Los eventos simulados utilizan el mismo endpoint pero se identifican explícitamente. No son mediciones reales, no disparan BLE y no contienen sonido. No necesitamos WebSockets para este prototipo.

# Parte XIV — Integración y ejecución

## 31. Arrancar el servidor y el puente

Primera terminal, en la raíz:

```bash
source front/front_wand/Scripts/activate
python -m uvicorn front.server:app --host 127.0.0.1 --port 8000
```

Abre <http://127.0.0.1:8000> y prueba los 16 botones. FastAPI genera documentación en <http://127.0.0.1:8000/docs>.

Segunda terminal, en la raíz:

```bash
source front/front_wand/Scripts/activate
python -m front.puente_serial
```

Selecciona el COM de la ESP32 con firmware final. Cierra Jupyter y el monitor serial si mantienen abierto el puerto. Ejecuta un hechizo. Deberías recibir una trama similar a la siguiente (números ilustrativos):

```text
STATE,255
JSON:{"id":3,"confianza":96.42,"latencia_ms":12.35,"acel_max_g":2.31,"omega_max_rad_s":5.62}
STATE,0
```

## 32. Prueba BLE independiente y simultánea

Utiliza nRF Connect u otro cliente GATT desde el teléfono. Busca `WizardWand_S3`, conecta, localiza FFE0/FFE1 y suscríbete a notificaciones. Para Incendio se espera `FF`, `03`, `00` (hex). Comprueba que el navegador muestra el mismo hechizo mientras el cliente BLE recibe el ID. La app móvil deberá respetar los bytes del contrato y asociarlos con sus propios efectos y audio.

| USB / FastAPI | Cliente BLE suscrito | Resultado esperado |
|---|---|---|
| Activo | No | Solo interfaz web |
| Desconectado | Sí | Solo móvil |
| Activo | Sí | Ambos reciben la misma clase |
| Desconectado | No | Inferencia autónoma sin receptor |
| Activo | Se desconecta | FastAPI sigue funcionando |
| Servidor apagado | Sí | BLE sigue funcionando |

Si se desconecta el USB, alimenta la varita con la fuente portátil. Comprueba también reconexión, múltiples hechizos seguidos, errores I2C, estados de activación/reposo y latencia con BLE activo e inactivo. No hay que ejecutar dos inferencias ni esperar una respuesta del servidor para continuar.

# Parte XV — Validación experimental y entregables

## 33. Métricas de la entrega

| Métrica | Qué demuestra |
|---|---|
| Accuracy y F1 macro de validación | Selección de arquitectura |
| Accuracy y F1 macro de prueba | Generalización |
| Matriz de confusión | Hechizos difíciles |
| Parámetros y memoria | Coste embebido |
| Error Keras vs NumPy | Equivalencia matemática |
| Error Keras vs ESP32 | Correctitud del forward embebido |
| Latencia de inferencia | Rendimiento computacional |
| Pruebas Serial y BLE | Integración e independencia |

Objetivos iniciales: 85–90% de accuracy de prueba, inferencia idealmente inferior a 100 ms (sin incluir adquisición) y error absoluto de equivalencia del orden de 1e-4. Son metas, no resultados medidos. Evita presentar accuracy de entrenamiento como evidencia suficiente de funcionamiento. Si la red falla, utiliza la matriz de confusión para orientar nuevas capturas.

## 34. Checklist

### Adquisición y dataset

- [ ] Instalar dependencias y seleccionar kernel.
- [ ] Crear estructura del proyecto.
- [ ] Crear `config.h`, `imu.h`, `main.cpp` inicial.
- [ ] Cargar entorno `captura` y comprobar 480 mediciones por ventana.
- [ ] Crear `spells.py`, `serial_io.py`, `recolectar.py`.
- [ ] Hacer piloto y ejecutar celdas 1–7 para inspección.
- [ ] Completar cinco sesiones de 128 capturas.

### Entrenamiento

- [ ] Separar sesiones y normalizar por canal.
- [ ] Entrenar MLP de referencia.
- [ ] Entrenar tres CNN.
- [ ] Comparar curvas y métricas de validación.
- [ ] Elegir arquitectura y evaluar prueba final.
- [ ] Probar varita en vivo con Jupyter.

### Inferencia embebida

- [ ] Implementar forward manual NumPy.
- [ ] Verificar equivalencia con Keras.
- [ ] Exportar `modelo_cnn.h` y `model_check.h`.
- [ ] Implementar `cnn.h`.
- [ ] Cargar entorno `verificacion` y obtener PASS.

### Integración

- [ ] Crear `ble_wand.h` y `main.cpp` definitivo.
- [ ] Cargar entorno `final`.
- [ ] Crear servidor, puente e interfaz web.
- [ ] Probar 16 eventos simulados.
- [ ] Probar resultados reales por Serial.
- [ ] Probar notificaciones con un cliente BLE.
- [ ] Probar ambos stacks simultáneamente y desconexiones.
- [ ] Documentar resultados, limitaciones y consumo real.

## 35. Siguiente paso

No conviene implementar todo al mismo tiempo. Primero instala dependencias, carga el entorno de captura, toma unas pocas señales de los 16 hechizos y grafícalas. Una vez comprobados sus patrones, saturación, orientación y duración, congela la configuración del MPU6050 y completa el dataset. Cuando la CNN funcione en vivo desde Jupyter, avanza al forward pass manual y luego a la integración.

La idea del proyecto es comprender toda la cadena: adquisición I2C, muestreo digital, construcción de tensores, aprendizaje convolucional, exportación de parámetros, operaciones numéricas embebidas y comunicación con dos aplicaciones independientes. Podremos reentrenar y sustituir el encabezado generado sin reescribir las operaciones matemáticas, siempre que mantengamos las mismas familias de capas y el formato de entrada.

## Referencias técnicas y contrato

- [Documento técnico del equipo](https://docs.google.com/document/d/1bZeMxTfTOTlR1E4fMUDYKoUwN8P7prHjij0m1QDeGSI/edit).
- [TensorFlow: instalación con pip](https://www.tensorflow.org/install/pip).
- [Keras: Conv1D](https://keras.io/api/layers/convolution_layers/convolution1d/).
- [Keras: MaxPooling1D](https://keras.io/api/layers/pooling_layers/max_pooling1d/).
- [PlatformIO: plataforma Espressif32](https://github.com/platformio/platform-espressif32).

