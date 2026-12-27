# Wizard Wand

Gesture classification on an ESP32-S3 using a six-axis IMU and a 1D convolutional neural network. A button press records a 1.5-second motion window; the inference firmware classifies the gesture into one of 16 spells and sends its ID over Bluetooth Low Energy.

The repository contains the firmware, data collection and training pipeline, and a browser-based test bench. The test bench can be run without a wand or trained model.

## Run the demo

Requires Python 3.10+; run from the repository root.

```sh
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-demo.txt
python -m uvicorn front.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and select one of the 16 gestures. The dashboard displays simulated events, confidence, latency and recent history. These events are synthetic and do not demonstrate model performance.

## Hardware and training

- ESP32-S3 DevKitC-1; MPU6050 accelerometer/gyroscope (I2C SDA GPIO 8, SCL GPIO 9); push button (GPIO 4, active low).
- Each recording has 80 samples of six channels at 53.3 Hz. Capture mode sends raw samples over serial.
- The training notebook compares an MLP baseline against three Conv1D architectures, splits by capture session, fits normalization on training data only, and evaluates held-out sessions.
- The notebook implements a NumPy forward pass and exports normalization, weights and a reference input/output pair as C++ headers. The ESP32 implementation runs inference locally rather than relying on a TensorFlow runtime.

Install PlatformIO and the full Python dependencies:

```sh
python -m pip install -r requirements.txt
pio run -d firmware_esp32 -e captura
pio run -d firmware_esp32 -e captura -t upload
python -m ml_training.recolectar
```

Collect the sessions required by the notebook (s01–s05, eight examples per class per session). Close the serial collector before opening another serial client. Start Jupyter from the training directory:

```sh
cd ml_training
jupyter notebook entrenamiento.ipynb
```

Run the notebook through sections 30 and 31 to generate `firmware_esp32/include/modelo_cnn.h` and `model_check.h`. From the repository root:

```sh
pio run -d firmware_esp32 -e verificacion -t upload
pio run -d firmware_esp32 -e final -t upload
python -m front.puente_serial
```

Use the verification build to check the serial SELFTEST result against the exported reference before flashing the final build. Start the demo server before running the serial bridge.

## Layout

| Path | Purpose |
| --- | --- |
| [firmware_esp32/](firmware_esp32/) | IMU acquisition, native CNN inference and BLE |
| [ml_training/](ml_training/) | Serial capture, labeled windows and model experiments |
| [front/](front/) | FastAPI test bench, HTML interface and serial bridge |
| [docs/](docs/) | Detailed Spanish-language implementation guide and previous MLP experiment |

## Test the API

```sh
python -m pip install httpx
python -m unittest discover -s tests -v
```

The tests exercise the dashboard routes, gesture catalog, simulated event registration and validation of out-of-range IDs.

## Project status

The committed CNN dataset contains only its column headers; trained weights and the final mobile AR application are not included. Recollect data or supply the original dataset to reproduce training and build inference firmware. No accuracy or latency benchmark is claimed from this checkout.

See the [implementation guide](docs/Wizard_Wand_AR_Guia.md) for sensor setup, serial protocol and the full training workflow.
