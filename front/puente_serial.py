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
