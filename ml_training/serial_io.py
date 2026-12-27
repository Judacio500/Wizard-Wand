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
