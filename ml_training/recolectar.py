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
