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
