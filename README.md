# Wizard Wand AR v2

Código extraído de `docs/Wizard_Wand_AR_Guia.md` sin modificar los bloques de implementación. `firmware_esp32/src/main.cpp` contiene la versión final con el entorno `captura` por defecto; la versión inicial de la guía está en `docs/main_captura.cpp`.

El dataset CNN contiene únicamente la cabecera: las mediciones deben capturarse con la varita. `modelo_cnn.h` y `model_check.h` se generan en las celdas 30 y 31 del notebook después de entrenar. No se incluyen pesos ficticios. Los entornos `final` y `verificacion` requieren esos archivos.

Para recrear el entorno virtual en Windows (Git Bash desde la raíz):

```bash
python -m venv front/front_wand
source front/front_wand/Scripts/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name wizard_wand --display-name "Python (Wizard Wand)"
```

Sigue la guía incluida. No se incluye el venv ni binarios de compilación. Los directorios de la app móvil y el hardware quedan reservados para los demás integrantes.
