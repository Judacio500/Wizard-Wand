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
