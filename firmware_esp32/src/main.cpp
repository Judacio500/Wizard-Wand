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
