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
