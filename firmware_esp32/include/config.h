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
