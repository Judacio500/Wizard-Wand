#pragma once
#include <Arduino.h>
#include <math.h>
#include "config.h"
#include "modelo_cnn.h"

constexpr int C1_T = MODEL_SAMPLES - MODEL_K1 + 1;
constexpr int P1_T = C1_T / 2;
constexpr int C2_T = P1_T - MODEL_K2 + 1;
constexpr int P2_T = C2_T / 2;
static_assert(SAMPLES == MODEL_SAMPLES, "Cantidad de muestras incompatible");
static_assert(CHANNELS == MODEL_CHANNELS, "Cantidad de canales incompatible");
static_assert(NUM_CLASSES == MODEL_CLASSES, "Cantidad de clases incompatible");
static_assert(P2_T * MODEL_F2 == MODEL_FLAT, "Dimension Flatten incorrecta");

static float cnn_input[SAMPLES][CHANNELS];
static float cnn_conv1[C1_T][MODEL_F1];
static float cnn_pool1[P1_T][MODEL_F1];
static float cnn_conv2[C2_T][MODEL_F2];
static float cnn_pool2[P2_T][MODEL_F2];
static float cnn_flat[MODEL_FLAT];
static float cnn_dense[MODEL_DENSE];
static float cnn_logits[NUM_CLASSES];

inline float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

template <int T, int C, int K, int F, int OUT_T>
void conv1d(const float (&input)[T][C],
            const float (&weights)[K][C][F],
            const float (&bias)[F],
            float (&output)[OUT_T][F]) {
    static_assert(OUT_T == T - K + 1, "Dimension de convolucion incorrecta");
    for (int t = 0; t < OUT_T; t++) {
        for (int f = 0; f < F; f++) {
            float acc = bias[f];
            for (int k = 0; k < K; k++) {
                for (int c = 0; c < C; c++) {
                    acc += input[t + k][c] * weights[k][c][f];
                }
            }
            output[t][f] = relu(acc);
        }
    }
}

template <int T, int C, int OUT_T>
void maxpool1d(const float (&input)[T][C], float (&output)[OUT_T][C]) {
    static_assert(OUT_T == T / 2, "Dimension de pooling incorrecta");
    for (int t = 0; t < OUT_T; t++) {
        for (int c = 0; c < C; c++) {
            float a = input[2 * t][c];
            float b = input[2 * t + 1][c];
            output[t][c] = a > b ? a : b;
        }
    }
}

template <int T, int C, int OUT>
void flatten(const float (&input)[T][C], float (&output)[OUT]) {
    static_assert(OUT == T * C, "Dimension Flatten incorrecta");
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < C; c++) {
            output[t * C + c] = input[t][c];
        }
    }
}

template <int IN, int OUT>
void dense(const float (&input)[IN], const float (&weights)[IN][OUT],
           const float (&bias)[OUT], float (&output)[OUT], bool activarRelu) {
    for (int j = 0; j < OUT; j++) {
        float acc = bias[j];
        for (int i = 0; i < IN; i++) {
            acc += input[i] * weights[i][j];
        }
        output[j] = activarRelu ? relu(acc) : acc;
    }
}

template <int N>
void softmax(const float (&logits)[N], float (&probs)[N]) {
    float maxLogit = logits[0];
    for (int i = 1; i < N; i++) {
        if (logits[i] > maxLogit) maxLogit = logits[i];
    }
    float suma = 0.0f;
    for (int i = 0; i < N; i++) {
        probs[i] = expf(logits[i] - maxLogit);
        suma += probs[i];
    }
    for (int i = 0; i < N; i++) probs[i] /= suma;
}

inline void inferirCNN(const float (&ventana)[SAMPLES][CHANNELS],
                       float (&probs)[NUM_CLASSES]) {
    for (int t = 0; t < SAMPLES; t++) {
        for (int c = 0; c < CHANNELS; c++) {
            cnn_input[t][c] = (ventana[t][c] - SCALER_MEAN[c]) / SCALER_STD[c];
        }
    }
    conv1d(cnn_input, CONV1_W, CONV1_B, cnn_conv1);
    maxpool1d(cnn_conv1, cnn_pool1);
    conv1d(cnn_pool1, CONV2_W, CONV2_B, cnn_conv2);
    maxpool1d(cnn_conv2, cnn_pool2);
    flatten(cnn_pool2, cnn_flat);
    dense(cnn_flat, DENSE1_W, DENSE1_B, cnn_dense, true);
    dense(cnn_dense, DENSE2_W, DENSE2_B, cnn_logits, false);
    softmax(cnn_logits, probs);
}

inline int obtenerClase(const float (&probs)[NUM_CLASSES]) {
    int mejor = 0;
    for (int i = 1; i < NUM_CLASSES; i++) {
        if (probs[i] > probs[mejor]) mejor = i;
    }
    return mejor;
}
