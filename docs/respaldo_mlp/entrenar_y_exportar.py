import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = np.loadtxt("dataset.csv", delimiter=",", skiprows=1)
X = data[:, 1:]
y = data[:, 0].astype(int)

print(f"Muestras totales cargadas: {len(y)}")
for c in range(4):
    print(f"  Clase {c}: {np.sum(y == c)} muestras")

pipe = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=0.02,
        max_iter=1500,
        random_state=42,
    ),
)

scores = cross_val_score(pipe, X, y, cv=5)
print(f"\nPrecisión estimada (validación cruzada): {scores.mean() * 100:.2f}% (+/- {scores.std() * 100:.2f}%)")

pipe.fit(X, y)
scaler = pipe.named_steps["standardscaler"]
mlp = pipe.named_steps["mlpclassifier"]

def fmt_1d(arr):
    return "{ " + ", ".join(f"{v:.7f}f" for v in arr) + " }"

def fmt_2d(mat):
    filas = ["  { " + ", ".join(f"{v:.7f}f" for v in row) + " }" for row in mat]
    return "{\n" + ",\n".join(filas) + "\n}"

ruta_header = "../include/modelo_tinyml.h"
with open(ruta_header, "w") as f:
    f.write("#ifndef MODELO_TINYML_H\n#define MODELO_TINYML_H\n\n")
    f.write(f"const float SCALER_MEAN[48] = {fmt_1d(scaler.mean_)};\n\n")
    f.write(f"const float SCALER_SCALE[48] = {fmt_1d(scaler.scale_)};\n\n")
    f.write(f"const float W1[48][32] = {fmt_2d(mlp.coefs_[0])};\n\n")
    f.write(f"const float B1[32] = {fmt_1d(mlp.intercepts_[0])};\n\n")
    f.write(f"const float W2[32][16] = {fmt_2d(mlp.coefs_[1])};\n\n")
    f.write(f"const float B2[16] = {fmt_1d(mlp.intercepts_[1])};\n\n")
    f.write(f"const float W3[16][4] = {fmt_2d(mlp.coefs_[2])};\n\n")
    f.write(f"const float B3[4] = {fmt_1d(mlp.intercepts_[2])};\n\n")
    f.write("#endif // MODELO_TINYML_H\n")

print(f"\nModelo embebido exportado a: {ruta_header}")