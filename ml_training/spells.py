SPELLS = (
    "Descendo", "Ascendio", "Incendio", "Aguamenti",
    "Wingardium Leviosa", "Expelliarmus", "Stupefy", "Expecto Patronum",
    "Avada Kedavra", "Arresto Momentum", "Herbivicus", "Specialis Revelio",
    "Flipendo", "Locomotor", "Lumos", "Nox",
)
NUM_CLASSES = len(SPELLS)
SAMPLES = 80
CHANNELS = 6
PERIOD_US = 18750
SAMPLE_RATE = 1_000_000 / PERIOD_US
AXES = ("ax", "ay", "az", "gx", "gy", "gz")
FEATURE_COLUMNS = [
    f"{axis}_{t:02d}"
    for t in range(SAMPLES)
    for axis in AXES
]
