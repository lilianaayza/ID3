import pandas as pd
import numpy as np

data = pd.read_csv("discrete_heart_attack_data.csv")
def entropy(data, atr):
    # Necesito calcular las probabilidades
    # Para cadata columna (atributo)
    # vamos a tener valores únicos
    etr = 0
    total = len( data[atr])
    for val in np.unique( data[atr]):
        p = np.sum(data[atr] == val) / total

        if p == 0:
            etr += 0

        if p > 0:
            etr += -p * np.log2(p)
    return etr
