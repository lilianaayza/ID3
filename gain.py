# Calculation of information gain

import pandas as pd
import numpy as np

from entropy import entropy


def gain(data, attr, target=None):
    class_name = target if target else data.columns[-1]
    gain_val = entropy(data, class_name)   # renamed to avoid shadowing the function
    S_len = len(data)
    categories = np.unique(data[attr])
    for c in categories:
        S_f = data[data[attr] == c]
        lenSf = len(S_f)
        gain_val -= (lenSf / S_len) * entropy(S_f, class_name)
    return gain_val