"""Filtro de Bloom: sin falsos negativos; un falso positivo solo omite una recomendación válida."""
import math

import numpy as np


class FiltroBloom:
    def __init__(self, m, k):
        self.m, self.k = int(m), int(k)
        self.bits = np.zeros((self.m + 7) // 8, dtype=np.uint8)

    @staticmethod
    def tamano_para(n, p):
        """Bits m y número de funciones hash k óptimos para n elementos con probabilidad p."""
        n = max(1, n)
        m = max(8, math.ceil(-n * math.log(p) / (math.log(2) ** 2)))
        k = max(1, round(m / n * math.log(2)))
        return m, k

    def _posiciones(self, x):
        x = int(x)
        h1 = (x * 2654435761) & 0xFFFFFFFF
        h2 = (((x * 40503 + 12345) * 2246822519) & 0xFFFFFFFF) | 1
        return [(h1 + i * h2) % self.m for i in range(self.k)]     # doble hashing

    def agregar(self, x):
        for j in self._posiciones(x):
            self.bits[j >> 3] |= (1 << (j & 7))

    def __contains__(self, x):
        return all(self.bits[j >> 3] & (1 << (j & 7)) for j in self._posiciones(x))

    @property
    def nbytes(self):
        return self.bits.nbytes


def fpr_teorica(n, m, k):
    return (1 - math.exp(-k * n / m)) ** k
