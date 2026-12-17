"""java.util.Random (48-bit LCG). Used only to initialise GLVQ prototypes."""

from __future__ import annotations


class JavaRandom:
    MULTIPLIER = 0x5DEECE66D
    ADDEND = 0xB
    MASK = (1 << 48) - 1

    def __init__(self, seed: int) -> None:
        self.seed(seed)

    def seed(self, seed: int) -> None:
        self._seed = (int(seed) ^ self.MULTIPLIER) & self.MASK

    def next(self, bits: int) -> int:
        self._seed = (self._seed * self.MULTIPLIER + self.ADDEND) & self.MASK
        return self._seed >> (48 - bits)

    def next_int(self, bound: int | None = None) -> int:
        if bound is None:
            val = self.next(32)
            if val >= 2**31:
                val -= 2**32
            return val
        if bound <= 0:
            raise ValueError("bound must be positive")
        if bound & -bound == bound:
            return (bound * self.next(31)) >> 31
        while True:
            bits = self.next(31)
            val = bits % bound
            if bits - val + (bound - 1) >= 0:
                return val
