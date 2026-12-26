"""Blending refinery streams into regular and premium gasoline (02.05-Gasoline-Blending)."""

from _gasoline import blend


def solve():
    profit, x, _ = blend()
    return {"objective": profit, "volume": sum(x.values()), "x": x}


if __name__ == "__main__":
    print(solve())
