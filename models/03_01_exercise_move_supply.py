"""Exercise: move 50 tons of supply from Gouda to Arnhem (03.01-Transportation-Networks)."""

from _transport import transport


def solve():
    before = transport({"Arn": 600, "Gou": 650})["objective"]
    after = transport({"Arn": 650, "Gou": 600})["objective"]
    return {"objective": after, "saving": before - after}


if __name__ == "__main__":
    print(solve())
