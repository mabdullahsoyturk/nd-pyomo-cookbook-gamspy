"""Transportation from two factories to six cities, with marginal costs (03.01-Transportation-Networks).

The notebook's text gives supplies of 550 and 700 tons, its code uses 600 and
650. The main result uses the code, `objective_text_supply` the text.
"""

from _transport import transport


def solve():
    result = transport({"Arn": 600, "Gou": 650})
    result["objective_text_supply"] = transport({"Arn": 550, "Gou": 700})["objective"]
    return result


if __name__ == "__main__":
    print(solve())
