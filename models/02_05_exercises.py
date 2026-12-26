"""Exercises of the gasoline blending notebook (02.05-Gasoline-Blending).

1. a third product with octane 89; 2. stricter limits on benzene and vapour
pressure; 3. low-benzene reformate instead of reformate and isomerate instead of
LSR, chosen with binary variables; mini-project: the value of one more gallon of
each stream when 1, 2 and 3 hold together, i.e. the highest purchase price.
"""

from _gasoline import PRODUCTS, STREAMS, blend

MIDGRADE = {"Midgrade": (2.82, 89, 0.0, 15.0, 1.1)}
ALTERNATIVES = [("Reformate", "Reformate LB"), ("LSR", "Isomerate")]


def strict(products):
    return {name: (price, octane, low, 9.0, 0.62) for name, (price, octane, low, _, _) in products.items()}


def with_available(gallons):
    return {name: (*row[:5], gallons.get(name, row[5])) for name, row in STREAMS.items()}


def solve():
    extended = with_available({"Reformate LB": 60000, "Isomerate": 35000})
    three = strict(PRODUCTS | MIDGRADE)
    profit_all, _, chosen = blend(three, extended, ALTERNATIVES)
    # value of more supply: one extra gallon of one stream, with the refinery configuration fixed
    final = with_available({name: (extended[name][5] if name in chosen else 0) for name in STREAMS})
    purchase_price = {}
    for name, row in final.items():
        more = final | {name: (*row[:5], row[5] + 1)}
        purchase_price[name] = blend(three, more)[0] - profit_all + row[4]
    profit_alternatives, _, choice = blend(strict(PRODUCTS), extended, ALTERNATIVES)
    return {
        "midgrade": blend(PRODUCTS | MIDGRADE)[0],
        "regulation": blend(strict(PRODUCTS))[0],
        "alternatives": profit_alternatives,
        "alternatives_chosen": sorted(set(choice) & {name for pair in ALTERNATIVES for name in pair}),
        "all_exercises": profit_all,
        "purchase_price": purchase_price,
    }


if __name__ == "__main__":
    print(solve())
