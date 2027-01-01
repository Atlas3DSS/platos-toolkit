"""Offline matched-pair example for Compass and the two Spheres.

Put the three repositories on PYTHONPATH. All values are synthetic.
"""

import hashlib
import json
import math
from itertools import combinations

import platos_epistemic_sphere as knowledge
import platos_sphere as geometry
from platos_compass import BatonPair, BatonReading


def contradictions(rows, features, target):
    """Yield unordered witnesses with equal retained features."""
    for a, b in combinations(rows, 2):
        if features(a) == features(b) and target(a) != target(b):
            yield a, b


def bench(sigma):
    """Return a synthetic instrument. The learner sees only its readings."""

    def measure(u, v, w):
        return 10 + 3 * u + 2 * v + sigma * w

    return measure


def quote(action, gain, n, charge):
    """Use one utility unit per trial and price all fixed work together."""
    costs = dict(
        recognition=[1, 1],
        construction=[charge, charge],
        verification=[1, 1],
        retention=[0, 0],
        per_trial=[1, 1],
    )
    return dict(
        as_of=0,
        source="fixture-" + action,
        gain=[gain, gain],
        trials=n,
        costs=costs,
    )


def investigate(key, cache, price):
    """Construct offers without access to the withheld reading."""
    answers = dict.fromkeys(knowledge.QUERIES, "U")
    answers.update(retrieve="T" if cache else "F", experiment="T")
    offers = dict(
        recover=quote("recover", 6 if cache else 0, 0, 0),
        repeat=quote("repeat", 0, 1, 0),
        change_tool=quote("change", 6, 1, price),
    )
    return knowledge.read(
        **key, frame="utility", unit="points", offers=offers, queries=answers
    )


def exercise():
    """Compare two worlds, three prices and a withheld direction."""
    plan = BatonPair(
        scope="affine",
        chart="uv",
        radius=math.sqrt(2),
        opening_deg=90,
        curvature_bound=0,
        bound_receipt="toy",
    )
    results = []
    for label, measure in (("a", bench(1)), ("b", bench(-1))):
        seen = (measure(1, -1, 0), measure(1, 1, 0), measure(0, 0, 0))
        left, right, center = seen
        arms = [
            BatonReading(plan.pin, side, label + side, (x, x), 1)
            for side, x in zip(("left", "right", "center"), seen)
        ]
        compass = plan.observe(*arms)
        if compass["delta"] != (4, 4):
            raise ValueError("unexpected flat contrast")
        u = (left + right - 2 * center) / 2
        v = (right - left) / 2
        cases = []
        for cache, price in ((True, 1), (False, 1), (False, 5)):
            saved = measure(0, 0, -1) if cache else None
            prefix = json.dumps([seen, saved, price]).encode()
            key = dict(
                event=label,
                observer="bench",
                tick=0,
                state=hashlib.sha256(prefix).hexdigest(),
            )
            forecast = investigate(key, cache, price)
            # The projection has zero height by construction. The physical
            # normal is still unknown. Use a different frame after measuring.
            flat = geometry.read(
                **key,
                frame="observed-uv",
                unit="ticks",
                vector=[u, v, 0],
                error=0,
            )
            pair = knowledge.join(flat, forecast)
            pin = knowledge.pin(pair)
            choice = forecast["dominant"]
            if choice == "recover":
                g = saved
            elif choice == "change_tool":
                g = measure(0, 0, -1)
            elif choice == "stop":
                cases.append(
                    dict(choice=choice, estimate=None, pin=pin, forecast=pair)
                )
                continue
            else:
                raise ValueError("unexpected action")
            # The affine rule is declared before observing the positive pole.
            normal = center - g
            estimate = center + normal
            full = geometry.read(
                **dict(
                    key,
                    tick=1,
                    state=hashlib.sha256(
                        prefix + json.dumps(g).encode()
                    ).hexdigest(),
                ),
                frame="uvw",
                unit="ticks",
                vector=[u, v, normal],
                error=0,
            )
            actual = measure(0, 0, 1)
            payoff = (6 if actual == estimate else 0) - forecast["prices"][
                choice
            ][0]
            record = knowledge.witness(
                pair,
                pin,
                tick=2,
                action=choice,
                net=payoff,
                source="positive-pole",
            )
            if not record["in_bounds"] or actual != estimate:
                raise ValueError("withheld direction disagrees")
            cases.append(
                dict(
                    choice=choice,
                    estimate=estimate,
                    g=g,
                    actual=actual,
                    heading=full["heading"],
                    forecast=pair,
                    witness=record,
                )
            )
        if [v["choice"] for v in cases] != ["recover", "change_tool", "stop"]:
            raise ValueError("wrong cost boundary")
        results.append(dict(flat=seen, cases=cases))

    def target(row):
        return row["cases"][0]["actual"]

    def initial(row):
        return row["flat"]

    def refined(row):
        return row["flat"], row["cases"][0]["g"]

    counts = [
        len(list(contradictions(results, f, target)))
        for f in (initial, refined)
    ]
    if counts != [1, 0]:
        raise ValueError("expected one split")
    return dict(before=counts[0], after=counts[1], worlds=results)


if __name__ == "__main__":
    print(json.dumps(exercise(), indent=2, sort_keys=True, allow_nan=False))
