"""Hull reformulation of "the first task ends before the second starts, or the other way round"."""

import gamspy as gp


def no_overlap(m, pairs, first, second, first_duration, second_duration, horizon):
    """Return the equations of the disjunction for every element of the set `pairs`.

    `first` and `second` are the start times of the two tasks, `first_duration` and
    `second_duration` their durations (plus cleaning time), all as expressions over
    the domain of `pairs`. Start times lie between 0 and `horizon`.
    """
    domain = pairs.domain
    d = gp.Set(m, "order", records=["first_leads", "second_leads"], description="disjuncts")
    y = gp.Variable(m, "y", type="binary", domain=[*domain, d], description="disjunct is active")
    first_copy = gp.Variable(m, "first_copy", type="positive", domain=[*domain, d])
    second_copy = gp.Variable(m, "second_copy", type="positive", domain=[*domain, d])
    names = ["choose", "gather_first", "gather_second", "first_leads", "second_leads"]
    choose, gather_first, gather_second, first_leads, second_leads = (
        gp.Equation(m, name, domain=domain) for name in names
    )
    first_bound, second_bound = (gp.Equation(m, name, domain=[*domain, d]) for name in ("first_bound", "second_bound"))

    row = pairs[tuple(domain)]
    choose[row] = gp.Sum(d, y[(*domain, d)]) == 1
    gather_first[row] = first == gp.Sum(d, first_copy[(*domain, d)])
    gather_second[row] = second == gp.Sum(d, second_copy[(*domain, d)])
    first_bound[row, d] = first_copy[(*domain, d)] <= horizon * y[(*domain, d)]
    second_bound[row, d] = second_copy[(*domain, d)] <= horizon * y[(*domain, d)]
    one, two = "first_leads", "second_leads"
    first_leads[row] = first_copy[(*domain, one)] + first_duration * y[(*domain, one)] <= second_copy[(*domain, one)]
    second_leads[row] = second_copy[(*domain, two)] + second_duration * y[(*domain, two)] <= first_copy[(*domain, two)]
    return [choose, gather_first, gather_second, first_bound, second_bound, first_leads, second_leads]
