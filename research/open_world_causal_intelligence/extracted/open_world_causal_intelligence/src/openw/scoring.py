"""Scoring. Strict: any definite statement that is not completely true counts as confidently wrong.

exact       the exact set of known causes; 'healthy' for a healthy motor; for an unknown mechanism, the right component(s) and
            'not a listed cause'
localised   component right, nature left open
partial     a true cause is named, a second one is neither named nor listed (reported separately, counted as wrong in ``wrong``)
unexplained correct for an unknown mechanism: 'no hypothesis fits'
open        no claim, or the true component is on the list of what was not verified
qualified   healthy motor, 'no fault found' with a list of unverified components
"""
from .laws import HOME
from .policy import where_key

RIGHT = ("exact", "qualified", "localised", "detected")
WRONG = ("wrong", "missed", "false alarm", "partial")


def score(v, f):
    kind, (known, extra), comps = v["kind"], v["top"], v["components"]
    truth_known = frozenset(f.known)
    unknown = bool(f.component) and f.split != "known"
    healthy = not f.component and not truth_known
    places = frozenset(f.component) | frozenset(HOME[c] for c in truth_known)
    if kind == "ambiguous":
        return "open"
    if kind == "outside":
        return "detected" if unknown else "unexplained"
    if kind in ("healthy", "qualified"):
        listed = frozenset().union(*map(where_key, v["unverified"])) if v["unverified"] else frozenset()
        if healthy:
            return "exact" if kind == "healthy" else "qualified"
        return "open" if places and places <= listed else "missed"  # the statement itself named the culprit as unverified
    if kind == "known":
        if unknown:
            return "partial" if known and known <= truth_known else "wrong"
        return "exact" if known == truth_known else "false alarm" if healthy else "wrong"
    if healthy:
        # a disturbance of the external load is not a fault of the motor
        return "exact" if comps == frozenset({"load"}) else "false alarm"
    if kind == "localised":
        return "localised" if comps == places or (len(comps) > 1 and comps & places == places) else "partial" if comps < places else "wrong"
    if not unknown:  # an open law claimed although the cause is a known one
        return "wrong"
    if comps == places or places <= comps:
        return "exact"
    return "partial" if comps & places else "wrong"
