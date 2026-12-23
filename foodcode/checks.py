"""Checks on a drafted answer that do not need a model.

An answer goes out only if every rule it cites was in front of the model, and every measurement in it is
printed in one of those rules. Food safety answers are mostly numbers, and a wrong number that reads
well is the failure that hurts someone.
"""

import re

from .search import Hit

RULE = re.compile(r"(\d-\d{3,4}\.\d{2,3})((?:\([A-Za-z0-9]{1,4}\))*)")
SPELLED = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
WORDS = {word: str(n) for n, word in enumerate(SPELLED)}
WORDS |= {
    "twelve": "12",
    "fifteen": "15",
    "twenty": "20",
    "twenty-four": "24",
    "thirty": "30",
    "ninety": "90",
}
UNITS = {
    "f": r"°\s*f\b|degrees? f(?:ahrenheit)?\b|f\b",
    "c": r"°\s*c\b|degrees? c(?:elsius)?\b|c\b",
    "second": r"-?\s*seconds?\b|sec\b",
    "minute": r"-?\s*minutes?\b|min\b",
    "hour": r"-?\s*hours?\b|hrs?\b",
    "day": r"-?\s*(?:calendar |consecutive |business )?days?\b",
    "month": r"-?\s*months?\b",
    "year": r"-?\s*years?\b",
    "inch": r"-?\s*inch(?:es)?\b|\"",
    "cm": r"-?\s*(?:cm|centimeters?)\b",
    "mm": r"-?\s*(?:mm|millimeters?)\b",
    "ppm": r"-?\s*(?:ppm|mg/l|[“\"]mg/l[”\"])",
    "candle": r"-?\s*foot[- ]candles?\b",
    "lux": r"-?\s*lux\b",
    "psi": r"-?\s*(?:psi|pounds per square inch)\b",
    "percent": r"\s*(?:%|percent\b)",
}
NUMBER = r"(?<![\d.\-])(\d+(?:,\d{3})*(?:\.\d+)?)"
MEASURE = re.compile(
    NUMBER + r"\s*(?:" + "|".join(f"(?P<{name}>{pattern})" for name, pattern in UNITS.items()) + ")", re.I
)
SPAN = re.compile(NUMBER + r"\s*(?:-|–|to|or|and)\s*(?=" + NUMBER + r"\s*([^\d\s(]+))", re.I)


def _digits(text: str) -> str:
    pattern = r"\b(" + "|".join(sorted(WORDS, key=len, reverse=True)) + r")\b(?=[\s-])"
    return re.sub(pattern, lambda m: WORDS[m[0].lower()], text, flags=re.I)


def measurements(text: str) -> set[tuple[float, str]]:
    """{(165.0, "f"), (4.0, "hour")} from "165°F" and "four hours"."""
    text = _digits(text)
    text = SPAN.sub(lambda m: f"{m[1]} {m[3]} ", text)  # "50 to 99 ppm" is two measurements
    found = set()
    for match in MEASURE.finditer(text):
        unit = next(name for name in UNITS if match[name])
        found.add((float(match[1].replace(",", "")), unit))
    return found


def bare_numbers(text: str) -> set[float]:
    """Table cells carry their unit in the column heading, so numbers there stand alone."""
    return {float(n.replace(",", "")) for n in re.findall(NUMBER, _digits(text))}


def find_rule(rule: str, hits: list[Hit]) -> Hit | None:
    """The passage this rule was read in. A paragraph counts if it, or a part of it, is in the passage."""
    match = RULE.search(rule)
    if match is None:
        term = rule.strip().strip('"“”').lower()
        return next((h for h in hits if h.labels and h.labels[0].strip('"').lower() == term), None)
    section, label = match[1], match[2]
    inside = [h for h in hits if h.section == section]
    if not label:
        return inside[0] if inside else None
    return next((h for h in inside if any(own.startswith(label) for own in h.labels)), None)


def problems(answer: str, rules: list[str], hits: list[Hit], question: str = "") -> list[str]:
    """What is wrong with this draft, in words the model can act on. Empty means it may go out."""
    found = []
    if not rules:
        found.append("The answer cites no rule.")
    cited = []
    for rule in rules:
        hit = find_rule(rule, hits)
        if hit is None:
            found.append(f"{rule} is not in the passages, so it cannot be cited.")
        else:
            cited.append(hit)
    for mention in RULE.finditer(answer):
        if find_rule(mention[0], hits) is None and not any(mention[1] in h.body for h in cited):
            found.append(f"{mention[0]} is mentioned but is not in the passages.")
    printed = "\n".join(f"{h.body}\n{h.note}" for h in cited)
    allowed, loose = measurements(printed) | measurements(question), set()
    for hit in cited:
        if " | " in hit.body:
            loose |= bare_numbers(hit.body)
    for value, unit in sorted(measurements(answer) - allowed):
        if value not in loose:
            found.append(f"{value:g} {unit} is not printed in the cited rules.")
    return list(dict.fromkeys(found))
