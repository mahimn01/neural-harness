"""Grade MATH answers: take the LAST \\boxed{...} in the output and compare it with the gold answer.

Checker = the reference `is_equiv` from the MATH paper (Hendrycks et al. 2021,
github.com/hendrycks/math, `math_equivalence.py`): normalise both strings with
`strip_string` (drop \\left/\\right, spaces, degrees, \\$, units after "\\text{ ",
fix \\frac12 / a/b / \\sqrt3, 0.5 -> 1/2, drop a short "x =" prefix) and compare.

Three small, documented extensions (the blog graded with math-verify, which is more
lenient; these close the most common gaps without a symbolic engine):
  E1  unwrap \\text{..}, \\textbf{..}, \\mathrm{..}, \\mbox{..}  ("\\text{Evelyn}" == "Evelyn")
  E2  drop "{,}" and 3-digit thousands commas ("10{,}000" == "10000"), trailing ".", "$"
  E3  if both sides are plain numbers or \\frac{int}{int}, compare numerically (rel 1e-9)
"""

from __future__ import annotations

import re
from fractions import Fraction


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (or \\fbox{...}) in text, braces balanced; None if absent."""
    start = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if start < 0:
        return None
    i = text.find("{", start)
    if i < 0:
        return None
    # "\boxed 5" form: no brace directly after the command.
    head = text[start:i]
    if head not in ("\\boxed", "\\fbox"):
        m = re.match(r"\\(?:boxed|fbox)\s+([^\s$]+)", text[start:])
        return m.group(1) if m else None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None  # unbalanced (output cut mid-answer)


# --- Hendrycks et al. reference normalisation (verbatim logic) ---------------------

def _fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    for substr in substrs[1:]:
        new_str += "\\frac"
        if len(substr) > 0 and substr[0] == "{":
            new_str += substr
        else:
            if len(substr) < 2:
                return string
            a, b = substr[0], substr[1]
            if b != "{":
                new_str += "{" + a + "}{" + b + "}" + substr[2:]
            else:
                new_str += "{" + a + "}" + b + substr[2:]
    return new_str


def _fix_a_slash_b(string: str) -> str:
    parts = string.split("/")
    if len(parts) != 2:
        return string
    try:
        a, b = int(parts[0]), int(parts[1])
    except ValueError:
        return string
    if string != f"{a}/{b}":
        return string
    return "\\frac{" + str(a) + "}{" + str(b) + "}"


def _remove_right_units(string: str) -> str:
    # In MATH, "\text{ " (with a space) only ever introduces units.
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        if len(splits) == 2:
            return splits[0]
    return string


def _fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split and split[0] != "{":
            new_string += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_string += "\\sqrt" + split
    return new_string


def strip_string(string: str) -> str:
    string = string.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("^{\\circ}", "").replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "").replace("%", "")
    string = string.replace(" .", " 0.").replace("{.", "{0.")
    if not string:
        return string
    if string[0] == ".":
        string = "0" + string
    parts = string.split("=")
    if len(parts) == 2 and len(parts[0]) <= 2:
        string = parts[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    return _fix_a_slash_b(string)


# --- Extensions E1-E3 ------------------------------------------------------------

_WRAPPERS = re.compile(r"\\(?:text|textbf|mathrm|mbox|operatorname)\{([^{}]*)\}")
_THOUSANDS = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")
_FRAC = re.compile(r"^(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}$")


def _pre(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = _WRAPPERS.sub(lambda m: m.group(1), s)  # E1
    s = s.replace("{,}", "")  # E2
    if _THOUSANDS.match(s):
        s = s.replace(",", "")
    return s.rstrip(".").strip()


def _as_number(s: str) -> Fraction | None:
    m = _FRAC.match(s)
    if m:
        num, den = int(m.group(2)), int(m.group(3))
        if den == 0:
            return None
        v = Fraction(num, den)
        return -v if m.group(1) else v
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return Fraction(s)
    return None


def is_equiv(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    a, b = strip_string(_pre(pred)), strip_string(_pre(gold))
    if a == b:
        return True
    na, nb = _as_number(a), _as_number(b)  # E3
    if na is not None and nb is not None:
        return abs(na - nb) <= abs(nb) * Fraction(1, 10**9)
    return False


def grade(output_text: str, gold: str) -> tuple[str | None, bool]:
    pred = last_boxed(output_text)
    return pred, is_equiv(pred, gold)
