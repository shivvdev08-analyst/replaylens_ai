"""Chi audit: the mean is sqrt(2)Gamma((k+1)/2)/Gamma(k/2).

A chi variable with k degrees of freedom is the
length (magnitude) of a k-dimensional standard
Gaussian vector, so it lives on [0, infinity) and
X^2 is chi-square with k degrees of freedom --
which is exactly where the traps come from. Its
centre measures split apart: mode = sqrt(k-1)
(k >= 1; 0 for k <= 1), median has no closed form
(found by bisection on the CDF; about
sqrt(k - 2/3)), mean = sqrt(2) Gamma((k+1)/2) /
Gamma(k/2), variance = k - mean^2 (always below
0.5, approaching 0.5 as k grows), sd =
sqrt(k - mean^2), and sqrt(E[X^2]) = sqrt(k) is
the rms length, none of them. "Chi distribution
with k = 4, so the mean is 2" passes judging
whenever 2 is grounded, even though sqrt(k) is
not any centre measure: the mode is sqrt(3) =
1.7321, the median 1.8321, the mean 1.8800, the
variance 0.4657 (not k = 4, which is E[X^2], and
not 2k = 8, which is the chi-square variance),
the sd 0.6824, P(X <= 2) = 0.5940 (not 0.5 --
sqrt(k) is not the median), f(2) = 0.5413, and
quoting that density as P(X = 2) confuses a
density with a point probability (always 0).
Quoting the chi-square mean k = 4 as the chi
mean is the other classic slip. Special cases:
k = 1 is the half-normal (mean sqrt(2/pi) =
0.7979, mode 0), k = 2 is Rayleigh with sigma 1
(mean 1.2533, mode 1), k = 3 is Maxwell-Boltzmann
with a = 1 (mean 1.5958, mode sqrt(2)).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from k stated
in the same sentence. The CDF is the regularised
lower incomplete gamma P(k/2, x^2/2), computed by
series / continued fraction (stdlib math has no
gammainc).

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(k <= 0, probability outside [0, 1],
negative variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "chi distribution"/"chi-distributed" and state
k (or degrees of freedom / df) with the claim --
"chi-square" sentences are explicitly skipped
(that is X^2, a different variable, already
audited), a bare Chi(k) is not parsed, noncentral
chi is not distinguished and conditional sentences
are not parsed. "About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

CHI_KINDS = (
    "wrong_probability", "wrong_density",
    "wrong_mean", "wrong_variance",
    "wrong_standard_deviation", "wrong_median",
    "wrong_mode", "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"chi[-\s]*squar|noncentral|given\s+that|conditional",
    re.IGNORECASE)
_NAME_RE = re.compile(
    r"\bchi[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_K_RES = (
    re.compile(
        rf"degrees\s+of\s+freedom\s*(?:k\s*)?"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?P<value>{_NUM})\s+degrees\s+of\s+freedom",
        re.IGNORECASE),
    re.compile(
        rf"\bdf\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bk\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_DENSITY_RES = (
    re.compile(
        rf"\bf\(\s*(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)\s*"
        rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"density\s+(?:at\s+)?(?:x\s*=\s*)?(?P<x>{_NUM})"
        rf"\s*(?:is|was|=|:)\s*{_APPROX}(?P<value>{_NUM})",
        re.IGNORECASE),
)
_MEAN_RE = re.compile(
    r"\bmean\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_VARIANCE_RE = re.compile(
    r"\bvariance\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_SD_RE = re.compile(
    r"(?:standard\s+deviation|(?-i:\bSD\b))\s*"
    r"(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_MEDIAN_RE = re.compile(
    r"\bmedian\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_MODE_RE = re.compile(
    r"\bmode\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _check(results, kind, label, raw, expected, claim,
           approx, workings, traps, percent=False):
    claimed = _num(raw.replace("%", "").strip())
    if percent:
        claimed /= 100.0
    tolerance = _tolerance(
        raw.replace("%", "").strip(), 1.0,
        expected * 100.0 if percent else expected, approx)
    if percent:
        tolerance /= 100.0
    if abs(claimed - expected) <= tolerance:
        results.append({"kind": None, "claim": claim})
        return
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(
        claimed, max(tolerance, 0.000001), expected, traps)
    results.append(_issue(kind, claim, detail))


def _gammainc_reg(a, x):
    """Regularised lower incomplete gamma P(a, x).

    Series expansion for x < a + 1, continued
    fraction for the complement Q(a, x) otherwise
    (Numerical Recipes gammp/gser/gcf).
    """
    if x <= 0:
        return 0.0
    log_factor = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        term = total = 1.0 / a
        n = 1
        while n < 1000:
            term *= x / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
            n += 1
        return total * math.exp(log_factor)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return 1.0 - math.exp(log_factor) * h


def _cdf(x, k):
    if x < 0:
        return 0.0
    return _gammainc_reg(k / 2.0, x * x / 2.0)


def _density(x, k):
    if x < 0:
        return 0.0
    if x == 0:
        if k > 1:
            return 0.0
        if k == 1:
            return math.sqrt(2.0 / math.pi)
        return math.inf  # unbounded at 0 for k < 1
    return math.exp(
        (k - 1.0) * math.log(x) - x * x / 2.0
        - (k / 2.0 - 1.0) * math.log(2.0)
        - math.lgamma(k / 2.0))


def _mean(k):
    return (math.sqrt(2.0)
            * math.exp(math.lgamma((k + 1.0) / 2.0)
                       - math.lgamma(k / 2.0)))


def _variance(k):
    return k - _mean(k) ** 2


def _mode(k):
    return math.sqrt(k - 1.0) if k >= 1 else 0.0


def _median(k):
    # No closed form: bisect the CDF (monotone on
    # [0, infinity)); sd < 0.71, so sqrt(k) + 10
    # is safely past the median.
    lo, hi = 0.0, math.sqrt(k) + 10.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _cdf(mid, k) < 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    k_match = _first(_K_RES, sentence)
    if k_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    density_matches = [
        m for pat in _DENSITY_RES
        for m in pat.finditer(sentence)]
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and not density_matches
            and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    k = _num(k_match.group("value"))
    if k <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"k = {_fmt(k)} is impossible: "
            "degrees of freedom must be positive")]

    for m in px_matches:
        op, raw_x, raw = (m.group("op"), m.group("x"),
                          m.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        if op == "=":
            expected = 0.0
        elif op in ("<=", "≤", "<"):
            expected = _cdf(x, k)
        else:
            expected = 1.0 - _cdf(x, k)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"chi distribution with k = {_fmt(k)}: "
            "P(X <= x) = P(k/2, x^2/2), the "
            "regularised lower incomplete gamma, "
            "for x >= 0 (0 below 0 -- the support "
            "starts at 0, it is a length), so "
            "P(X <= sqrt(k)) is not 0.5",
            [(_density(x, k) if op == "="
              and math.isfinite(_density(x, k)) else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (0.5 if abs(x - math.sqrt(k)) < 1e-9
              and op != "=" else None,
              "0.5 quoted at x = sqrt(k) -- sqrt(k) "
              "is the rms length sqrt(E[X^2]), not "
              "the median; more than half the mass "
              "lies below it"),
             (0.5 if abs(x - _mode(k)) < 1e-6
              and op != "=" else None,
              "0.5 quoted at the mode -- the mode "
              "sqrt(k-1) is the peak, not the "
              "median; less than half the mass "
              "lies below it"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the CDF and survival sum to 1")],
            percent="%" in raw)
    for m in density_matches:
        x, raw = _num(m.group("x")), m.group("value")
        label = f"the density f({_fmt(x)})"
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a density of {_fmt(_num(raw))} is "
                "impossible: densities are never negative "
                f"(here {label} = "
                f"{_fmt(_density(x, k))})"))
            continue
        if math.isinf(_density(x, k)):
            results.append(_issue(
                "wrong_density", claim,
                f"{label} is unbounded, not "
                f"{_fmt(_num(raw))} (for k < 1 the "
                "chi density diverges at x = 0)"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, k), claim, approx,
            "a chi density is x^(k-1) exp(-x^2/2) / "
            "(2^(k/2-1) Gamma(k/2)) for x >= 0 "
            "(0 below 0, and at x = 0 when k > 1), "
            "peaking at x = sqrt(k-1)",
            [(_cdf(x, k),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (_density(_mode(k), k)
              if abs(x) < 1e-9 and k > 1 else None,
              "the peak density quoted at x = 0 -- "
              "the density at 0 is 0 when k > 1 "
              "(the x^(k-1) factor); it peaks at "
              "the mode sqrt(k-1)")])
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), _mean(k),
            claim, approx,
            "a chi mean is sqrt(2) Gamma((k+1)/2) / "
            "Gamma(k/2), always below sqrt(k): "
            "mode < median < mean < sqrt(k)",
            [(math.sqrt(k),
              "sqrt(k) quoted as the mean -- that "
              "is the rms length sqrt(E[X^2]), not "
              "E[X]; rms > mean whenever the "
              "variance is positive"),
             (k,
              "k quoted as the mean -- k is the "
              "mean of X^2 (the chi-square mean), "
              "not of X itself"),
             (_mode(k),
              "the mode sqrt(k-1) quoted as the "
              "mean -- mode < median < mean for "
              "this right-skewed distribution"),
             (_median(k),
              "the median quoted as the mean -- "
              "mode < median < mean for this "
              "right-skewed distribution")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                "negative"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, _variance(k), claim, approx,
                "a chi variance is k - mean^2, always "
                "below 0.5 however large k grows",
                [(k,
                  "k quoted as the variance -- k is "
                  "E[X^2] (and the chi-square mean); "
                  "variance = E[X^2] - mean^2"),
                 (2.0 * k,
                  "2k quoted as the variance -- 2k "
                  "is the variance of X^2 (the "
                  "chi-square variance), not of X"),
                 (math.sqrt(_variance(k)),
                  "the sd quoted as the variance -- "
                  "square it to get the variance")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: "
                "standard deviations are never "
                "negative"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw,
                math.sqrt(_variance(k)), claim, approx,
                "a chi sd is sqrt(k - mean^2), always "
                "below sqrt(0.5) = 0.7071",
                [(math.sqrt(2.0 * k),
                  "sqrt(2k) quoted as the sd -- that "
                  "is the chi-square sd of X^2, not "
                  "the sd of X"),
                 (1.0,
                  "1 quoted as the sd -- each "
                  "Gaussian component has sd 1, but "
                  "the length's sd is sqrt(k - "
                  "mean^2), below 0.7071"),
                 (_variance(k),
                  "the variance quoted as the sd -- "
                  "take its square root")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"), _median(k),
            claim, approx,
            "a chi median has no closed form (about "
            "sqrt(k - 2/3)); half the mass lies "
            "above it, and none below 0",
            [(math.sqrt(k),
              "sqrt(k) quoted as the median -- "
              "sqrt(k) is the rms length; more "
              "than half the mass lies below it"),
             (_mode(k),
              "the mode sqrt(k-1) quoted as the "
              "median -- mode < median < mean "
              "for this right-skewed distribution"),
             (_mean(k),
              "the mean quoted as the median -- "
              "mode < median < mean for this "
              "right-skewed distribution")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), _mode(k), claim,
            approx,
            "a chi density peaks at x = sqrt(k-1) "
            "for k >= 1 (at 0 for k <= 1)",
            [(math.sqrt(k),
              "sqrt(k) quoted as the mode -- "
              "sqrt(k) is the rms length; the "
              "density peaks at sqrt(k-1)"),
             (_mean(k),
              "the mean quoted as the mode -- the "
              "density peaks at sqrt(k-1); the "
              "right tail pulls the mean right "
              "of the peak"),
             (0.0 if k > 1 else None,
              "0 quoted as the mode -- the support "
              "starts at 0 but for k > 1 the "
              "density there is 0; it peaks at "
              "sqrt(k-1)")])
    return results


def extract_chi_distribution(content: str) -> list[dict]:
    """Stated chi-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_chi_distribution(step.content)
        results.append({
            "step": step,
            "chi_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def chi_distribution(traces, *,
             agent_name: str | None = None,
             tag: str | None = None,
             limit: int = 10) -> dict:
    """Audit output steps for wrong chi maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in CHI_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "chi_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["chi_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["chi_claims_checked"] += checked
            if not result["issues"]:
                continue
            agent["steps_with_errors"] += 1
            agent["errors"] += len(result["issues"])
            traces_affected.add(trace.id)
            for issue in result["issues"]:
                by_kind[issue["kind"]] += 1
            worst.append({
                "trace_id": trace.id, "step_id": step.id,
                "agent_name": trace.agent_name,
                "input_preview": _preview(trace.input),
                "output_preview": _preview(step.content),
                "evidence_chunks": len(step.evidence_chunks),
                "chi_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["chi_claims_checked"]
        by_agent.append({
            **agent, "chi_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["chi_error_rate"] is None,
        -(a["chi_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_chi_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_chi_claims": steps_with_claims,
        "chi_claims_checked": claims_checked,
        "chi_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "chi_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated chi tail/point-probability, "
            "density, mean, variance, standard-"
            "deviation, median and mode claims in "
            "output steps are recomputed from k "
            "stated with them -- so a chi "
            "distribution with k = 4 has mode "
            "sqrt(k-1) = 1.7321, median 1.8321, "
            "mean sqrt(2) Gamma((k+1)/2) / "
            "Gamma(k/2) = 1.8800, variance "
            "k - mean^2 = 0.4657, sd 0.6824, "
            "P(X <= 2) = 0.5940 and f(2) = "
            "0.5413, not mean sqrt(k) = 2 (the "
            "rms length), mean k = 4 (the "
            "chi-square mean of X^2), P(X <= "
            "sqrt(k)) = 0.5, or variance k = 4 "
            "(E[X^2]; 2k = 8 is the chi-square "
            "variance). Chi-square sentences are "
            "skipped -- that is X^2, a different "
            "variable; noncentral chi is not "
            "distinguished and conditional "
            "sentences are not parsed. The judge "
            "checks that numbers appear in "
            "evidence, never recomputes the "
            "incomplete-gamma CDF or the gamma-"
            "ratio mean, so wrong chi maths "
            "passes judging whenever its numbers "
            "are grounded -- judge_passed=true "
            "on a worst step is exactly that "
            "case. Correct claims are counted, "
            "so the rate is null -- not zero -- "
            "when none was stated."),
    }
