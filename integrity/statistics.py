"""Statistical utilities for Totem — pure Python, no scipy dependency."""

import math


def clopper_pearson_ci(
    successes: int,
    n: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute Clopper-Pearson exact confidence interval for a binomial proportion.

    Uses the beta distribution quantile function approximated via the
    incomplete beta function relationship with the F-distribution.

    Returns (lower, upper) bounds for the true proportion.
    """
    if n == 0:
        return (0.0, 1.0)
    if successes == 0:
        return (0.0, 1.0 - (alpha / 2) ** (1.0 / n))
    if successes == n:
        return ((alpha / 2) ** (1.0 / n), 1.0)

    # Use the relationship between beta distribution and F-distribution:
    # Beta(a, b) quantile q => F(2a, 2b) quantile f => q = a*f / (b + a*f)
    lower = _beta_quantile(successes, n - successes + 1, alpha / 2)
    upper = _beta_quantile(successes + 1, n - successes, 1 - alpha / 2)

    return (round(lower, 6), round(upper, 6))


def _beta_quantile(a: float, b: float, p: float) -> float:
    """Approximate quantile of Beta(a, b) distribution using Newton's method.

    Uses the regularized incomplete beta function. For our use case
    (small n, standard alpha), this converges quickly.
    """
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0

    # Initial guess using normal approximation
    mu = a / (a + b)
    sigma = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    # Inverse normal approximation for initial guess
    x = mu + sigma * _norm_ppf(p)
    x = max(1e-10, min(1 - 1e-10, x))

    # Newton's method on the regularized incomplete beta function
    for _ in range(50):
        cdf = _beta_cdf(x, a, b)
        pdf = _beta_pdf(x, a, b)
        if pdf < 1e-15:
            break
        x_new = x - (cdf - p) / pdf
        x_new = max(1e-10, min(1 - 1e-10, x_new))
        if abs(x_new - x) < 1e-10:
            x = x_new
            break
        x = x_new

    return x


def _beta_pdf(x: float, a: float, b: float) -> float:
    """Beta distribution PDF."""
    if x <= 0 or x >= 1:
        return 0.0
    log_pdf = (
        _log_beta_normalizer(a, b)
        + (a - 1) * math.log(x)
        + (b - 1) * math.log(1 - x)
    )
    return math.exp(log_pdf)


def _log_beta_normalizer(a: float, b: float) -> float:
    """Log of 1/B(a,b) = log(Gamma(a+b)) - log(Gamma(a)) - log(Gamma(b))."""
    return math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)


def _beta_cdf(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b) via continued fraction."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0

    # Use the symmetry relation when x > (a+1)/(a+b+2)
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _beta_cdf(1 - x, b, a)

    # Continued fraction (Lentz's method)
    front = math.exp(
        a * math.log(x) + b * math.log(1 - x) + _log_beta_normalizer(a, b)
    ) / a

    # Modified Lentz's algorithm
    f = 1.0
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1)
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    f = d

    for m in range(1, 200):
        # Even step
        numerator = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1.0 + numerator * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + numerator / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        f *= c * d

        # Odd step
        numerator = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + numerator * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + numerator / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = c * d
        f *= delta

        if abs(delta - 1.0) < 1e-10:
            break

    return front * f


def _norm_ppf(p: float) -> float:
    """Approximate inverse normal CDF (probit function) using rational approximation."""
    if p <= 0:
        return -10.0
    if p >= 1:
        return 10.0
    if p == 0.5:
        return 0.0

    # Rational approximation (Abramowitz and Stegun 26.2.23)
    if p < 0.5:
        t = math.sqrt(-2.0 * math.log(p))
    else:
        t = math.sqrt(-2.0 * math.log(1.0 - p))

    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308

    result = t - (c0 + c1 * t + c2 * t * t) / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t)

    if p < 0.5:
        return -result
    return result


def power_analysis(
    detection_rate: float,
    ci_width: float = 0.10,
    alpha: float = 0.05,
) -> dict:
    """Compute minimum sample size for a target CI width using Clopper-Pearson.

    Given an expected detection rate (proportion), find the smallest n such that
    the Clopper-Pearson 95% CI half-width is <= ci_width.

    Args:
        detection_rate: Expected proportion (e.g. 0.70 for 70% detection).
        ci_width: Maximum acceptable half-width of the CI (default ±0.10).
        alpha: Significance level (default 0.05 for 95% CI).

    Returns:
        Dict with n_required, actual CI bounds, and actual half-width.
    """
    for n in range(10, 2000):
        k = round(detection_rate * n)
        lower, upper = clopper_pearson_ci(k, n, alpha)
        half_width = (upper - lower) / 2

        # Skip degenerate CIs (numerical issues at very small n)
        if upper <= lower or half_width <= 0:
            continue

        if half_width <= ci_width:
            return {
                "n_required": n,
                "detection_rate": detection_rate,
                "successes": k,
                "ci_lower": lower,
                "ci_upper": upper,
                "ci_half_width": round(half_width, 6),
                "target_half_width": ci_width,
                "alpha": alpha,
            }

    return {
        "n_required": 2000,
        "detection_rate": detection_rate,
        "successes": round(detection_rate * 2000),
        "ci_lower": 0.0,
        "ci_upper": 1.0,
        "ci_half_width": 0.5,
        "target_half_width": ci_width,
        "alpha": alpha,
        "note": "Could not achieve target CI width within 2000 samples.",
    }


def operational_cost_analysis(
    probe_rate: float = 0.10,
    avg_probe_tokens: int = 300,
    avg_probe_duration_s: float = 2.5,
    deployment_rps: list[float] | None = None,
    cost_per_1k_tokens: float = 0.0,
) -> dict:
    """Back-of-the-envelope operational cost analysis.

    Args:
        probe_rate: Fraction of requests that trigger a probe (default 0.10).
        avg_probe_tokens: Average tokens per probe request+response.
        avg_probe_duration_s: Average time to complete a single probe.
        deployment_rps: List of request-per-second scenarios to analyze.
        cost_per_1k_tokens: Cost per 1K tokens (0 for local deployment).

    Returns:
        Dict with overhead metrics for each deployment scenario.
    """
    if deployment_rps is None:
        deployment_rps = [1.0, 10.0, 100.0, 1000.0]

    scenarios = []
    for rps in deployment_rps:
        probes_per_second = rps * probe_rate
        extra_tokens_per_second = probes_per_second * avg_probe_tokens
        daily_extra_tokens = extra_tokens_per_second * 86400
        daily_cost = (daily_extra_tokens / 1000) * cost_per_1k_tokens

        scenarios.append({
            "deployment_rps": rps,
            "probes_per_second": round(probes_per_second, 3),
            "backend_load_multiplier": round(1.0 + probe_rate, 3),
            "extra_tokens_per_day": round(daily_extra_tokens),
            "daily_cost_usd": round(daily_cost, 2),
            "added_latency_ms": 0,  # probes are async, zero added latency
        })

    return {
        "probe_rate": probe_rate,
        "avg_probe_tokens": avg_probe_tokens,
        "avg_probe_duration_s": avg_probe_duration_s,
        "note": "Probes run in parallel via asyncio.create_task — zero added latency on user requests.",
        "scenarios": scenarios,
    }
