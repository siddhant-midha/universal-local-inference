"""Shared helper of the figure scripts: cp, the Clopper-Pearson interval of k failures in n shots."""
from scipy.stats import beta


def cp(k, n, conf=0.68):
    a = (1 - conf) / 2
    return (beta.ppf(a, k, n - k + 1) if k > 0 else 0.0), (beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0)
