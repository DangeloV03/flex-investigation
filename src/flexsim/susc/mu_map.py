"""Read epsilon -> mu_coex from a coex manage.csv (or a fitted_mu.csv)."""

from __future__ import annotations

import csv


def _matches(row: dict, field: str, val) -> bool:
    """True if row[field] equals val (numeric-tolerant), or val is None (no filter)."""
    if val is None:
        return True
    raw = row.get(field, "")
    try:
        return abs(float(raw) - float(val)) < 1e-9
    except (TypeError, ValueError):
        return str(raw) == str(val)


def load_mu_map(
    path: str, *, delta_f=None, delta_mu=None, k=None, scheme=None
) -> dict[float, float]:
    """Map epsilon -> mu_coex_FITTED from a coex manage CSV.

    Rows with blank/NaN mu_coex_FITTED are skipped. When scheme params are given,
    only rows matching them are used (lets one CSV hold multiple schemes safely).
    """
    mu_map: dict[float, float] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            mu = (row.get("mu_coex_FITTED") or "").strip()
            if mu.lower() in ("", "nan"):
                continue
            if not (
                _matches(row, "delta_f", delta_f)
                and _matches(row, "delta_mu", delta_mu)
                and _matches(row, "k", k)
                and _matches(row, "scheme", scheme)
            ):
                continue
            try:
                eps_key = round(float(row["epsilon"]), 6)
            except (KeyError, TypeError, ValueError):
                continue
            mu_map[eps_key] = float(mu)
    return mu_map
