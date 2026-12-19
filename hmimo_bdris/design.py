"""Feasible RIS and RSMA designs.

These are not the manuscript's Meta-PPO policy. They build matrices that
satisfy the power, common-rate, and symmetric-unitary constraints, then keep
the candidate with the highest sum-rate.
"""

from __future__ import annotations

import numpy as np

from hmimo_bdris.system import (
    Link,
    effective_channels,
    feed_channels,
    group_symmetric_unitary,
    project_power,
    rsma_rates,
    sdma_rates,
    symmetric_unitary,
)


def alignment_matrix(link: Link) -> np.ndarray:
    """Matrix whose symmetric-unitary projection aligns the RIS path with LoS.

    The scalar f_k^H Theta (F h_k^LoS) is the inner product of the direct and
    cascaded channels. Summing over users gives one L by L target matrix.
    """
    size = link.ris_from_hmimo.shape[0]
    target = np.zeros((size, size), dtype=complex)
    for user in range(link.h_los.shape[0]):
        los = link.h_los[user]
        through_surface = link.ris_from_hmimo @ los
        target += np.outer(link.ris_to_user[user], np.conj(through_surface))
    return target


def diagonal_ris(link: Link) -> np.ndarray:
    """Single-connected BD-RIS. Under this model it is a diagonal RIS."""
    target = alignment_matrix(link)
    phases = np.exp(1j * np.angle(np.diag(target)))
    return np.diag(phases)


def fully_connected_ris(link: Link, rng: np.random.Generator, samples: int) -> list[np.ndarray]:
    """Identity, the aligned projection, and random symmetric unitary samples."""
    size = link.config.n_ris
    candidates = [
        np.eye(size, dtype=complex),
        symmetric_unitary(alignment_matrix(link)),
    ]
    for _ in range(samples):
        raw = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
        candidates.append(symmetric_unitary(raw))
    return candidates


def group_connected_ris(link: Link, rng: np.random.Generator, samples: int) -> list[np.ndarray]:
    """Same search, projected onto block-diagonal symmetric unitary matrices."""
    size = link.config.n_ris
    group = link.config.group_size
    candidates = [
        np.eye(size, dtype=complex),
        group_symmetric_unitary(alignment_matrix(link), group),
    ]
    for _ in range(samples):
        raw = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
        candidates.append(group_symmetric_unitary(raw, group))
    return candidates


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        return vector
    return vector / norm


def beam_directions(feed_gain: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Unit-norm common and private directions. Each item is (w_c, W_private)."""
    feeds, users = feed_gain.shape
    mrt = np.column_stack([_unit(feed_gain[:, user]) for user in range(users)])
    gram = feed_gain.conj().T @ feed_gain
    ridge = 1e-2 * np.trace(gram).real / users + 1e-12
    rzf_raw = feed_gain @ np.linalg.inv(gram + ridge * np.eye(users))
    rzf = np.column_stack([_unit(rzf_raw[:, user]) for user in range(users)])

    summed = _unit(np.sum(mrt, axis=1))
    weakest = mrt[:, int(np.argmin(np.linalg.norm(feed_gain, axis=0)))]
    directions = []
    for private in (mrt, rzf):
        for common in (summed, weakest):
            directions.append((common, private))
    return directions


def _best_rsma(link: Link, feed_gain: np.ndarray, pmax: float) -> dict:
    fractions = np.linspace(0.0, 0.6, 7)
    best = None
    for common, private in beam_directions(feed_gain):
        for fraction in fractions:
            private_power = (1.0 - fraction) * pmax / feed_gain.shape[1]
            common_power = fraction * pmax
            columns = [common * np.sqrt(common_power)]
            columns.extend(private[:, user] * np.sqrt(private_power) for user in range(private.shape[1]))
            precoder = project_power(np.column_stack(columns), link.aperture, pmax)
            rates = rsma_rates(feed_gain, precoder, link.noise_w)
            if best is None or rates["sum_spectral_efficiency"] > best["sum_spectral_efficiency"]:
                best = rates
                best["common_fraction"] = float(fraction)
    return best


def optimize_diagonal(link: Link, pmax: float) -> np.ndarray:
    """One coordinate pass over the RIS phases, scored by the RSMA sum-rate."""
    phases = np.diag(diagonal_ris(link)).copy()
    grid = np.exp(1j * np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False))
    best = evaluate_ris(link, np.diag(phases), pmax)["sum_spectral_efficiency"]
    for index in range(phases.size):
        chosen = phases[index]
        local = best
        for phase in grid:
            trial = phases.copy()
            trial[index] = phase
            value = evaluate_ris(link, np.diag(trial), pmax)["sum_spectral_efficiency"]
            if value > local + 1e-6:
                local = value
                chosen = phase
        phases[index] = chosen
        best = local
    return np.diag(phases)


def evaluate_ris(link: Link, theta: np.ndarray | None, pmax: float) -> dict:
    """Best RSMA sum-rate over the closed-form beam grid for one RIS matrix."""
    gains = feed_channels(link, effective_channels(link, theta))
    rates = _best_rsma(link, gains, pmax)
    rates["sum_rate_mbps"] = rates["sum_spectral_efficiency"] * link.config.bandwidth_hz / 1e6
    return rates


def evaluate_sdma(link: Link, theta: np.ndarray | None, pmax: float) -> dict:
    """SDMA reference: the same private beams, with no common stream."""
    gains = feed_channels(link, effective_channels(link, theta))
    users = gains.shape[1]
    best = None
    for _common, private in beam_directions(gains):
        scaled = private * np.sqrt(pmax / users)
        precoder = project_power(scaled, link.aperture, pmax)
        rates = sdma_rates(gains, precoder, link.noise_w)
        if best is None or rates["sum_spectral_efficiency"] > best["sum_spectral_efficiency"]:
            best = rates
    best["sum_rate_mbps"] = best["sum_spectral_efficiency"] * link.config.bandwidth_hz / 1e6
    return best


def best_architecture(
    link: Link,
    name: str,
    candidates: list[np.ndarray | None],
    pmax: float,
) -> dict:
    best = None
    for theta in candidates:
        rates = evaluate_ris(link, theta, pmax)
        if best is None or rates["sum_spectral_efficiency"] > best["sum_spectral_efficiency"]:
            best = rates
            best["architecture"] = name
    return best
