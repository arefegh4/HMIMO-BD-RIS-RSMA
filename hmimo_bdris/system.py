"""Geometry, spherical-wave channels, feed network, and RSMA rates.

The equations follow the system model of the under-review manuscript
"Meta-Reinforcement Learning for Joint Beamforming and Beyond-Diagonal RIS
Optimization in Near-Field Holographic MIMO". Numeric constants that the
manuscript leaves symbolic are arguments of Config, not hidden fits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C_LIGHT = 299_792_458.0
K_BOLTZMANN = 1.380649e-23


@dataclass(frozen=True)
class Config:
    """Table I geometry, plus the constants the table does not list.

    eta, feed attenuation, feed wavenumber, and the noise variance are not
    given numeric values in the manuscript. The defaults below are stated
    modeling choices: unit path gain and a lossless in-phase feed. The noise
    used for rates is set by reference_snr_db, not by fitting a figure.
    """

    fc_hz: float = 28e9
    bandwidth_hz: float = 0.18e6
    ny: int = 16
    nz: int = 16
    n_feeds: int = 8
    lx: int = 8
    ly: int = 8
    pmax_w: float = 15.0
    temperature_k: float = 290.0
    eta: complex = 1.0 + 0.0j
    alpha_per_m: float = 0.0
    beta_per_m: float = 0.0
    reference_snr_db: float = 10.0
    reference_power_w: float = 15.0
    group_size: int = 4
    hmimo_center: tuple = (0.0, 0.0, 0.0)
    ris_center: tuple = (0.5, 0.0, 0.5)
    user_positions: tuple = (
        (1.0, -0.1, 0.0),
        (1.0, -0.0333, 0.0),
        (1.0, 0.0333, 0.0),
        (1.0, 0.1, 0.0),
    )

    @property
    def wavelength_m(self) -> float:
        return C_LIGHT / self.fc_hz

    @property
    def spacing_m(self) -> float:
        return self.wavelength_m / 2.0

    @property
    def n_elements(self) -> int:
        return self.ny * self.nz

    @property
    def n_ris(self) -> int:
        return self.lx * self.ly

    @property
    def n_users(self) -> int:
        return len(self.user_positions)

    @property
    def elements_per_feed(self) -> int:
        if self.n_elements % self.n_feeds != 0:
            raise ValueError("N must be divisible by the number of feeds")
        return self.n_elements // self.n_feeds

    @property
    def thermal_noise_w(self) -> float:
        """kTB. Not used for the reported rates; Table I does not give sigma^2."""
        return K_BOLTZMANN * self.temperature_k * self.bandwidth_hz


@dataclass(frozen=True)
class Link:
    """Channels and the feed network for one geometry."""

    config: Config
    h_los: np.ndarray  # (K, N)
    ris_from_hmimo: np.ndarray  # (L, N), the paper's F
    ris_to_user: np.ndarray  # (K, L), rows are f_k
    feed_response: np.ndarray  # (N,) diagonal of H
    feed_map: np.ndarray  # (N, Nf), the paper's Q
    noise_w: float

    @property
    def aperture(self) -> np.ndarray:
        """Radiated map H Q, shape (N, Nf)."""
        return self.feed_response[:, None] * self.feed_map


def upa_yz(count_y: int, count_z: int, spacing: float, center: tuple) -> np.ndarray:
    """Element coordinates of a UPA on a plane of constant x."""
    ys = (np.arange(count_y) - (count_y - 1) / 2.0) * spacing
    zs = (np.arange(count_z) - (count_z - 1) / 2.0) * spacing
    points = np.empty((count_y * count_z, 3), dtype=float)
    index = 0
    for y in ys:
        for z in zs:
            points[index] = (center[0], center[1] + y, center[2] + z)
            index += 1
    return points


def spherical_channel(sources: np.ndarray, destinations: np.ndarray, eta: complex, wavelength: float) -> np.ndarray:
    """Spherical-wave coefficients, shape (len(destinations), len(sources)).

    h = eta / (4 pi d) * exp(-j 2 pi d / lambda), as written for the LoS link.
    The same kernel is used for the HMIMO-RIS and RIS-user links.
    """
    delta = destinations[:, None, :] - sources[None, :, :]
    distance = np.linalg.norm(delta, axis=-1)
    if np.any(distance == 0.0):
        raise ValueError("two elements occupy the same point")
    phase = np.exp(-1j * 2.0 * np.pi * distance / wavelength)
    return eta / (4.0 * np.pi * distance) * phase


def feed_network(config: Config) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal feed response H and block feed map Q.

    Rows of the HMIMO are paired onto feeds: feed f drives two consecutive
    rows, which is N_E = 32 elements when N_y = N_z = 16 and N_f = 8.
    rho is the distance of an element along its feed. alpha and beta are not
    in Table I. The defaults are zero: a lossless feed with no extra phase
    ramp. A ramp of one free-space wavelength per element spacing would put a
    null on the users in front of the surface. Each feed column has unit norm.
    """
    n = config.n_elements
    if config.ny % config.n_feeds != 0:
        raise ValueError("N_y must be divisible by the number of feeds")
    rows_per_feed = config.ny // config.n_feeds
    response = np.empty(n, dtype=complex)
    mapping = np.zeros((n, config.n_feeds), dtype=complex)
    weight = 1.0 / np.sqrt(config.elements_per_feed)
    index = 0
    for iy in range(config.ny):
        for iz in range(config.nz):
            feed = iy // rows_per_feed
            along = (iy % rows_per_feed) * config.nz + iz
            rho = along * config.spacing_m
            response[index] = np.exp(-rho * (config.alpha_per_m + 1j * config.beta_per_m))
            mapping[index, feed] = weight
            index += 1
    return response, mapping


def build_link(config: Config) -> Link:
    spacing = config.spacing_m
    hmimo = upa_yz(config.ny, config.nz, spacing, config.hmimo_center)
    ris = upa_yz(config.lx, config.ly, spacing, config.ris_center)
    users = np.asarray(config.user_positions, dtype=float)
    wavelength = config.wavelength_m
    h_los = spherical_channel(hmimo, users, config.eta, wavelength)
    ris_from_hmimo = spherical_channel(hmimo, ris, config.eta, wavelength)
    ris_to_user = spherical_channel(ris, users, config.eta, wavelength)
    response, mapping = feed_network(config)
    aperture = response[:, None] * mapping
    noise = reference_noise(config, h_los, aperture)
    return Link(config, h_los, ris_from_hmimo, ris_to_user, response, mapping, noise)


def reference_noise(config: Config, h_los: np.ndarray, aperture: np.ndarray) -> float:
    """Noise that puts the strongest no-RIS user at the reference SNR.

    The user is given all of reference_power_w through a matched filter, with
    no multi-user interference. This only fixes the noise scale. It is not a
    fit to the rates in the manuscript.
    """
    gains = aperture.conj().T @ h_los.T
    strongest = float(np.max(np.sum(np.abs(gains) ** 2, axis=0)))
    snr = 10.0 ** (config.reference_snr_db / 10.0)
    return config.reference_power_w * strongest / snr


def takagi(matrix: np.ndarray) -> np.ndarray:
    """Unitary factor of a complex symmetric matrix, A = U diag(s) U.T."""
    symmetric = (matrix + matrix.T) / 2.0
    left, _singular, vh = np.linalg.svd(symmetric)
    right = vh.conj().T
    overlap = left.conj().T @ right.conj()
    phase = np.exp(1j * np.angle(np.diag(overlap)) / 2.0)
    return left * phase


def symmetric_unitary(matrix: np.ndarray) -> np.ndarray:
    """Paper projection: symmetrize, Takagi factor, then Theta = U U.T."""
    factor = takagi(matrix)
    return factor @ factor.T


def group_symmetric_unitary(matrix: np.ndarray, group_size: int) -> np.ndarray:
    """Block-diagonal symmetric unitary matrix. Group size 1 is diagonal RIS."""
    size = matrix.shape[0]
    if size % group_size != 0:
        raise ValueError("RIS size must be divisible by the group size")
    projected = np.zeros_like(matrix, dtype=complex)
    for start in range(0, size, group_size):
        stop = start + group_size
        projected[start:stop, start:stop] = symmetric_unitary(matrix[start:stop, start:stop])
    return projected


def effective_channels(link: Link, theta: np.ndarray | None) -> np.ndarray:
    """h_eff = h_LoS + F^H Theta^H f_k, shape (K, N). theta None is no RIS."""
    if theta is None:
        return link.h_los.copy()
    reflected = theta.conj().T @ link.ris_to_user.T
    cascaded = (link.ris_from_hmimo.conj().T @ reflected).T
    return link.h_los + cascaded


def feed_channels(link: Link, h_eff: np.ndarray) -> np.ndarray:
    """g_k = (H Q)^H h_eff_k, returned with shape (Nf, K)."""
    return link.aperture.conj().T @ h_eff.T


def project_power(precoder: np.ndarray, aperture: np.ndarray, pmax: float) -> np.ndarray:
    """Scale W so tr((HQ) W W^H (HQ)^H) <= Pmax. Never scales power up."""
    radiated = np.linalg.norm(aperture @ precoder) ** 2
    if radiated <= pmax or radiated == 0.0:
        return precoder
    return precoder * np.sqrt(pmax / radiated)


def rsma_rates(feed_gain: np.ndarray, precoder: np.ndarray, noise_w: float) -> dict:
    """Common and private spectral efficiencies in bit/s/Hz.

    feed_gain columns are g_k. precoder columns are w_c, w_1, ..., w_K.
    The common allocation is uniform on the decodable budget min_k R_{c,k}.
    The sum-rate does not depend on how that budget is split.
    """
    users = feed_gain.shape[1]
    if precoder.shape != (feed_gain.shape[0], users + 1):
        raise ValueError("precoder must be [w_c, w_1, ..., w_K]")
    coupling = np.abs(feed_gain.conj().T @ precoder) ** 2
    private = coupling[:, 1:]
    sinr_common = coupling[:, 0] / (private.sum(axis=1) + noise_w)
    interference = private.sum(axis=1, keepdims=True) - private
    sinr_private = np.diagonal(private) / (interference.diagonal() + noise_w)
    rate_common = np.log2(1.0 + sinr_common)
    rate_private = np.log2(1.0 + sinr_private)
    budget = float(np.min(rate_common))
    allocation = np.full(users, budget / users)
    return {
        "sum_spectral_efficiency": float(budget + np.sum(rate_private)),
        "common_rates": rate_common,
        "private_rates": rate_private,
        "common_allocation": allocation,
    }


def sdma_rates(feed_gain: np.ndarray, private_precoder: np.ndarray, noise_w: float) -> dict:
    """Private streams only. Each user treats every other private stream as noise."""
    coupling = np.abs(feed_gain.conj().T @ private_precoder) ** 2
    interference = coupling.sum(axis=1) - np.diagonal(coupling)
    sinr = np.diagonal(coupling) / (interference + noise_w)
    private = np.log2(1.0 + sinr)
    return {
        "sum_spectral_efficiency": float(np.sum(private)),
        "private_rates": private,
    }


def sum_rate_mbps(spectral_efficiency: float, bandwidth_hz: float) -> float:
    return spectral_efficiency * bandwidth_hz / 1e6
