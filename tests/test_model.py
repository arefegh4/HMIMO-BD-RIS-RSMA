"""Constraints of the system model, at a reduced array size."""

import unittest

import numpy as np

from hmimo_bdris.design import diagonal_ris, evaluate_ris
from hmimo_bdris.system import (
    Config,
    build_link,
    effective_channels,
    feed_channels,
    project_power,
    rsma_rates,
    symmetric_unitary,
)


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.config = Config(ny=4, nz=4, n_feeds=2, lx=4, ly=4, group_size=2)
        self.link = build_link(self.config)

    def test_shapes_and_feed_power(self):
        self.assertEqual(self.link.h_los.shape, (4, 16))
        self.assertEqual(self.link.ris_from_hmimo.shape, (16, 16))
        self.assertEqual(self.link.feed_map.shape, (16, 2))
        gram = self.link.aperture.conj().T @ self.link.aperture
        self.assertLess(np.max(np.abs(gram - np.eye(2))), 1e-10)

    def test_takagi_projection_is_symmetric_unitary(self):
        raw = np.random.default_rng(1).normal(size=(16, 16)) + 1j * np.random.default_rng(1).normal(size=(16, 16))
        theta = symmetric_unitary(raw)
        self.assertLess(np.max(np.abs(theta - theta.T)), 1e-8)
        self.assertLess(np.max(np.abs(theta.conj().T @ theta - np.eye(16))), 1e-8)

    def test_effective_channel_matches_the_cascade(self):
        theta = diagonal_ris(self.link)
        direct = effective_channels(self.link, theta)
        cascaded = (self.link.ris_from_hmimo.conj().T @ (theta.conj().T @ self.link.ris_to_user.T)).T
        self.assertLess(np.max(np.abs(direct - (self.link.h_los + cascaded))), 1e-10)

    def test_power_and_common_rate_constraints(self):
        theta = np.eye(self.link.config.n_ris, dtype=complex)
        gains = feed_channels(self.link, effective_channels(self.link, theta))
        raw = np.ones((gains.shape[0], gains.shape[1] + 1), dtype=complex)
        precoder = project_power(raw, self.link.aperture, self.config.pmax_w)
        radiated = np.linalg.norm(self.link.aperture @ precoder) ** 2
        self.assertLessEqual(radiated, self.config.pmax_w * (1 + 1e-9))
        rates = rsma_rates(gains, precoder, self.link.noise_w)
        self.assertAlmostEqual(float(np.sum(rates["common_allocation"])), float(np.min(rates["common_rates"])))
        self.assertTrue(np.all(rates["common_allocation"] >= 0.0))
        self.assertGreater(evaluate_ris(self.link, None, self.config.pmax_w)["sum_spectral_efficiency"], 0.0)

    def test_reference_noise_sets_the_single_user_snr(self):
        gains = feed_channels(self.link, self.link.h_los)
        strongest = float(np.max(np.sum(np.abs(gains) ** 2, axis=0)))
        snr = self.config.reference_power_w * strongest / self.link.noise_w
        snr_db = 10.0 * np.log10(snr)
        self.assertAlmostEqual(snr_db, self.config.reference_snr_db, places=6)

    def test_diagonal_ris_is_unitary(self):
        theta = diagonal_ris(self.link)
        self.assertLess(np.max(np.abs(theta - np.diag(np.diag(theta)))), 1e-12)
        self.assertLess(np.max(np.abs(np.abs(np.diag(theta)) - 1.0)), 1e-12)


if __name__ == "__main__":
    unittest.main()
