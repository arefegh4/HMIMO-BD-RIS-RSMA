"""Compare feasible RIS architectures on the manuscript's geometry.

Run from the repository root:

    python simulate.py

The sweep uses the Table I layout at 28 GHz. It does not train Meta-PPO and
it does not reproduce the rates plotted in the under-review manuscript.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hmimo_bdris.design import (
    best_architecture,
    diagonal_ris,
    fully_connected_ris,
    group_connected_ris,
    optimize_diagonal,
)
from hmimo_bdris.system import Config, build_link

ARCHITECTURES = (
    "No RIS",
    "Diagonal RIS (single-connected)",
    "Group-connected BD-RIS",
    "Fully-connected BD-RIS",
)
COLORS = {
    "No RIS": "#4d4d4d",
    "Diagonal RIS (single-connected)": "#0072B2",
    "Group-connected BD-RIS": "#E69F00",
    "Fully-connected BD-RIS": "#009E73",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--powers", default="1,3,5,7,10,12,15", help="Pmax values in watts")
    parser.add_argument("--ris-sizes", default="4,6,8", help="square RIS side lengths")
    parser.add_argument("--samples", type=int, default=12, help="random BD-RIS matrices per architecture")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="results")
    return parser.parse_args()


def sweep(config: Config, names: tuple[str, ...], pmax_values: np.ndarray, rng, samples: int) -> dict:
    """Rate of each architecture.

    Diagonal matrices are feasible group-connected matrices, and group-connected
    matrices are feasible fully-connected matrices. Those candidates are nested,
    so the reported fully-connected rate is at least the group rate, which is
    at least the diagonal rate.
    """
    link = build_link(config)
    group_extra = group_connected_ris(link, rng, samples)
    full_extra = fully_connected_ris(link, rng, samples)
    stored = {name: [] for name in names}
    fractions = []
    for pmax in pmax_values:
        power = float(pmax)
        diagonal = [
            np.eye(link.config.n_ris, dtype=complex),
            diagonal_ris(link),
            optimize_diagonal(link, power),
        ]
        nested = {
            "No RIS": [None],
            "Diagonal RIS (single-connected)": diagonal,
            "Group-connected BD-RIS": diagonal + group_extra,
            "Fully-connected BD-RIS": diagonal + group_extra + full_extra,
        }
        for name in names:
            rates = best_architecture(link, name, nested[name], power)
            stored[name].append(rates["sum_rate_mbps"])
            if name == "Fully-connected BD-RIS":
                fractions.append(rates["common_fraction"])
    stored["common_fraction"] = fractions
    return stored


def write_summary(path: Path, config: Config, powers, sizes, by_power, by_size) -> None:
    lam = config.wavelength_m
    lines = [
        "Near-field HMIMO + BD-RIS + RSMA, feasible designs",
        f"f_c = {config.fc_hz / 1e9:.1f} GHz, lambda = {lam:.6f} m, spacing = lambda/2",
        f"Bandwidth = {config.bandwidth_hz / 1e6:.2f} MHz",
        f"HMIMO = {config.ny} x {config.nz}, feeds = {config.n_feeds}, users = {config.n_users}",
        f"Operating noise = {build_link(config).noise_w:.6e} W",
        (
            f"Set so one no-RIS user at {config.reference_power_w:g} W, "
            f"with no interference, has SNR = {config.reference_snr_db:g} dB"
        ),
        f"Thermal kTB = {config.thermal_noise_w:.6e} W is not the operating noise",
        "eta = 1, feed attenuation alpha = 0, feed wavenumber beta = 0",
        "eta, alpha, beta, and the noise variance are not numeric in the manuscript table.",
        "Rates below are this solver's rates, not the manuscript figures.",
        "A diagonal matrix is also a feasible group-connected and fully-connected matrix.",
        "",
        "Sum-rate (Mbit/s) versus Pmax at L = 8 x 8",
    ]
    header = "Pmax_W," + ",".join(ARCHITECTURES) + ",common_fraction"
    lines.append(header)
    for index, power in enumerate(powers):
        values = ",".join(f"{by_power[name][index]:.6f}" for name in ARCHITECTURES)
        fraction = by_power["common_fraction"][index]
        lines.append(f"{power:g},{values},{fraction:.2f}")
    lines.append("")
    lines.append("Sum-rate (Mbit/s) versus RIS side length at Pmax = 15 W")
    lines.append("side," + ",".join(ARCHITECTURES))
    for index, side in enumerate(sizes):
        values = ",".join(f"{by_size[name][index]:.6f}" for name in ARCHITECTURES)
        lines.append(f"{side:g},{values}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(path: Path, powers, sizes, by_power, by_size) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for name in ARCHITECTURES:
        axes[0].plot(powers, by_power[name], marker="o", color=COLORS[name], label=name, linewidth=1.6)
    axes[0].set_xlabel(r"Transmit power $P_{\max}$ (W)")
    axes[0].set_ylabel("Sum-rate (Mbit/s)")
    axes[0].set_title(r"RIS size $8\times 8$")
    axes[0].grid(True, alpha=0.3)

    baseline = np.array(by_size["No RIS"])
    for name in ARCHITECTURES[1:]:
        axes[1].plot(
            np.square(sizes),
            np.array(by_size[name]) - baseline,
            marker="o",
            color=COLORS[name],
            linewidth=1.6,
        )
    axes[1].axhline(0.0, color=COLORS["No RIS"], linewidth=1.0)
    axes[1].set_xlabel("RIS elements $L$")
    axes[1].set_ylabel("Gain over no RIS (Mbit/s)")
    axes[1].set_title(r"$P_{\max}=15$ W")
    axes[1].grid(True, alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    powers = np.array([float(item) for item in args.powers.split(",")], dtype=float)
    sides = np.array([int(item) for item in args.ris_sizes.split(",")], dtype=int)
    rng = np.random.default_rng(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    paper = Config(lx=8, ly=8)
    by_power = sweep(paper, ARCHITECTURES, powers, rng, args.samples)

    by_size = {name: [] for name in ARCHITECTURES}
    for side in sides:
        sized = Config(lx=int(side), ly=int(side))
        rates = sweep(sized, ARCHITECTURES, np.array([15.0]), rng, args.samples)
        for name in ARCHITECTURES:
            by_size[name].append(rates[name][0])

    write_summary(outdir / "summary.txt", paper, powers, sides, by_power, by_size)
    plot(outdir / "sum_rate.png", powers, sides, by_power, by_size)
    print((outdir / "summary.txt").read_text(encoding="utf-8"))
    print(f"Wrote {outdir / 'sum_rate.png'}")


if __name__ == "__main__":
    main()
