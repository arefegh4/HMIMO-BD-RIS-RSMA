# Near-field HMIMO with beyond-diagonal RIS and RSMA

System-model simulation for the manuscript

> Arefe Gholami, *Meta-Reinforcement Learning for Joint Beamforming and Beyond-Diagonal RIS Optimization in Near-Field Holographic MIMO*, under review, IEEE Wireless Communications Letters.

The code builds the near-field channel, the rate-splitting (RSMA) SINR, and a symmetric unitary beyond-diagonal RIS. It then compares feasible designs on the geometry in the manuscript's parameter table. It does not contain the manuscript, and it does not train the Meta-PPO policy used for the paper's figures. Run `simulate.py` to produce `results/sum_rate.png`.

![Sum-rate of the feasible designs](results/sum_rate.png)

## Model

Downlink from a holographic surface to four single-antenna users, with one fully connected BD-RIS.

- Direct coefficient: `eta / (4 pi d) * exp(-j 2 pi d / lambda)`.
- Cascaded channel: `h_NLoS = F^H Theta^H f_k`, with the same spherical-wave kernel for `F` and `f_k`.
- Radiated signal: `x = H Q z`, where `z` holds one common stream and one private stream per user.
- Common SINR treats every private stream as noise. After cancelling the common stream, a private SINR treats the other private streams as noise.
- Sum-rate: `R_total = min_k R_{c,k} + sum_k R_{p,k}`, then multiplied by the 0.18 MHz bandwidth.
- Power: scale `W` so `tr((H Q) W W^H (H Q)^H) <= Pmax`. The scale never increases power.
- BD-RIS: symmetrize the matrix, take its Takagi factor `U diag(s) U^T`, and set `Theta = U U^T`. The result is symmetric and unitary. A diagonal unitary matrix is the single-connected case, which is the usual diagonal RIS. Group-connected matrices are block diagonal with the same constraint inside each block of 4.

The beamformer is a search over matched and regularized zero-forcing private beams, two common-beam directions, and a grid of common-stream power shares. The diagonal RIS phases get one coordinate pass scored by that sum-rate. Group and fully connected designs add the identity, an LoS-alignment projection, and random symmetric unitary samples. Every diagonal candidate is kept in the larger architectures, because a diagonal matrix is a feasible group-connected and fully connected matrix.

## Parameters

Taken from the manuscript table: 28 GHz, bandwidth 0.18 MHz, spacing `lambda/2`, users at `[1, -0.1, 0]`, `[1, -0.0333, 0]`, `[1, 0.0333, 0]`, and `[1, 0.1, 0]` m, HMIMO aperture 16 by 16 on the y–z plane, 8 feeds, BD-RIS centered at `[0.5, 0, 0.5]` m, default RIS size 8 by 8, `Pmax = 15` W.

`lambda = c / 28 GHz` is 0.010707 m. The table rounds this to 0.0107 m.

The table does not give the path gain `eta`, the feed attenuation, the feed wavenumber, or the noise variance. This code uses `eta = 1`, a lossless in-phase feed, and a noise variance chosen so that one no-RIS user, given all of 15 W and no interference, has an SNR of 10 dB. Those are simulation choices, not a fit to the paper. Thermal noise `kTB` is about `7.2e-16` W here; using it with `eta = 1` makes the link interference-limited, so the rate stops changing with `Pmax`. The QoS thresholds are also absent from the table, so they are not imposed.

## Run

```bash
pip install -r requirements.txt
python -m unittest tests.test_model
python simulate.py
```

`simulate.py --powers 1,5,15 --ris-sizes 4,8 --samples 8` shortens the sweep. Output is `results/summary.txt`, `results/sum_rate.png`, and `results/sum_rate.pdf`.

## What the sweep shows

With this solver the sum-rate increases with transmit power. At 15 W the RIS designs are a little above the no-RIS link, by about 0.01–0.03 Mbit/s. That gap does not grow with the number of RIS elements: every element has to reflect, and the search is not the paper's optimizer. For these four users and eight feeds the best common-stream share is zero, so the RSMA design puts all of the power on the private streams. A different noise value, or the trained Meta-PPO policy, would produce different rates. Do not read these curves as the figures in the manuscript.

## Layout

```
hmimo_bdris/system.py    channels, Takagi projection, RSMA rates
hmimo_bdris/design.py    feasible RIS and beamforming designs
simulate.py              power and RIS-size sweep
tests/test_model.py      shapes, unitarity, power, common-rate split, noise reference
```

## Author

Arefe Gholami — [github.com/arefegh4](https://github.com/arefegh4)
