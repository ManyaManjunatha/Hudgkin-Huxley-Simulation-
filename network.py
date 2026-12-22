"""Izhikevich (2003) network: 800 excitatory + 200 inhibitory spiking neurons.

Izhikevich EM (2003), "Simple Model of Spiking Neurons", IEEE Trans. Neural
Networks 14(6):1569-1572.

    dv/dt = 0.04 v^2 + 5 v + 140 - u + I        v: membrane potential (mV)
    du/dt = a (b v - u)                         u: recovery variable
    if v >= 30 mV:  v <- c,  u <- u + d         time in ms

I is the paper's dimensionless input, NOT uA/cm^2 as in hh.py.

The simulation uses NumPy only and has no loop over neurons: each line acts on
all 1000 neurons at once. The only loop is over time, because each millisecond
depends on the one before. SciPy is used only for the Welch spectrum, and
Matplotlib only for the figures.

Run:  python network.py    (prints firing rates and sanity checks, writes
                            network_raster.png and network_spectrum.png
                            in figures/)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import get_window, welch

N_EXC = 800      # excitatory neurons, indices 0-799 (cortex is roughly 4:1 E:I)
N_INH = 200      # inhibitory neurons, indices 800-999
V_PEAK = 30.0    # mV, spike cutoff
FS = 1000.0      # Hz, sampling rate of the spikes-per-ms signal (1 ms bins)
SEED = 1         # fixes every random draw, so a run can be repeated exactly

EXC_COLOR, INH_COLOR = "#257de0", "#f47230"


def make_neurons(rng):
    """Draw each neuron's a, b, c, d; return four arrays of length 1000.

    Why: real neurons of one class are not identical. One random number per
    neuron spreads each population over a range of cell types, which also stops
    the network from synchronising merely because all its cells are the same.
    """
    re = rng.random(N_EXC)
    ri = rng.random(N_INH)

    # a: how fast recovery follows the voltage. Larger a means the cell recovers
    # sooner and can fire faster. Inhibitory cells run up to fast spiking (0.1).
    a = np.concatenate([np.full(N_EXC, 0.02), 0.02 + 0.08 * ri])

    # b: how strongly recovery is coupled to subthreshold voltage. Larger b
    # (0.25) gives low-threshold spiking interneurons.
    b = np.concatenate([np.full(N_EXC, 0.2), 0.25 - 0.05 * ri])

    # c: voltage just after a spike. re = 0 gives -65 mV (regular spiking);
    # re = 1 gives -50 mV, close enough to threshold to fire bursts (chattering).
    # Squaring re biases the population toward regular spiking cells.
    c = np.concatenate([-65.0 + 15.0 * re**2, np.full(N_INH, -65.0)])

    # d: how much recovery each spike adds, i.e. spike-frequency adaptation.
    # d = 8 adapts strongly (regular spiking); d = 2 hardly adapts.
    d = np.concatenate([8.0 - 6.0 * re**2, np.full(N_INH, 2.0)])
    return a, b, c, d


def make_synapses(rng):
    """Return the 1000 x 1000 weight matrix S; S[i, j] is the synapse j -> i.

    Why columns carry the sign: a column holds all the outputs of one neuron,
    and a neuron either excites all its targets or inhibits all of them (Dale's
    principle). Inhibitory weights are on average twice as strong, which partly
    offsets there being four times as many excitatory cells. Every cell
    connects to every cell, itself included, as in the paper.
    """
    n = N_EXC + N_INH
    return np.hstack([0.5 * rng.random((n, N_EXC)), -rng.random((n, N_INH))])


def simulate_network(t_max, seed=SEED):
    """Run the network for `t_max` ms; return a dict of spikes and final state.

    Why 1 ms steps: the synapses act on the next step, so the step also serves
    as the synaptic delay. Changing it would change the model, not just its
    accuracy.
    """
    rng = np.random.default_rng(seed)
    a, b, c, d = make_neurons(rng)
    S = make_synapses(rng)

    # Every cell starts at -65 mV with recovery in balance with that voltage.
    v = np.full(N_EXC + N_INH, -65.0)
    u = b * v

    # Background drive is stronger on excitatory (5) than inhibitory cells (2).
    noise_sd = np.concatenate([np.full(N_EXC, 5.0), np.full(N_INH, 2.0)])

    times, neurons = [], []
    spikes_per_ms = np.zeros(t_max, dtype=int)

    for t in range(t_max):
        # 1. Background input: fresh noise each ms stands in for the thalamic
        #    and other synaptic input that arrives from outside the network.
        I = noise_sd * rng.standard_normal(v.size)

        # 2. Spikes: cells past the peak have fired an action potential. Log
        #    them, then reset: repolarise the membrane to c, and add d to the
        #    recovery variable, which makes the next spike harder to reach.
        fired = np.flatnonzero(v >= V_PEAK)
        times.append(np.full(fired.size, t))
        neurons.append(fired)
        spikes_per_ms[t] = fired.size
        v[fired] = c[fired]
        u[fired] += d[fired]

        # 3. Synaptic transmission: each cell sums the weights from every cell
        #    that just fired. Excitatory spikes push it toward threshold,
        #    inhibitory spikes push it away.
        I += S[:, fired].sum(axis=1)

        # 4. Membrane dynamics: the v^2 term is the regenerative upstroke
        #    (sodium-like). It is steep, so v takes two half-steps of 0.5 ms for
        #    numerical stability. Recovery u (potassium-like) is slow, so one
        #    full 1 ms step is enough, using the updated v.
        v += 0.5 * (0.04 * v**2 + 5.0 * v + 140.0 - u + I)
        v += 0.5 * (0.04 * v**2 + 5.0 * v + 140.0 - u + I)
        u += a * (b * v - u)

    return dict(t_max=t_max, times=np.concatenate(times),
                neurons=np.concatenate(neurons), spikes_per_ms=spikes_per_ms,
                v=v, u=u, a=a, b=b, c=c, d=d, S=S)


def firing_rates(run):
    """Return each neuron's mean firing rate in Hz (spikes per second).

    Why: the rate shows whether the network sits in a plausible cortical range
    of a few Hz, rather than being silent or in runaway excitation.
    """
    counts = np.bincount(run["neurons"], minlength=N_EXC + N_INH)
    return counts / (run["t_max"] / 1000.0)


def print_rates(run):
    """Print the mean rate per neuron: all cells, then each population.

    Why split it: the two populations have different cell types and different
    drive, so the overall mean alone hides which one is active.
    """
    r = firing_rates(run)
    print(f"{run['t_max']} ms run: {run['times'].size} spikes, mean firing rate "
          f"{r.mean():.2f} Hz per neuron "
          f"(excitatory {r[:N_EXC].mean():.2f}, inhibitory {r[N_EXC:].mean():.2f})")


def population_spectrum(spikes_per_ms):
    """Return (frequencies, power) of the spikes-per-ms signal by Welch's method.

    Why Welch: the spectrum of a single stretch of noisy activity is itself very
    noisy. Averaging over overlapping 1 s windows steadies it, and 1 s windows
    give 1 Hz resolution. Welch also subtracts each window's mean, so the
    average rate does not appear as power at 0 Hz.
    """
    return welch(spikes_per_ms, fs=FS, nperseg=1000)


def band_peak(f, p, low, high):
    """Return (frequency, power) of the largest spectral value in a band.

    Why: it puts a number on a rhythm that is otherwise only judged by eye.
    """
    band = np.flatnonzero((f >= low) & (f <= high))
    k = band[np.argmax(p[band])]
    return f[k], p[k]


def windowed_variance(x, nperseg=1000):
    """Return the variance of x, weighted by the same windows Welch uses.

    Why not the plain variance: Welch fades out the edges of each window, so it
    gives little weight to the first few tens of ms. All cells start at the same
    voltage and fire a synchronous burst there, which raises the plain variance
    (26.5 against 22.7 here) without being an error in the spectrum. With equal
    weighting the two must agree exactly (Parseval's theorem).
    """
    w2 = get_window("hann", nperseg) ** 2
    starts = range(0, len(x) - nperseg + 1, nperseg // 2)
    segments = np.array([x[s:s + nperseg] for s in starts], dtype=float)
    segments -= segments.mean(axis=1, keepdims=True)
    return ((segments**2 * w2).sum(axis=1) / w2.sum()).mean()


def run_sanity_checks(short, long, f, p):
    """Print a PASS/FAIL line for each check; return True if all pass.

    Why: these catch a wrong parameter, a sign error in the synapses, a
    bookkeeping error in the spikes, or a wrongly scaled spectrum. The rhythms
    are measured results, so they are printed separately and not as a PASS.
    """
    a, b, c, d, S = (short[k] for k in "abcdS")
    checks = [
        ("Parameters lie in the specified ranges",
         np.all(a[:N_EXC] == 0.02) and np.all(b[:N_EXC] == 0.2)
         and np.all((c >= -65) & (c <= -50)) and np.all((d >= 2) & (d <= 8))
         and np.all((a[N_EXC:] >= 0.02) & (a[N_EXC:] <= 0.1))
         and np.all((b[N_EXC:] >= 0.2) & (b[N_EXC:] <= 0.25))
         and np.all(c[N_EXC:] == -65) and np.all(d[N_EXC:] == 2),
         f"{N_EXC} excitatory, {N_INH} inhibitory"),
        ("Synapses: excitatory columns >= 0, inhibitory <= 0",
         S[:, :N_EXC].min() >= 0 and S[:, N_EXC:].max() <= 0,
         f"mean weights {S[:, :N_EXC].mean():.3f} and {S[:, N_EXC:].mean():.3f}"),
    ]
    for run in (short, long):
        name = f"{run['t_max']} ms run"
        checks.append((f"{name}: v and u stay finite",
                       np.isfinite(run["v"]).all() and np.isfinite(run["u"]).all(),
                       f"final v from {run['v'].min():.1f} to {run['v'].max():.1f} mV"))
        checks.append((f"{name}: raster and spikes per ms agree",
                       np.array_equal(np.bincount(run["times"], minlength=run["t_max"]),
                                      run["spikes_per_ms"]),
                       f"{run['times'].size} spikes in both"))
        r = firing_rates(run).mean()
        checks.append((f"{name}: active but not runaway (1-50 Hz)", 1 < r < 50,
                       f"{r:.2f} Hz"))
    checks.append(("Same seed: long run begins with the short run",
                   np.array_equal(long["spikes_per_ms"][:short["t_max"]],
                                  short["spikes_per_ms"]),
                   f"first {short['t_max']} ms identical"))
    total, var = p.sum() * (f[1] - f[0]), windowed_variance(long["spikes_per_ms"])
    checks.append(("Spectrum: total power equals window-weighted variance",
                   np.isclose(total, var, rtol=1e-9), f"{total:.4f} vs {var:.4f}"))

    for label, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    print(f"{sum(bool(k[1]) for k in checks)} of {len(checks)} checks passed")
    return all(k[1] for k in checks)


def style_axes(ax):
    """Apply the shared look: light grid, no top or right border.

    Why: it keeps the figures consistent with the project's other plots.
    """
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_raster(run, path):
    """Draw the spike raster above the spikes per ms, on one time axis.

    Why stacked: a vertical stripe in the raster (many cells firing together)
    lines up with a peak in the count below it, so synchrony shows in both.
    """
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True,
                                      height_ratios=[3, 1])
    exc = run["neurons"] < N_EXC
    for mask, color, name, y in ((exc, EXC_COLOR, "Excitatory", N_EXC / 2),
                                 (~exc, INH_COLOR, "Inhibitory", N_EXC + N_INH / 2)):
        top.scatter(run["times"][mask], run["neurons"][mask], s=2.5, color=color,
                    linewidths=0)
        top.text(1.01, y, name, transform=top.get_yaxis_transform(),
                 rotation=270, va="center", color="#191919")
    top.axhline(N_EXC - 0.5, color="#999999", lw=0.8)
    top.set_ylim(0, N_EXC + N_INH)
    top.set_ylabel("neuron index")
    top.set_title("Spike raster: each dot is one spike", loc="left", fontsize=11)
    bottom.plot(np.arange(run["t_max"]), run["spikes_per_ms"], color="#444444", lw=1)
    bottom.set_ylim(bottom=0)
    bottom.set_xlim(0, run["t_max"])
    bottom.set_ylabel("spikes per ms")
    bottom.set_xlabel("time (ms)")
    bottom.set_title("Network activity: spikes per ms, all neurons", loc="left", fontsize=11)
    for ax in (top, bottom):
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_spectrum(f, p, path):
    """Draw the Welch power spectrum from 1 to 100 Hz.

    Why a log power axis: power spans several orders of magnitude, and a linear
    axis would hide a weaker rhythm beneath the strongest one.
    """
    keep = (f >= 1) & (f <= 100)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogy(f[keep], p[keep], color=EXC_COLOR, lw=2)
    ax.set_xlim(1, 100)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power ((spikes/ms)$^2$ / Hz)")
    ax.set_title("Welch power spectrum of spikes per ms (10,000 ms, 1 s windows)",
                 loc="left", fontsize=11)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """Do both runs, print rates and checks, and save the two figures.

    Why: one command reproduces every number and figure from this file.
    """
    figures = Path(__file__).parent / "figures"
    figures.mkdir(exist_ok=True)
    short = simulate_network(1000)
    long = simulate_network(10_000)
    f, p = population_spectrum(long["spikes_per_ms"])

    print_rates(short)
    print_rates(long)
    for name, low, high in (("4-20 Hz", 4, 20), ("30-80 Hz (gamma)", 30, 80)):
        fk, pk = band_peak(f, p, low, high)
        print(f"Largest power in {name}: {pk:.3g} at {fk:.0f} Hz")
    ok = run_sanity_checks(short, long, f, p)

    plot_raster(short, figures / "network_raster.png")
    plot_spectrum(f, p, figures / "network_spectrum.png")
    print("Saved figures/network_raster.png and figures/network_spectrum.png")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
