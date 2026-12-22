"""f-I curve: firing rate of the Hodgkin-Huxley neuron against constant current.

Uses hh.simulate (Euler, dt = 0.01 ms) unchanged. The current is on from t = 0
and spikes are counted over 1000 ms, so the count equals the rate in Hz.

Run:  python fi_curve.py    (prints sanity checks, writes figures/fi_curve.png)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import hh
from rk4_vs_euler import simulate_rk4

CURRENTS = np.arange(0.0, 20.01, 0.25)  # uA/cm^2
T_COUNT = 1000.0  # ms


def spike_counts(currents, integrate=hh.simulate, T=T_COUNT, dt=0.01):
    """Return (total spikes, spikes in the second half) for each current.

    Why both: just below the firing threshold, switching the current on causes
    a spike or a few, and then silence. The total counts those as a low rate.
    The second half shows whether the neuron is still firing.
    All currents run at once, as independent neurons, to save time.
    """
    currents = np.asarray(currents, dtype=float)
    _, V, *_ = integrate(lambda t: currents, T, dt)
    half = len(V) // 2
    return hh.count_spikes(V), hh.count_spikes(V[half:])


def sustained_threshold(integrate, dt):
    """Return the lowest current (0.01 uA/cm^2 steps) that sustains firing.

    Why: the curve jumps at this current, so a tiny error in it changes the
    count from a few spikes to about 50. Measuring it with both integrators
    shows how far Euler moves the jump.
    """
    fine = np.arange(600, 651) / 100.0
    _, late = spike_counts(fine, integrate, dt=dt)
    return float(fine[np.argmax(late > 0)])


def run_sanity_checks(currents, total, late):
    """Print the counts and PASS/FAIL checks; return True if all pass.

    Why: the known signature of this model is silence at low current, then a
    sudden jump to a high rate (type II excitability), then a slow rise. The
    RK4 rerun shows where the counts depend on the integrator.
    """
    print("I (uA/cm^2) : spikes in 1000 ms (in the last 500 ms)")
    for i in range(0, len(currents), 4):
        print(f"  {currents[i]:5.2f} : {total[i]:3d} ({late[i]})")

    firing = late > 0
    onset = int(np.argmax(firing))
    checks = [
        ("no spikes at zero current", total[0] == 0, f"{total[0]} spikes"),
        ("once sustained firing starts, it holds up to 20 uA/cm^2",
         bool(firing.any() and firing[onset:].all()),
         f"sustained from {currents[onset]:g} uA/cm^2"),
        ("rate never falls as current rises, above onset",
         bool((np.diff(total[onset:]) >= 0).all()),
         f"{total[onset]} Hz rising to {total[-1]} Hz"),
        ("firing starts abruptly at a high rate (type II)", total[onset] > 30,
         f"{total[onset]} Hz at onset, {total[onset - 1]} just below it"),
    ]
    euler_jump = sustained_threshold(hh.simulate, 0.01)
    rk4_jump = sustained_threshold(simulate_rk4, 0.05)
    checks.append(("Euler and RK4 agree on the threshold within 0.1 uA/cm^2",
                   abs(euler_jump - rk4_jump) <= 0.1,
                   f"sustained firing from {euler_jump:.2f} (Euler, dt = 0.01) "
                   f"and {rk4_jump:.2f} (RK4, dt = 0.05)"))
    rk_total, _ = spike_counts(currents, simulate_rk4, dt=0.05)
    gap = np.abs(rk_total - total)
    # Between the two thresholds one method fires and the other does not.
    low, high = sorted((euler_jump, rk4_jump))
    between = (currents >= low - 1e-9) & (currents < high - 1e-9)
    checks.append(("away from the threshold, RK4 gives the same counts within 1 spike",
                   gap[~between].max() <= 1,
                   f"largest difference {gap[~between].max()}"))
    for k in np.flatnonzero(between):
        print(f"NOTE: {currents[k]:g} uA/cm^2 lies between the two thresholds: "
              f"Euler gives {total[k]} spikes, RK4 gives {rk_total[k]}")

    for label, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    print(f"{sum(bool(c[1]) for c in checks)} of {len(checks)} checks passed")
    return all(c[1] for c in checks)


def plot_fi(currents, total, late, path):
    """Plot firing rate against current and save it to `path`.

    Why hollow markers: they flag currents where the neuron fired at onset and
    then fell silent, so those points are not mistaken for slow firing.
    """
    fig, ax = plt.subplots(figsize=(8, 4.8))
    rate = total / (T_COUNT / 1000.0)
    sustained = late > 0
    transient = (total > 0) & ~sustained
    ax.plot(currents, rate, color="#257de0", lw=1.2, alpha=0.5)
    ax.plot(currents[sustained], rate[sustained], "o", ms=5, color="#257de0",
            label="keeps firing")
    ax.plot(currents[transient], rate[transient], "o", ms=5, mfc="white",
            color="#257de0", label="fires at onset, then stops")
    ax.plot(currents[total == 0], rate[total == 0], "x", ms=5, color="#666666",
            label="silent")
    ax.set_xlabel("constant current (uA/cm^2)")
    ax.set_ylabel("spikes in 1000 ms (Hz)")
    ax.set_title("f-I curve of the Hodgkin-Huxley neuron", loc="left", fontsize=11)
    ax.set_xlim(-0.3, 20.3)
    ax.set_ylim(bottom=-2)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """Run the current sweep, print its checks and save the figure."""
    total, late = spike_counts(CURRENTS)
    ok = run_sanity_checks(CURRENTS, total, late)
    out = Path(__file__).parent / "figures" / "fi_curve.png"
    out.parent.mkdir(exist_ok=True)
    plot_fi(CURRENTS, total, late, out)
    print(f"Saved figures/{out.name}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
