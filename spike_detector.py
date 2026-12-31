"""Spike detection in noisy Hodgkin-Huxley traces: thresholds against ML.
 
Three detectors look for the same spikes as the noise grows:
  raw threshold       mark where the noisy voltage crosses a cutoff
  smoothed threshold  average the voltage over a short window, then the same
  classifier          logistic regression on a 5 ms window of voltage
 
Each one turns the trace into a score per sample, and the same rule
(detect_spikes) turns scores into spikes, so only the score differs.
Every setting is chosen on training or tuning neurons, never on test neurons.
 
Needs: pip install numpy matplotlib scikit-learn
Run:   python spike_detection.py    (prints sanity checks and results,
                                     writes figures/spike_detection.png)
"""
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
 
import hh
 
# Settings to play with
SEED = 1
T = 2000.0            # length of each simulation, ms
N_TRAIN, N_TUNE, N_TEST = 6, 6, 8   # neurons in each group
MAX_CURRENT = 20.0    # random currents lie between 0 and this, uA/cm^2
KEEP_EVERY = 10       # keep every 10th sample: 0.01 ms becomes 0.1 ms
NOISE_LEVELS = [5, 10, 20, 30, 40, 50, 60]  # noise standard deviations, mV
DEAD_TIME = 3.0       # ms after a detection in which new ones are ignored
WINDOW = 5.0          # width of the classifier's window, ms
SMOOTH_WIDTHS = [0.3, 0.5, 0.9, 1.5, 2.1, 3.1]  # averaging widths to try, ms
TOLERANCE = 2.0       # a detection this close to a true spike is correct, ms
SAMPLE = 0.01 * KEEP_EVERY  # time between kept samples, ms
 
 
# Step 1: make the data
 
def random_current(n_neurons, rng):
    """Return I_func giving each neuron its own randomly changing current.
 
    The current jumps to a new random level every 20 to 50 ms. A constant
    current would give perfectly periodic spikes, which are too predictable to
    be a fair test.
    """
    n_steps = int(T / 20.0) + 2  # enough steps even if all last only 20 ms
    ends = np.cumsum(rng.uniform(20.0, 50.0, (n_steps, n_neurons)), axis=0)
    levels = rng.uniform(0.0, MAX_CURRENT, (n_steps, n_neurons))
    neurons = np.arange(n_neurons)
 
    def current(t):
        """Injected current (uA/cm^2) for every neuron at time t (ms)."""
        return levels[(ends <= t).sum(axis=0), neurons]
    return current
 
 
# Step 2: get the true spikes
 
def true_spike_times(t, V):
    """Return the times (ms) at which one clean trace crosses 0 mV upward.
 
    This is the test hh.count_spikes uses, but it keeps the times, because
    detections have to be matched to individual spikes.
    """
    return t[1:][(V[:-1] < 0.0) & (V[1:] >= 0.0)]
 
 
def make_data(rng):
    """Simulate all neurons and return (clean voltage, list of spike times).
 
    Voltage has shape (time, neuron). True times are read from the full
    0.01 ms trace, before it is thinned out to 0.1 ms to save work.
    """
    t, V, *_ = hh.simulate(random_current(N_TRAIN + N_TUNE + N_TEST, rng), T)
    spikes = [true_spike_times(t, V[:, i]) for i in range(V.shape[1])]
    return V[::KEEP_EVERY].copy(), spikes
 
 
# Step 3: add noise
 
def add_noise(V, sd, rng):
    """Return V plus independent Gaussian noise of standard deviation sd (mV).
 
    It imitates recording noise: it is added after the simulation, so it hides
    the spikes without changing when they happen.
    """
    return V + rng.normal(0.0, sd, V.shape)
 
 
# Step 4: threshold detectors
 
def smooth(V, width):
    """Return V averaged over a centred window of `width` ms along time.
 
    Averaging cancels independent noise but also flattens the spike, so there
    is a best width, which tune_smoothing looks for.
    """
    n = int(round(width / SAMPLE))
    padded = np.pad(V, ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
    total = np.cumsum(np.vstack([np.zeros(V.shape[1]), padded]), axis=0)
    return (total[n:] - total[:-n]) / n
 
 
def detect_spikes(score, cutoff):
    """Return the times (ms) at which one score trace crosses `cutoff` upward.
 
    Crossings within DEAD_TIME of the last detection are ignored, because
    noise makes the score cross several times during a single spike.
    """
    crossings = np.flatnonzero((score[:-1] < cutoff) & (score[1:] >= cutoff)) + 1
    found = []
    for time in crossings * SAMPLE:
        if not found or time - found[-1] >= DEAD_TIME:
            found.append(time)
    return np.array(found)
 
 
# Step 5: classifier
 
def make_windows(V):
    """Return one row of voltages per sample: the window centred on it.
 
    A threshold sees one value at a time. The window lets the classifier use
    the whole spike shape: upstroke, peak and undershoot. Rows are ordered
    neuron by neuron.
    """
    half = int(round(WINDOW / SAMPLE / 2))
    padded = np.pad(V, ((half, half), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1, axis=0)
    return windows.transpose(1, 0, 2).reshape(-1, 2 * half + 1)
 
 
def make_labels(n_samples, spikes):
    """Return 1 for samples within 0.5 ms of a true spike and 0 for the rest.
 
    Labelling only the single nearest sample would leave very few positive
    examples to learn from. The order matches make_windows.
    """
    times = np.arange(n_samples) * SAMPLE
    return np.concatenate([
        (np.abs(times[:, None] - s[None, :]) <= 0.5).any(axis=1).astype(int)
        for s in spikes])
 
 
def train_classifier(V, spikes):
    """Fit logistic regression to windows of the noisy training voltage.
 
    It learns one weight per point in the window. Scaling the inputs first
    helps the fit converge.
    """
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(make_windows(V), make_labels(len(V), spikes))
 
 
def classifier_score(model, V):
    """Return the model's score for each sample, with the same shape as V.
 
    This is the log-odds of a spike. It ranks samples exactly as the
    probability does, but does not bunch up near 0 and 1, which makes the
    cutoff easier to tune.
    """
    return model.decision_function(make_windows(V)).reshape(V.shape[1], -1).T
 
 
# Step 6: score the detectors
 
def count_matches(found, truth):
    """Return how many detections pair up with a true spike within TOLERANCE.
 
    Each spike and each detection is used at most once, so detecting the same
    spike twice counts as one hit and one false alarm.
    """
    i = j = hits = 0
    while i < len(found) and j < len(truth):
        gap = found[i] - truth[j]
        if abs(gap) <= TOLERANCE:
            hits, i, j = hits + 1, i + 1, j + 1
        elif gap < 0:
            i += 1
        else:
            j += 1
    return hits
 
 
def evaluate(score, spikes, cutoff):
    """Return (F1, precision, recall) over all neurons at one cutoff.
 
    Precision is the share of detections that are real, and recall the share
    of real spikes that were found. F1 is high only if both are. Accuracy
    would mislead: most samples have no spike, so finding nothing would score
    well.
    """
    found = [detect_spikes(score[:, i], cutoff) for i in range(score.shape[1])]
    hits = sum(count_matches(f, s) for f, s in zip(found, spikes))
    n_found, n_true = sum(map(len, found)), sum(map(len, spikes))
    return (2 * hits / max(n_found + n_true, 1), hits / max(n_found, 1),
            hits / max(n_true, 1))
 
 
def tune_cutoff(score, spikes):
    """Return (best cutoff, its F1), trying 60 cutoffs on the tuning neurons.
 
    All detectors get this same search, so none wins just because its cutoff
    was chosen better. Spikes are rare, so the cutoffs tried are spread over
    the top half of the scores, most densely near the maximum.
    """
    cutoffs = np.quantile(score, 1 - np.geomspace(0.5, 1e-4, 60))
    f1 = [evaluate(score, spikes, c)[0] for c in cutoffs]
    best = int(np.argmax(f1))
    return cutoffs[best], f1[best]
 
 
def tune_smoothing(V, spikes):
    """Return the (width, cutoff) with the best F1 on the tuning neurons.
 
    The best width depends on the noise: more noise needs more averaging.
    """
    results = [(w, *tune_cutoff(smooth(V, w), spikes)) for w in SMOOTH_WIDTHS]
    width, cutoff, _ = max(results, key=lambda r: r[2])
    return width, cutoff
 
 
def compare(V, spikes, sd, rng):
    """Return {detector: (F1, precision, recall)} on test neurons at one noise level.
 
    Train on the first group, choose settings on the second, and score on the
    third. Splitting by neuron matters: neighbouring windows of one trace are
    nearly identical, so shuffling them would leak answers into the test.
    """
    noisy = add_noise(V, sd, rng)
    a, b = N_TRAIN, N_TRAIN + N_TUNE
    tune, test = noisy[:, a:b], noisy[:, b:]
    tune_spikes, test_spikes = spikes[a:b], spikes[b:]
 
    raw_cutoff, _ = tune_cutoff(tune, tune_spikes)
    width, smooth_cutoff = tune_smoothing(tune, tune_spikes)
    model = train_classifier(noisy[:, :a], spikes[:a])
    ml_cutoff, _ = tune_cutoff(classifier_score(model, tune), tune_spikes)
    return {
        "raw threshold": evaluate(test, test_spikes, raw_cutoff),
        "smoothed threshold": evaluate(smooth(test, width), test_spikes, smooth_cutoff),
        "classifier": evaluate(classifier_score(model, test), test_spikes, ml_cutoff),
    }
 
 
# Checks, figure and main
 
def run_sanity_checks(V, spikes):
    """Print two PASS/FAIL checks and return True if both pass.
 
    The first covers the simulation, spike times and scoring together: with no
    noise the answer must be perfect. The second catches shifted windows,
    which would quietly spoil the classifier's training.
    """
    clean_f1 = evaluate(V, spikes, 0.0)[0]
    centre = make_windows(V)[:, int(round(WINDOW / SAMPLE / 2))]
    checks = [
        ("without noise, a 0 mV threshold finds every spike", clean_f1 == 1.0,
         f"F1 {clean_f1:.3f} on {sum(map(len, spikes))} spikes"),
        ("each window is centred on its own sample",
         np.array_equal(centre, V.T.ravel()), f"{V.size} windows"),
    ]
    for label, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    return all(c[1] for c in checks)
 
 
def plot_results(results, V, spikes, rng, path):
    """Plot an example noisy trace above F1 against noise, and save to `path`.
 
    The trace shows how hidden the spikes are at a noise level where the
    detectors differ, which the F1 curves alone do not convey.
    """
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.5), height_ratios=[1, 1.6])
    sd, n = 30, int(200 / SAMPLE)
    time = np.arange(n) * SAMPLE
    first = N_TRAIN + N_TUNE  # first test neuron
    top.plot(time, add_noise(V[:n, first], sd, rng), color="#c3c2b7", lw=0.5,
             label=f"with {sd} mV noise")
    top.plot(time, V[:n, first], color="#191919", lw=1.4, label="clean")
    top.set_xlim(0, 200)
    top.set_xlabel("time (ms)")
    top.set_ylabel("V (mV)")
    top.set_title("Part of one test trace", loc="left", fontsize=11)
    top.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
 
    for name, color, marker in (("raw threshold", "#257de0", "o"),
                                ("smoothed threshold", "#f47230", "s"),
                                ("classifier", "#00b894", "^")):
        f1 = [results[level][name][0] for level in NOISE_LEVELS]
        bottom.plot(NOISE_LEVELS, f1, color=color, marker=marker, ms=7, lw=2,
                    mec="white", label=name, clip_on=False)
    bottom.set_ylim(0, 1.02)
    bottom.set_xlabel("noise standard deviation (mV)")
    bottom.set_ylabel("F1 on test neurons (1 is perfect)")
    bottom.set_title("Spike detection as noise grows", loc="left", fontsize=11)
    bottom.legend(frameon=False, loc="lower left")
    for ax in (top, bottom):
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
 
 
def main():
    """Make the data, check it, compare the detectors and save the figure."""
    rng = np.random.default_rng(SEED)
    print("Simulating neurons...")
    V, spikes = make_data(rng)
    ok = run_sanity_checks(V, spikes)
 
    results = {}
    print("\nTest neurons: F1 (precision / recall)")
    print("noise SD  raw threshold         smoothed threshold    classifier")
    for sd in NOISE_LEVELS:
        results[sd] = compare(V, spikes, sd, rng)
        cells = [f"{f:.3f} ({p:.2f} / {r:.2f})" for f, p, r in results[sd].values()]
        print(f"{sd:5d} mV  " + "   ".join(f"{c:19s}" for c in cells))
 
    out = Path(__file__).parent / "figures" / "spike_detection.png"
    out.parent.mkdir(exist_ok=True)
    plot_results(results, V, spikes, rng, out)
    print(f"Saved figures/{out.name}")
    return 0 if ok else 1
 
 
if __name__ == "__main__":
    raise SystemExit(main())
 