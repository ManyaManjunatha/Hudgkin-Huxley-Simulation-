# Neuron Models from Scratch

**How does a neuron fire, and how do a thousand of them fall into rhythm?** This project simulates both in plain Python and NumPy, from the 1952 Hodgkin-Huxley equations up to a 1,000-neuron network.

![Raster plot of 1,000 simulated neurons, with synchronised bursts showing as vertical bands](figures/network_raster.png)

*Each dot is one spike in the 1,000-neuron network. Vertical bands are moments when many neurons fire together.*

## Key results

- **One spike:** the Hodgkin-Huxley neuron peaks at +40.2 mV and dips to -76.2 mV afterwards.
- **All-or-nothing firing:** sustained firing doesn't build up from zero. It starts abruptly at 52 Hz.
- **Network rhythm:** neurons averaging 7.2 Hz produce a clear shared rhythm at 8 Hz.
- **Spike detection:** in heavy noise, machine learning beats a plain threshold (F1 of 0.96 against 0.67), but simply smoothing the signal first does just as well.

## Quick start

```bash
git clone https://github.com/ManyaManjunatha/Hudgkin-Huxley-Simulation-.git
cd Hudgkin-Huxley-Simulation-
pip install numpy scipy matplotlib scikit-learn
python hh.py
```

Each script runs on its own, prints its sanity checks and saves its plots in `figures/`.

| Script | What it does |
| --- | --- |
| [`hh.py`](hh.py) | Simulates a single Hodgkin-Huxley neuron |
| [`rk4_vs_euler.py`](rk4_vs_euler.py) | Compares two ways of solving the equations |
| [`fi_curve.py`](fi_curve.py) | Measures firing rate against input current |
| [`izhikevich.py`](izhikevich.py) | Reproduces three firing patterns with a simpler model |
| [`network.py`](network.py) | Connects 1,000 neurons and looks for rhythms |
| [`spike_detector.py`](spike_detector.py) | Finds spikes in noisy signals, with and without ML |

## The experiments

### 1. A single spike

The Hodgkin-Huxley model describes the membrane voltage with four coupled equations. Sodium channels open and drive the voltage up. They then shut while potassium channels open, which brings it back down. Potassium channels close slowly, causing the dip after the spike.

<img src="figures/hh_demo.png" width="640" alt="Voltage during one spike, above the three channel gates that produce it">

### 2. Does the solver matter?

Yes. Euler's method is simple but needs very small time steps, while fourth-order Runge-Kutta (RK4) stays accurate at larger ones. The table shows the error in the height of the spike, against an RK4 reference at 0.001 ms.

| Time step | Euler | RK4 |
| --- | --- | --- |
| 0.01 ms | 0.28 mV | below 0.001 mV |
| 0.05 ms | 1.25 mV | 0.13 mV |
| 0.1 ms | diverges | diverges |

[See the full comparison](figures/rk4_vs_euler.png)

### 3. When does a neuron start firing?

Below about 6.25 µA/cm², the neuron fires briefly at most and then goes quiet. Above it, the neuron fires continuously, starting at 52 Hz. This sudden jump is known as class 2 excitability.

<img src="figures/fi_curve.png" width="640" alt="Firing rate against input current, jumping from near zero to 52 Hz">

### 4. Different neurons, different patterns

The Izhikevich model has only two equations, yet changing three of its parameters (`a`, `c` and `d`) reproduces regular spiking, fast spiking and chattering neurons.

<img src="figures/izhikevich.png" width="640" alt="Voltage traces of regular spiking, fast spiking and chattering neurons">

### 5. A network of 1,000 neurons

The network links 800 excitatory and 200 inhibitory Izhikevich neurons at random and gives them noisy input. Nothing in the setup imposes a rhythm, but the combined activity shows a sharp peak at 8 Hz and a weaker, broad hump around 25-40 Hz.

<img src="figures/network_spectrum.png" width="640" alt="Power spectrum of the network activity, with a peak at 8 Hz">

### 6. Finding spikes in noise

Noise is added to simulated traces whose true spike times are known, and three detectors try to find the spikes. The classifier is a logistic regression on 5 ms windows of the signal. Training, tuning and testing use separate neurons. The table shows F1 scores, where 1 is perfect.

| Noise (SD) | Plain threshold | Smoothed threshold | Classifier |
| --- | --- | --- | --- |
| 20 mV | 1.00 | 1.00 | 1.00 |
| 40 mV | 0.85 | 1.00 | 0.99 |
| 60 mV | 0.67 | 0.96 | 0.96 |

<img src="figures/spike_detection.png" width="640" alt="A noisy test trace, above the F1 score of each detector as noise grows">

## Limitations

- The Hodgkin-Huxley neuron is a single compartment, with no dendrites or axon.
- The Izhikevich model resets the voltage after each spike, so it says nothing about individual ion channels.
- The network is wired at random and does not learn. Any comparison with EEG is qualitative.
- Spike detection was tested only on simulated spikes with noise that is independent at every sample. Results on real recordings could differ.
- Random seeds are fixed so that results can be reproduced. Other seeds shift the numbers slightly.

## References

- Hodgkin, A. L. and Huxley, A. F. (1952). A quantitative description of membrane current and its application to conduction and excitation in nerve. *Journal of Physiology*, 117(4), 500-544.
- Izhikevich, E. M. (2003). Simple model of spiking neurons. *IEEE Transactions on Neural Networks*, 14(6), 1569-1572.
- Gerstner, W. et al. (2014). [*Neuronal Dynamics*](https://neuronaldynamics.epfl.ch). Cambridge University Press.

---

*Developed with AI assistance (Claude Code) and checked against sanity tests of known neuron behaviour.*
