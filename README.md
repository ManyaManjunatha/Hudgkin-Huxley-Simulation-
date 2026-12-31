Neuron Models from Scratch
Python implementations of the Hodgkin-Huxley (HH) and Izhikevich neuron models, plus a 1,000-neuron network, built to study how spikes arise and how network rhythms emerge.

What it does
HH neuron: four coupled ODEs (V, m, h, n) reproduce a spike. Sodium activation (m) drives the upstroke, sodium inactivation (h) and potassium activation (n) bring V back down, and slow recovery gives the undershoot and refractory period.
Numerical methods: forward Euler vs RK4, compared across time steps against an RK4 reference at dt = 0.001 ms.
Excitability: f-I curve (firing rate vs input current) to test whether HH starts firing abruptly (class 2) or gradually (class 1).
Izhikevich neuron: two-variable model (v, u, with reset at +30 mV) reproducing regular spiking, chattering and fast spiking.
Network: 800 excitatory + 200 inhibitory Izhikevich neurons with random coupling and noisy input, following Izhikevich (2003). The population signal is analysed with a Welch power spectrum.
Spike detection: noise is added to HH traces with known spike times, and three detectors are compared: a plain voltage threshold, a threshold on smoothed voltage, and a logistic regression classifier on 5 ms windows. Training, tuning and testing use separate simulated neurons.
Results
Experiment	Result
HH spike	Peak +40.2 mV, undershoot to -76.2 mV (1 ms pulse of 14 µA/cm²)
Euler vs RK4	Euler unreliable above dt = 0.01 ms (spike peak error 0.28 mV there, 1.25 mV at 0.05 ms); RK4 accurate up to 0.05 ms (0.13 mV). Both diverge at 0.1 ms
f-I curve	Sustained firing starts at about 6.25 µA/cm² at 52 Hz, so class 2
Izhikevich	RS, CH and FS reproduced; differences come from a, c and d (b = 0.2 for all three)
Network	Mean rate 7.2 Hz over 10 s; sharp spectral peak at 8 Hz and a weaker, broad hump around 25-40 Hz
Spike detection	All three near perfect up to 20 mV noise (SD). At 60 mV, F1 is 0.67 for the plain threshold, 0.96 for the smoothed threshold and 0.96 for the classifier, so ML beats a plain threshold but not simple smoothing
Figures are in figures/.

Limitations
HH is a single compartment. The Izhikevich reset replaces the real downstroke, so it does not identify ion channels. The network is random with no plasticity, and its random seed is fixed, so every run gives the same result; changing the seed shifts the rates and rhythms slightly. Any comparison with EEG is qualitative. Spike detection was tested only on simulated spikes with noise that is independent at every sample; real recordings have correlated noise, so the ranking could differ there.

Run
pip install numpy scipy matplotlib scikit-learn
python hh.py && python rk4_vs_euler.py && python fi_curve.py && python izhikevich.py && python network.py && python spike_detection.py
Code was developed with AI assistance (Claude Code) and checked against sanity tests (stable rest potential, spike peak around +30 to +40 mV, Euler/RK4 convergence at small dt, network rate of a few Hz).

References
Hodgkin and Huxley (1952), J. Physiology.
Izhikevich (2003), Simple model of spiking neurons, IEEE Trans. Neural Networks 14(6).
Gerstner et al., Neuronal Dynamics (neuronaldynamics.epfl.ch).