# https://physionet.org/content/eegmmidb/1.0.0/S001/#files-panel
# pip install mne numpy matplotlib scipy
import mne
import numpy as np
import matplotlib.pyplot as plt

# ============================================
# Load EDF EEG file
# ============================================

raw = mne.io.read_raw_edf(
    "Data/S001R01.edf",
    preload=True
)

print(raw)

# ============================================
# Sampling frequency
# ============================================

fs = raw.info['sfreq']
print(f"\nSampling Frequency: {fs} Hz")

# ============================================
# Basic preprocessing
# ============================================

# Bandpass filter
raw.filter(
    0.5,
    70.,
    fir_design='firwin'
)

# Remove powerline noise
raw.notch_filter(60.)

# ============================================
# EEG Band Definitions
# ============================================

bands = {
    'Delta': (0.5, 4),
    'Theta': (4, 8),
    'Alpha': (8, 13),
    'Beta':  (13, 30),
    'Gamma': (30, 70)
}

# ============================================
# Compute Power Spectral Density
# ============================================

spectrum = raw.compute_psd(
    fmin=0.5,
    fmax=70
)

psds, freqs = spectrum.get_data(return_freqs=True)

# ============================================
# Compute band powers
# ============================================

print("\nEEG Band Powers:")

band_power = {}

for name, (lo, hi) in bands.items():

    idx = np.logical_and(
        freqs >= lo,
        freqs <= hi
    )

    power = psds[:, idx].mean(axis=1).mean()

    band_power[name] = power

    print(f"{name:6s}: {power:.3e} µV²/Hz")

# ============================================
# Plot PSD
# ============================================

mean_psd = psds.mean(axis=0)

plt.figure(figsize=(12, 6))

plt.semilogy(freqs, mean_psd)

plt.title("Average EEG Power Spectral Density")
plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (µV²/Hz)")

plt.grid(True)

# Mark EEG bands
for name, (lo, hi) in bands.items():
    plt.axvspan(lo, hi, alpha=0.1, label=name)

plt.legend()

plt.tight_layout()

# ============================================
# Extract Events
# ============================================

events, event_dict = mne.events_from_annotations(raw)

print("\nEvents found:")
print(event_dict)

# ============================================
# Create Epochs
# ============================================

if len(events) > 0:

    epochs = mne.Epochs(
        raw,
        events,
        tmin=-0.2,
        tmax=0.8,
        preload=True
    )

    print("\nEpochs created:")
    print(epochs)

# ============================================
# Show plots
# ============================================

plt.show()