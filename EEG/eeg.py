# https://physionet.org/content/eegmmidb/1.0.0/S001/#files-panel
# pip install mne numpy matplotlib scipy
from pathlib import Path

import mne
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

# ============================================
# Load EDF EEG file
# ============================================

DATA_DIR = Path(__file__).resolve().parent / "Data"
edf_path = DATA_DIR / "S001R01.edf"

raw = mne.io.read_raw_edf(edf_path, preload=True)

print(raw)

# ============================================
# Recording summary
# ============================================

fs = raw.info["sfreq"]
duration = raw.times[-1]
eeg_picks = mne.pick_types(raw.info, eeg=True, exclude="bads")

print(f"\nSampling frequency: {fs} Hz")
print(f"Duration: {duration:.1f} s")
print(f"EEG channels: {len(eeg_picks)}")

# ============================================
# Basic preprocessing
# ============================================

raw.filter(0.5, 70.0, fir_design="firwin")
raw_no_notch = raw.copy()
raw.notch_filter(60.0)

# ============================================
# EEG band definitions
# ============================================

bands = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 70),
}

# ============================================
# Compute power spectral density
# ============================================

spectrum = raw.compute_psd(fmin=0.5, fmax=70)
psds, freqs = spectrum.get_data(return_freqs=True)

# ============================================
# Compute band powers
# ============================================

print("\nEEG band powers (mean across channels):")

band_power = {}

for name, (lo, hi) in bands.items():
    idx = np.logical_and(freqs >= lo, freqs <= hi)
    power = psds[:, idx].mean(axis=1).mean()
    band_power[name] = power
    print(f"{name:6s}: {power:.3e} µV²/Hz")

dominant_band = max(band_power, key=band_power.get)
print(f"\nDominant band: {dominant_band}")

# ============================================
# Channels for time-domain plots
# ============================================

# Prefer midline / centro-parietal montage when present
preferred = ["Fc3.", "C3..", "Cz..", "C4..", "P3..", "O1.."]
display_names = [ch for ch in preferred if ch in raw.ch_names]
if len(display_names) < 4:
    display_names = [raw.ch_names[i] for i in eeg_picks[:6]]
display_picks = [raw.ch_names.index(ch) for ch in display_names]

plot_duration = min(10.0, duration)
n_samples = int(plot_duration * fs)
data, times = raw[display_picks, :n_samples]

# ============================================
# Extract events and epochs
# ============================================

events, event_dict = mne.events_from_annotations(raw)

print("\nEvents found:")
print(event_dict)

epochs = None
if len(events) > 0:
    # Event at t=0 cannot use a pre-stimulus baseline window
    earliest_event = events[:, 0].min()
    tmin = -0.2 if earliest_event >= int(0.2 * fs) else 0.0
    baseline = (tmin, 0) if tmin < 0 else None

    epochs = mne.Epochs(
        raw,
        events,
        tmin=tmin,
        tmax=0.8,
        baseline=baseline,
        preload=True,
        reject=None,
        flat=None,
        verbose=False,
    )
    print("\nEpochs created:")
    print(epochs)

# ============================================
# Multi-panel figure
# ============================================

mean_psd = psds.mean(axis=0)
scale = np.std(data) * 5

fig = plt.figure(figsize=(14, 14))

# --------------------------------------------
# Filtered EEG (stacked channels)
# --------------------------------------------

ax1 = fig.add_subplot(4, 1, 1)
for i, ch_name in enumerate(display_names):
    offset = i * scale
    ax1.plot(times, data[i] + offset, linewidth=0.7, label=ch_name)
ax1.set_title(f"Filtered EEG — first {plot_duration:.0f} s")
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Amplitude + offset (µV)")
ax1.set_yticks([])
ax1.legend(loc="upper right", fontsize=8, ncol=2)
ax1.grid(True, alpha=0.3)

# --------------------------------------------
# Band power bar chart
# --------------------------------------------

ax2 = fig.add_subplot(4, 1, 2)
names = list(band_power.keys())
values = [band_power[n] for n in names]
colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(names)))
bars = ax2.bar(names, values, color=colors, edgecolor="black", linewidth=0.5)
ax2.set_title("Average band power (all channels)")
ax2.set_ylabel("PSD (µV²/Hz)")
ax2.grid(True, axis="y", alpha=0.3)
for bar, val in zip(bars, values):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{val:.2e}",
        ha="center",
        va="bottom",
        fontsize=8,
    )

# --------------------------------------------
# Power spectral density
# --------------------------------------------

ax3 = fig.add_subplot(4, 1, 3)
ax3.semilogy(freqs, mean_psd, color="black", linewidth=1.2, label="Mean across channels")
for pick, ch_name in zip(display_picks[:3], display_names[:3]):
    ch_psd = psds[pick]
    ax3.semilogy(freqs, ch_psd, alpha=0.5, linewidth=0.8, label=ch_name)
ax3.set_title("Power spectral density")
ax3.set_xlabel("Frequency (Hz)")
ax3.set_ylabel("PSD (µV²/Hz)")
ax3.grid(True, which="both", alpha=0.3)
for name, (lo, hi) in bands.items():
    ax3.axvspan(lo, hi, alpha=0.08, color=colors[list(bands.keys()).index(name)])
ax3.legend(fontsize=8, loc="upper right")

# --------------------------------------------
# Spectrogram (single channel) or epoch average
# --------------------------------------------

ax4 = fig.add_subplot(4, 1, 4)

spec_ch = display_names[len(display_names) // 2]
spec_idx = raw.ch_names.index(spec_ch)
spec_data = raw[spec_idx][0][0]

f_spec, t_spec, Sxx = spectrogram(
    spec_data,
    fs=fs,
    nperseg=int(2 * fs),
    noverlap=int(fs),
)
Sxx_db = 10 * np.log10(Sxx + 1e-20)

mesh = ax4.pcolormesh(t_spec, f_spec, Sxx_db, shading="gouraud", cmap="magma")
ax4.set_ylim(0, 40)
ax4.set_title(f"Spectrogram — {spec_ch}")
ax4.set_xlabel("Time (s)")
ax4.set_ylabel("Frequency (Hz)")
fig.colorbar(mesh, ax=ax4, label="Power (dB)")

if epochs is not None and len(epochs) > 0:
    evoked = epochs.average()
    ev_ch = 0
    if spec_ch in evoked.ch_names:
        ev_ch = evoked.ch_names.index(spec_ch)
    inset = ax4.inset_axes([0.62, 0.55, 0.35, 0.4])
    inset.plot(
        evoked.times,
        evoked.data[ev_ch] * 1e6,
        color="cyan",
        linewidth=1.2,
    )
    inset.axhline(0, color="white", linewidth=0.5, alpha=0.5)
    inset.set_title("Epoch average", fontsize=8, color="white")
    inset.set_xlabel("Time (s)", fontsize=7)
    inset.set_ylabel("µV", fontsize=7)
    inset.tick_params(labelsize=6)
    inset.set_facecolor("0.15")

fig.suptitle(
    f"EEG summary — {edf_path.name} | {dominant_band} dominant",
    fontsize=13,
    y=0.995,
)
plt.tight_layout()

# ============================================
# Notch filter comparison (second window)
# ============================================

nperseg = int(2 * fs)
noverlap = int(fs)


def channel_spectrogram_db(raw_data, channel_index):
    signal = raw_data[channel_index][0][0]
    f_axis, t_axis, power = spectrogram(
        signal,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
    )
    return f_axis, t_axis, 10 * np.log10(power + 1e-20)


f_no, t_no, spec_no_db = channel_spectrogram_db(raw_no_notch, spec_idx)
f_yes, t_yes, spec_yes_db = channel_spectrogram_db(raw, spec_idx)

# Shared color scale so differences are visible
vmin = min(np.percentile(spec_no_db, 5), np.percentile(spec_yes_db, 5))
vmax = max(np.percentile(spec_no_db, 95), np.percentile(spec_yes_db, 95))

fig_notch = plt.figure(figsize=(14, 5))
fig_notch.suptitle(
    f"Spectrogram comparison — {spec_ch} | {edf_path.name}",
    fontsize=13,
)

ax_no = fig_notch.add_subplot(1, 2, 1)
mesh_no = ax_no.pcolormesh(
    t_no, f_no, spec_no_db, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax
)
ax_no.set_ylim(0, 70)
# ax_no.axhline(60, color="cyan", linewidth=0.8, linestyle="--", alpha=0.8)
ax_no.set_title("Bandpass only (no notch)")
ax_no.set_xlabel("Time (s)")
ax_no.set_ylabel("Frequency (Hz)")

ax_yes = fig_notch.add_subplot(1, 2, 2)
mesh_yes = ax_yes.pcolormesh(
    t_yes, f_yes, spec_yes_db, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax
)
ax_yes.set_ylim(0, 70)
# ax_yes.axhline(60, color="cyan", linewidth=0.8, linestyle="--", alpha=0.8)
ax_yes.set_title("Bandpass + 60 Hz notch")
ax_yes.set_xlabel("Time (s)")
ax_yes.set_ylabel("Frequency (Hz)")

fig_notch.colorbar(mesh_yes, ax=[ax_no, ax_yes], label="Power (dB)", shrink=0.9)
fig_notch.tight_layout()

# ============================================
# Show plots
# ============================================

plt.show()
