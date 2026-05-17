# https://physionet.org/content/mimic3wdb/1.0/30/3000003/#files-panel
from pathlib import Path

import wfdb
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import (
    butter,
    filtfilt,
    find_peaks
)

# ============================================
# Load PPG waveform from PhysioNet
# ============================================

DATA_DIR = Path(__file__).resolve().parent / "Data"
record_path = DATA_DIR / "3000003_0003"

record = wfdb.rdrecord(str(record_path))

print(record)

# ============================================
# Inspect available channels
# ============================================

print("\nAvailable channels:")
print(record.sig_name)

# --------------------------------------------
# Select PLETH channel if available
# --------------------------------------------

channel_index = 0

for i, name in enumerate(record.sig_name):

    if 'PLETH' in name.upper():
        channel_index = i
        break

ppg_raw = record.p_signal[:, channel_index]

# ============================================
# Sampling frequency
# ============================================

fs = int(record.fs)

print(f"\nSampling Frequency: {fs} Hz")

# ============================================
# Band-pass filter (0.5–8 Hz)
# ============================================

lowcut = 0.5
highcut = 8

b, a = butter(
    3,
    [lowcut/(fs/2), highcut/(fs/2)],
    btype='band'
)

ppg = filtfilt(b, a, ppg_raw)

# ============================================
# Peak Detection
# ============================================

peaks, properties = find_peaks(
    ppg,
    distance=int(0.4 * fs),
    prominence=np.std(ppg) * 0.5
)

print(f"\nDetected Peaks: {len(peaks)}")

# ============================================
# Heart Rate
# ============================================

rr = np.diff(peaks) / fs

hr = 60 / rr

print(f"\nPPG-derived HR: {hr.mean():.1f} bpm")

# ============================================
# Simulated SpO2 Calculation
# ============================================

# ------------------------------------------------
# Real pulse oximeters require:
#   RED and IR wavelengths
#
# Here we simulate them from the PPG waveform
# for demonstration purposes.
# ------------------------------------------------

red_signal = ppg * 0.98
ir_signal  = ppg * 1.02

# AC component
ac_red = np.std(red_signal)
ac_ir  = np.std(ir_signal)

# DC component
dc_red = np.mean(np.abs(red_signal))
dc_ir  = np.mean(np.abs(ir_signal))

# Ratio-of-ratios
R = (ac_red / dc_red) / (ac_ir / dc_ir)

# Empirical calibration
spo2 = 110 - 25 * R

spo2 = np.clip(spo2, 70, 100)

print(f"Estimated SpO2: {spo2:.1f}%")

# ============================================
# Fourier Transform
# ============================================

n = len(ppg)
spectrum = np.fft.rfft(ppg)
freqs_fft = np.fft.rfftfreq(n, d=1 / fs)
magnitude = np.abs(spectrum) / n

# ============================================
# Plot Results
# ============================================

time = np.arange(len(ppg)) / fs

plt.figure(figsize=(14, 10))

# --------------------------------------------
# Raw vs filtered PPG
# --------------------------------------------

plt.subplot(3, 1, 1)

plt.plot(time, ppg_raw,
         label='Raw PPG',
         alpha=0.5)

plt.plot(time, ppg,
         label='Filtered PPG')

plt.plot(
    peaks / fs,
    ppg[peaks],
    'rx',
    label='Detected Peaks'
)

plt.title("PPG Signal with Peak Detection")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()

# --------------------------------------------
# Heart rate trend
# --------------------------------------------

plt.subplot(3, 1, 2)

hr_time = peaks[1:] / fs

plt.plot(hr_time, hr)

plt.title("Heart Rate Trend")
plt.xlabel("Time (s)")
plt.ylabel("BPM")

# --------------------------------------------
# Fourier magnitude spectrum
# --------------------------------------------

plt.subplot(3, 1, 3)

plt.plot(freqs_fft, magnitude)
plt.xlim(0, min(15, fs / 2))

plt.title("Fourier Transform (Magnitude Spectrum)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("|X(f)|")

plt.tight_layout()
plt.show()