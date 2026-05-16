import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

# pip install wfdb numpy matplotlib scipy

# Load ECG record
record = wfdb.rdrecord("mitdb/100", sampto=3600)

# MLII lead
ecg = record.p_signal[:, 0]

# Sampling frequency
fs = record.fs
time = np.arange(len(ecg)) / fs

# Band-pass filter
b, a = butter(2, [0.5 / (fs / 2), 40 / (fs / 2)], btype="band")
ecg_f = filtfilt(b, a, ecg)

# Detect R-peaks on filtered signal
peaks, _ = find_peaks(
    ecg_f,
    distance=int(0.6 * fs),
    height=np.percentile(ecg_f, 95) * 0.5,
)

# RR intervals and heart rate
rr = np.diff(peaks) / fs
hr = 60 / rr

print(f"Mean HR: {hr.mean():.1f} bpm")
print(f"HRV SDNN: {rr.std() * 1000:.1f} ms")

# Filtered and unfiltered on the same axes
plt.figure(figsize=(12, 4))
plt.plot(time, ecg, color="C0", alpha=0.5, linewidth=0.8, label="Unfiltered")
plt.plot(time, ecg_f, color="C1", linewidth=1.0, label="Filtered")
plt.plot(time[peaks], ecg_f[peaks], "rx", markersize=6, label="R-peaks")
plt.legend(loc="upper right")
plt.title("ECG: Unfiltered vs Filtered (MLII)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude (mV)")
plt.tight_layout()
plt.show()
