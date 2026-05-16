import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.signal import butter, filtfilt

# pip install wfdb numpy matplotlib scipy

# Load ECG record
record = wfdb.rdrecord('mitdb/100', sampto=3600)

# MLII lead
ecg = record.p_signal[:, 0]

# Sampling frequency
fs = record.fs

# Band-pass filter
b, a = butter(2, [0.5/180, 40/180], btype='band')
ecg_f = filtfilt(b, a, ecg)

# Detect R-peaks
peaks, _ = find_peaks(
    ecg_f,
    distance=int(0.6 * fs),
    height=np.percentile(ecg_f, 95) * 0.5
)

# RR intervals
rr = np.diff(peaks) / fs

# Heart rate
hr = 60 / rr

print(f"Mean HR: {hr.mean():.1f} bpm")
print(f"HRV SDNN: {rr.std() * 1000:.1f} ms")

# Plot ECG (unfiltered and filtered on the same axes)
plt.figure(figsize=(12, 4))
plt.plot(ecg, alpha=0.6, label="Unfiltered ECG")
plt.plot(ecg_f, label="Filtered ECG")
plt.plot(peaks, ecg_f[peaks], "rx", label="R-peaks")
plt.legend()
plt.title("ECG: Unfiltered vs Filtered with R-Peak Detection")
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.show()