import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch
from scipy.io import loadmat

# ============================================
# Load Ninapro DB5 MAT file
# ============================================

data = loadmat("data/S1_A1_E2.mat")

print("MAT keys:")
print(data.keys())

# --------------------------------------------
# Ninapro usually stores EMG in 'emg'
# Shape: samples x channels
# --------------------------------------------

emg_all = data['emg']

print("EMG shape:", emg_all.shape)

# Select one EMG channel
channel = 0
emg_raw = emg_all[:, channel]

# ============================================
# Sampling frequency
# Ninapro DB5 uses 2000 Hz
# ============================================

fs = 2000

# ============================================
# Band-pass filter (20–500 Hz)
# ============================================

lowcut = 20
highcut = 500

b, a = butter(
    4,
    [lowcut / (fs / 2), highcut / (fs / 2)],
    btype='band'
)

emg = filtfilt(b, a, emg_raw)

# ============================================
# RMS Envelope
# 100 ms window with 50% overlap
# ============================================

win = int(0.1 * fs)      # 100 ms
step = win // 2          # 50% overlap

rms = []

for i in range(0, len(emg) - win, step):
    segment = emg[i:i + win]
    rms_val = np.sqrt(np.mean(segment ** 2))
    rms.append(rms_val)

rms = np.array(rms)

# Time axis for RMS
rms_time = np.arange(len(rms)) * step / fs

# ============================================
# Power Spectral Density
# ============================================

f, psd = welch(
    emg,
    fs=fs,
    nperseg=512
)

# Use only 20–500 Hz
mask = (f >= 20) & (f <= 500)

f_band = f[mask]
psd_band = psd[mask]

# ============================================
# Median Frequency (MDF)
# ============================================

cum_psd = np.cumsum(psd_band)

mdf_index = np.searchsorted(
    cum_psd,
    cum_psd[-1] / 2
)

mdf = f_band[mdf_index]

print(f"\nMedian Frequency: {mdf:.2f} Hz")

# ============================================
# Plot Results
# ============================================

time = np.arange(len(emg)) / fs

plt.figure(figsize=(14, 10))

# --------------------------------------------
# Raw vs Filtered EMG
# --------------------------------------------

plt.subplot(3, 1, 1)
plt.plot(time, emg_raw, label='Raw EMG')
plt.plot(time, emg, label='Filtered EMG', alpha=0.8)
plt.title("sEMG Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()

# --------------------------------------------
# RMS Envelope
# --------------------------------------------

plt.subplot(3, 1, 2)
plt.plot(rms_time, rms)
plt.title("RMS Envelope")
plt.xlabel("Time (s)")
plt.ylabel("RMS")

# --------------------------------------------
# Power Spectral Density
# --------------------------------------------

plt.subplot(3, 1, 3)
plt.semilogy(f_band, psd_band)
plt.axvline(mdf, linestyle='--',
            label=f'MDF = {mdf:.1f} Hz')

plt.title("Power Spectral Density")
plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD")
plt.legend()

plt.tight_layout()
plt.show()