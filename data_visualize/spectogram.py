import numpy as np
import matplotlib.pyplot as plt


# 그 s(f) 함수
def compute_scales(frequencies, omega_0=5):
    return (omega_0 + np.sqrt(2 + omega_0 ** 2)) / (4 * np.pi * frequencies)

# Morlet wavelet
def morlet(t, s, w=5):
    eta = t / s
    wavelet = (np.pi**-0.25) * np.exp(1j * w * eta) * np.exp(-0.5 * eta**2)
    return wavelet / np.sqrt(s)



# CWT
def cwt(y, s, t, w=5):
    n = len(t)
    dt = t[1] - t[0]
    after_cwt = np.zeros((len(s), n), dtype=complex)
    for idx, i in enumerate(s):
        t_wave = np.arange(-5*i, 5*i, dt)
        wavelet = morlet(t_wave, i, w)
        conv = np.convolve(y, wavelet[::-1], mode='same') * dt
        after_cwt[idx, :] = conv

    return after_cwt

# C(s)
def C_s(s, omega0=5):
    const = np.pi**(-1/4)
    exp_term = np.exp((1/4) * (omega0 - np.sqrt(omega0**2 + 2))**2)
    C_s = (const / np.sqrt(2 * s)) * exp_term
    return C_s  