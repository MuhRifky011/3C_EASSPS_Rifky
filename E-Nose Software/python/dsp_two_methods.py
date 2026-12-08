"""Dua operasi per kanal: MA centered valid dan selisih temporal.

MATEMATIKA:
MA: y[n] = (1/M) sum_{k=0}^{M-1} x[n-k], kernel FIR; nilai ditempatkan
    di tengah jendela untuk plotting OFFLINE. Tepi tidak valid = NaN.
FD: d[n] = x[n] - x[n-1] (delta indeks, bukan derivative per detik).
Keduanya dihitung independen dari sinyal RAW yang sama.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def window_for_length(n: int, window: int) -> int:
    if window < 1 or window % 2 != 1:
        raise ValueError("window harus bilangan ganjil positif")
    if n < 1:
        raise ValueError("Sinyal kosong")
    return min(window, n if n % 2 else n - 1)


def process_signal(axis, x, window=5):
    axis = np.asarray(axis, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(axis) != len(x) or len(x) == 0 or not np.isfinite(x).all() or not np.isfinite(axis).all():
        raise ValueError("Input harus finite dan selaras")
    m = window_for_length(len(x), window)
    r = m // 2
    ma = np.full(len(x), np.nan, dtype=float)
    if m == 1:
        ma[:] = x
    else:
        # Konvolusi valid, bukan zero-padding. Penyelarasan ke PUSAT jendela offline.
        ma[r:len(x)-r] = np.convolve(x, np.ones(m, dtype=float) / m, mode="valid")
    diff = np.full(len(x), np.nan, dtype=float)
    if len(x) > 1:
        diff[1:] = np.diff(x)
    return pd.DataFrame({"axis_value": axis, "raw": x, "moving_average": ma,
                         "first_difference": diff}), m


def compute_metrics(frame, effective_window, axis_kind):
    raw = frame["raw"].to_numpy(float)
    ma = frame["moving_average"].to_numpy(float)
    diff = frame["first_difference"].to_numpy(float)
    valid = np.isfinite(ma)
    if valid.sum() > 0:
        rms_change = float(np.sqrt(np.mean((ma[valid] - raw[valid]) ** 2)))
        idx = np.flatnonzero(valid)
        a = np.diff(raw[idx]); b = np.diff(ma[idx])
        rough = (float(np.std(b) / np.std(a)) if a.size and np.std(a) > 0 else None)
    else:
        rms_change = None; rough = None
    return {"n_samples": len(frame), "m_effective": effective_window,
            "axis_kind": axis_kind, "mean_raw": float(np.mean(raw)),
            "rms_change_ma_vs_raw": rms_change,
            "roughness_ratio": rough,
            "rms_first_difference": (float(np.sqrt(np.nanmean(diff[1:]**2))) if len(diff) > 1 else None),
            "first_difference_unit": "delta nilai per langkah sampel (BUKAN otomatis per detik)"}
