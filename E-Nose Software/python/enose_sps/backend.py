"""enose_sps.backend -- antarmuka terpadu backend Python vs Rust (PyO3 / CLI fallback).

Secara otomatis mendeteksi modul ekstensi PyO3 ``enose_dsp``. Seluruh fungsi
membungkus panggilan buffer-protocol Rust dan mengonversi ``bytes`` keluaran
menjadi ``np.ndarray`` float64 / complex128 dengan API identik ke ``enose_sps.dsp``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from . import dsp as py_dsp

try:
    import enose_dsp as _rs
    HAS_RUST_PYO3 = True
except ImportError:
    _rs = None
    HAS_RUST_PYO3 = False


def find_cli_binary() -> Path | None:
    """Cari binary ``enose-cli`` (di target/release atau PATH)."""
    root = Path(__file__).resolve().parents[2]
    candidates = [
        root / "rust" / "enose-dsp" / "target" / "release" / "enose-cli.exe",
        root / "rust" / "enose-dsp" / "target" / "release" / "enose-cli",
        root / "rust" / "enose-dsp" / "target" / "debug" / "enose-cli.exe",
    ]
    for p in candidates:
        if p.exists():
            return p
    found = shutil.which("enose-cli")
    return Path(found) if found else None


HAS_RUST_CLI = find_cli_binary() is not None


def _f64_in(x) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float64)


def _c64_in(x) -> np.ndarray:
    c = np.ascontiguousarray(x, dtype=np.complex128)
    return np.ascontiguousarray(c.view(np.float64))


def _f64_out(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<f8").copy()


def _c64_out(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<c16").copy()


class RustBackend:
    """Pembungkus API identik ``enose_sps.dsp`` yang memanggil modul PyO3 ``enose_dsp``."""

    FEATURE_NAMES = py_dsp.FEATURE_NAMES

    def __init__(self):
        if not HAS_RUST_PYO3:
            raise RuntimeError("Modul PyO3 enose_dsp tidak terpasang di environment ini")
        self._m = _rs

    def convolve(self, x, h, mode: str = "full") -> np.ndarray:
        return _f64_out(self._m.convolve(_f64_in(x), _f64_in(h), mode))

    def moving_average_kernel(self, M: int) -> np.ndarray:
        return _f64_out(self._m.moving_average_kernel(int(M)))

    def gaussian_kernel(self, sigma: float, truncate: float = 4.0) -> np.ndarray:
        return _f64_out(self._m.gaussian_kernel(float(sigma), float(truncate)))

    def savgol_coeffs(self, w: int, p: int, d: int = 0, dt: float = 1.0) -> np.ndarray:
        return _f64_out(self._m.savgol_coeffs(int(w), int(p), int(d), float(dt)))

    def savgol_filter(self, x, w: int, p: int, d: int = 0, dt: float = 1.0) -> np.ndarray:
        return _f64_out(self._m.savgol_filter(_f64_in(x), int(w), int(p), int(d), float(dt)))

    def xcorr(self, x, y) -> np.ndarray:
        return _f64_out(self._m.xcorr(_f64_in(x), _f64_in(y)))

    def dft(self, x) -> np.ndarray:
        arr = np.asarray(x)
        if np.iscomplexobj(arr):
            return _c64_out(self._m.dft_c(_c64_in(arr)))
        return _c64_out(self._m.dft(_f64_in(arr)))

    def fft(self, x, nfft: int | None = None) -> np.ndarray:
        arr = np.asarray(x)
        n = None if nfft is None else int(nfft)
        if np.iscomplexobj(arr):
            return _c64_out(self._m.fft_c(_c64_in(arr), n))
        return _c64_out(self._m.fft(_f64_in(arr), n))

    def ifft(self, X) -> np.ndarray:
        return _c64_out(self._m.ifft(_c64_in(X)))

    def goertzel(self, x, k: float) -> complex:
        re, im = self._m.goertzel(_f64_in(x), float(k))
        return complex(re, im)

    def window(self, name: str, N: int, sym: bool = True) -> np.ndarray:
        return _f64_out(self._m.window(str(name), int(N), bool(sym)))

    def periodogram(self, x, fs: float = 1.0, win: str = "rect",
                    nfft: int | None = None, detrend: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        fb, pb = self._m.periodogram(_f64_in(x), float(fs), str(win),
                                     None if nfft is None else int(nfft), bool(detrend))
        return _f64_out(fb), _f64_out(pb)

    def welch(self, x, fs: float = 1.0, win: str = "hann", nperseg: int = 256,
              noverlap: int | None = None, nfft: int | None = None,
              detrend: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        fb, pb = self._m.welch(
            _f64_in(x), float(fs), str(win), int(nperseg),
            None if noverlap is None else int(noverlap),
            None if nfft is None else int(nfft), bool(detrend),
        )
        return _f64_out(fb), _f64_out(pb)

    def stft(self, x, fs: float = 1.0, win: str = "hann", nperseg: int = 256,
             noverlap: int | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        fb, tb, zb, nf, nt = self._m.stft(
            _f64_in(x), float(fs), str(win), int(nperseg),
            None if noverlap is None else int(noverlap),
        )
        return _f64_out(fb), _f64_out(tb), _c64_out(zb).reshape(nf, nt)

    def fir_design(self, numtaps: int, cutoff, fs: float = 2.0,
                   kind: str = "lowpass", win: str = "hamming") -> np.ndarray:
        c = [float(v) for v in np.atleast_1d(cutoff)]
        return _f64_out(self._m.fir_design(int(numtaps), c, float(fs), str(kind), str(win)))

    def butter(self, order: int, cutoff, fs: float = 2.0,
               kind: str = "lowpass") -> Tuple[np.ndarray, np.ndarray]:
        c = [float(v) for v in np.atleast_1d(cutoff)]
        bb, ab = self._m.butter(int(order), c, float(fs), str(kind))
        return _f64_out(bb), _f64_out(ab)

    def lfilter(self, b, a, x, zi=None):
        z_arg = None if zi is None else _f64_in(zi)
        yb, zfb = self._m.lfilter(_f64_in(b), _f64_in(a), _f64_in(x), z_arg)
        y = _f64_out(yb)
        if zi is None:
            return y
        return y, _f64_out(zfb)

    def lfilter_zi(self, b, a) -> np.ndarray:
        return _f64_out(self._m.lfilter_zi(_f64_in(b), _f64_in(a)))

    def filtfilt(self, b, a, x, padlen: int | None = None) -> np.ndarray:
        p = None if padlen is None else int(padlen)
        return _f64_out(self._m.filtfilt(_f64_in(b), _f64_in(a), _f64_in(x), p))

    def freqz(self, b, a=1.0, n: int = 512, fs: float = 2 * np.pi) -> Tuple[np.ndarray, np.ndarray]:
        fb, hb = self._m.freqz(_f64_in(np.atleast_1d(b)), _f64_in(np.atleast_1d(a)), int(n), float(fs))
        return _f64_out(fb), _c64_out(hb)

    def median_filter(self, x, k: int) -> np.ndarray:
        return _f64_out(self._m.median_filter(_f64_in(x), int(k)))

    def hampel(self, x, k: int, nsigma: float = 3.0) -> np.ndarray:
        return _f64_out(self._m.hampel(_f64_in(x), int(k), float(nsigma)))

    def baseline_correct(self, x, n_base: int, mode: str = "difference") -> np.ndarray:
        return _f64_out(self._m.baseline_correct(_f64_in(x), int(n_base), str(mode)))

    def response_features(self, x, dt: float = 1.0) -> Dict[str, float]:
        vals = self._m.response_features(_f64_in(x), float(dt))
        return dict(zip(self.FEATURE_NAMES, [float(v) for v in vals]))

    def process_channel(self, x, fs: float, hampel_k: int = 3, nsigma: float = 3.0,
                        cutoff: float = 0.0, order: int = 4, n_base: int = 10,
                        baseline_mode: str = "difference") -> Tuple[np.ndarray, Dict[str, float]]:
        yb, fvals = self._m.process_channel(
            _f64_in(x), float(fs), int(hampel_k), float(nsigma),
            float(cutoff), int(order), int(n_base), str(baseline_mode),
        )
        return _f64_out(yb), dict(zip(self.FEATURE_NAMES, [float(v) for v in fvals]))


def run_cli(args: list[str]) -> str:
    """Jalankan fallback CLI ``enose-cli`` dan kembalikan stdout."""
    cli = find_cli_binary()
    if cli is None:
        raise FileNotFoundError("enose-cli tidak ditemukan; kompilasi dulu dengan cargo build --release")
    proc = subprocess.run(
        [str(cli), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def get_backend(name: str = "auto"):
    """Kembalikan modul backend ('python', 'rust', atau 'auto')."""
    name = name.lower()
    if name == "python":
        return py_dsp
    if name == "rust":
        return RustBackend()
    if name == "auto":
        return RustBackend() if HAS_RUST_PYO3 else py_dsp
    raise ValueError(f"backend tidak dikenal: {name}")
