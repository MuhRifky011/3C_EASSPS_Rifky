"""enose_sps.dsp -- pustaka DSP e-nose yang diimplementasikan dari definisinya.

Seluruh fungsi hanya memakai NumPy untuk operasi array dasar (tidak memanggil
``np.convolve``, ``np.fft`` maupun SciPy).  API-nya identik dengan crate Rust
``enose-dsp`` sehingga keduanya dapat diuji silang (lihat ``python/tests``).

Materi 1 : konvolusi, kernel penghalus, Savitzky-Golay, korelasi silang
Materi 2 : DFT, FFT radix-2 (Cooley-Tukey) + Bluestein, IFFT, Goertzel,
           jendela, periodogram, Welch, STFT
Materi 3 : FIR metode jendela, Butterworth (bilinear + prewarping), lfilter
           (DF-II-T), lfilter_zi, filtfilt, freqz, median, Hampel
Khusus   : baseline_correct, response_features
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

__all__ = [
    "convolve", "moving_average_kernel", "gaussian_kernel", "savgol_coeffs",
    "savgol_filter", "xcorr", "dft", "fft", "ifft", "goertzel", "window",
    "periodogram", "welch", "stft", "fir_design", "butter", "lfilter",
    "lfilter_zi", "filtfilt", "freqz", "median_filter", "hampel",
    "baseline_correct", "response_features", "FEATURE_NAMES", "next_pow2",
    "solve_linear",
]

FEATURE_NAMES = (
    "peak", "t_peak", "steady_state", "area", "max_slope", "min_slope",
    "rise_time_10_90", "energy", "spectral_centroid",
)


def _as1d(x) -> np.ndarray:
    a = np.ascontiguousarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError("input harus 1-D")
    return a


# ---------------------------------------------------------------------------
# Aljabar linear kecil (dipakai savgol, lfilter_zi) -- eliminasi Gauss
# ---------------------------------------------------------------------------
def solve_linear(A, b) -> np.ndarray:
    """Selesaikan A x = b dengan eliminasi Gauss + pivot parsial."""
    A = np.array(A, dtype=np.float64, copy=True)
    b = np.array(b, dtype=np.float64, copy=True)
    n = A.shape[0]
    for col in range(n):
        piv = col + int(np.argmax(np.abs(A[col:, col])))
        if abs(A[piv, col]) < 1e-300:
            raise np.linalg.LinAlgError("matriks singular")
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
            b[[col, piv]] = b[[piv, col]]
        for r in range(col + 1, n):
            f = A[r, col] / A[col, col]
            if f != 0.0:
                A[r, col:] -= f * A[col, col:]
                b[r] -= f * b[col]
    x = np.zeros(n)
    for r in range(n - 1, -1, -1):
        x[r] = (b[r] - np.dot(A[r, r + 1:], x[r + 1:])) / A[r, r]
    return x


# ---------------------------------------------------------------------------
# Materi 1: Konvolusi
# ---------------------------------------------------------------------------
def convolve(x, h, mode: str = "full") -> np.ndarray:
    """Konvolusi linear y[n] = sum_k h[k] x[n-k].

    mode: 'full' (N+M-1), 'same' (N, terpusat seperti SciPy), 'valid' (N-M+1).
    Implementasi langsung: penjumlahan M salinan x yang digeser (O(NM)).
    """
    x = _as1d(x)
    h = _as1d(h)
    n, m = len(x), len(h)
    if n == 0 or m == 0:
        raise ValueError("input kosong")
    full = np.zeros(n + m - 1)
    for k in range(m):
        full[k:k + n] += h[k] * x
    if mode == "full":
        return full
    if mode == "same":
        start = (m - 1) // 2
        return full[start:start + n].copy()
    if mode == "valid":
        if m > n:
            raise ValueError("valid: panjang kernel > panjang sinyal")
        return full[m - 1:n].copy()
    raise ValueError(f"mode tidak dikenal: {mode}")


def moving_average_kernel(M: int) -> np.ndarray:
    if M < 1:
        raise ValueError("M >= 1")
    return np.full(M, 1.0 / M)


def gaussian_kernel(sigma: float, truncate: float = 4.0) -> np.ndarray:
    """Kernel Gauss ternormalisasi, panjang 2r+1 dengan r = int(truncate*sigma+0.5)."""
    if sigma <= 0:
        raise ValueError("sigma > 0")
    r = int(truncate * sigma + 0.5)
    n = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-0.5 * (n / sigma) ** 2)
    return g / g.sum()


def _savgol_general(w: int, p: int, d: int, dt: float, pos: int) -> np.ndarray:
    """Koefisien SG (bentuk 'dot') untuk evaluasi pada posisi `pos` di jendela.

    Solusi norma-minimum sistem A c = y dengan A[k, j] = u_j^k,
    u_j = (j - pos)/s (skala s menjaga kondisi numerik), y_d = d!/(dt*s)^d.
    """
    s = max(float(w - 1) / 2.0, 1.0)
    u = (np.arange(w, dtype=np.float64) - pos) / s
    A = np.vstack([u ** k for k in range(p + 1)])  # (p+1, w)
    y = np.zeros(p + 1)
    y[d] = math.factorial(d) / (dt * s) ** d
    G = A @ A.T
    z = solve_linear(G, y)
    return A.T @ z


def savgol_coeffs(w: int, p: int, d: int = 0, dt: float = 1.0) -> np.ndarray:
    """Koefisien Savitzky-Golay untuk konvolusi (konvensi SciPy use='conv')."""
    if w % 2 != 1 or w < 1:
        raise ValueError("w harus ganjil")
    if p >= w:
        raise ValueError("p < w")
    if d > p:
        return np.zeros(w)
    c = _savgol_general(w, p, d, dt, w // 2)
    return c[::-1].copy()


def savgol_filter(x, w: int, p: int, d: int = 0, dt: float = 1.0) -> np.ndarray:
    """Filter SG; tepi ditangani seperti SciPy mode='interp' (fit polinom di tepi)."""
    x = _as1d(x)
    n = len(x)
    if n < w:
        raise ValueError("panjang sinyal < w")
    half = w // 2
    c = savgol_coeffs(w, p, d, dt)
    y = convolve(x, c, "same")
    if d > p:
        y[:] = 0.0
        return y
    for i in range(half):
        ce = _savgol_general(w, p, d, dt, i)
        y[i] = np.dot(ce, x[:w])
        ce = _savgol_general(w, p, d, dt, w - half + i)
        y[n - half + i] = np.dot(ce, x[n - w:])
    return y


def xcorr(x, y) -> np.ndarray:
    """Korelasi silang penuh r[l] = sum_n x[n+l] y[n], lag -(M-1)..(N-1)."""
    return convolve(_as1d(x), _as1d(y)[::-1], "full")


# ---------------------------------------------------------------------------
# Materi 2: Spektral
# ---------------------------------------------------------------------------
def next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def dft(x) -> np.ndarray:
    """DFT langsung X[k] = sum_n x[n] exp(-j 2 pi k n / N) (O(N^2))."""
    x = np.asarray(x)
    x = x.astype(np.complex128) if np.iscomplexobj(x) else _as1d(x).astype(np.complex128)
    N = len(x)
    n = np.arange(N)
    kn = np.outer(n, n) % N  # modulo menjaga akurasi sudut
    W = np.exp(-2j * np.pi * kn / N)
    return W @ x


def _fft_radix2(x: np.ndarray) -> np.ndarray:
    """FFT radix-2 iteratif (decimation-in-time, Cooley-Tukey)."""
    N = len(x)
    if N == 1:
        return x.astype(np.complex128).copy()
    bits = N.bit_length() - 1
    idx = np.arange(N)
    rev = np.zeros(N, dtype=np.int64)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    a = x.astype(np.complex128)[rev]
    size = 2
    while size <= N:
        half = size // 2
        tw = np.exp(-2j * np.pi * np.arange(half) / size)
        a = a.reshape(-1, size)
        even = a[:, :half].copy()
        odd = a[:, half:] * tw
        a[:, :half] = even + odd
        a[:, half:] = even - odd
        a = a.reshape(-1)
        size *= 2
    return a


def _fft_bluestein(x: np.ndarray) -> np.ndarray:
    """DFT panjang sembarang via chirp-z (Bluestein) memakai FFT radix-2."""
    N = len(x)
    n = np.arange(N)
    # n^2 mod 2N untuk akurasi sudut
    chirp = np.exp(-1j * np.pi * ((n * n) % (2 * N)) / N)
    L = next_pow2(2 * N - 1)
    a = np.zeros(L, dtype=np.complex128)
    a[:N] = x * chirp
    b = np.zeros(L, dtype=np.complex128)
    b[:N] = np.conj(chirp)
    b[L - N + 1:] = np.conj(chirp[1:])[::-1]
    A = _fft_radix2(a)
    B = _fft_radix2(b)
    c = _ifft_radix2(A * B)
    return c[:N] * chirp


def _ifft_radix2(X: np.ndarray) -> np.ndarray:
    return np.conj(_fft_radix2(np.conj(X))) / len(X)


def fft(x, nfft: int | None = None) -> np.ndarray:
    """FFT. nfft default = next_pow2(len(x)); sinyal di-zero-pad/dipotong.

    nfft pangkat dua -> radix-2 Cooley-Tukey; selain itu -> Bluestein.
    """
    x = np.asarray(x)
    x = x.astype(np.complex128) if np.iscomplexobj(x) else _as1d(x).astype(np.complex128)
    if nfft is None:
        nfft = next_pow2(len(x))
    if nfft < 1:
        raise ValueError("nfft >= 1")
    buf = np.zeros(nfft, dtype=np.complex128)
    m = min(nfft, len(x))
    buf[:m] = x[:m]
    if _is_pow2(nfft):
        return _fft_radix2(buf)
    return _fft_bluestein(buf)


def ifft(X) -> np.ndarray:
    """IFFT x[n] = (1/N) sum_k X[k] exp(+j 2 pi k n / N)."""
    X = np.asarray(X, dtype=np.complex128)
    N = len(X)
    return np.conj(fft(np.conj(X), N)) / N


def goertzel(x, k: float) -> complex:
    """Satu koefisien DFT X[k] dengan algoritma Goertzel (resonator orde 2)."""
    x = _as1d(x)
    N = len(x)
    w = 2.0 * math.pi * k / N
    c = 2.0 * math.cos(w)
    s1 = s2 = 0.0
    for v in x:
        s0 = v + c * s1 - s2
        s2 = s1
        s1 = s0
    # X[k] = e^{-jw(N-1)} (s1 - e^{-jw} s2)
    re = s1 - math.cos(w) * s2
    im = math.sin(w) * s2
    ph = -w * (N - 1)
    cr, ci = math.cos(ph), math.sin(ph)
    return complex(re * cr - im * ci, re * ci + im * cr)


def window(name: str, N: int, sym: bool = True) -> np.ndarray:
    """Jendela rect/hann/hamming/blackman. sym=False -> periodik (untuk FFT)."""
    if N < 1:
        raise ValueError("N >= 1")
    name = name.lower()
    if name in ("rect", "rectangular", "boxcar"):
        return np.ones(N)
    if N == 1:
        return np.ones(1)
    M = N if sym else N + 1
    n = np.arange(M, dtype=np.float64)
    t = 2.0 * np.pi * n / (M - 1)
    if name in ("hann", "hanning"):
        w = 0.5 - 0.5 * np.cos(t)
    elif name == "hamming":
        w = 0.54 - 0.46 * np.cos(t)
    elif name == "blackman":
        w = 0.42 - 0.5 * np.cos(t) + 0.08 * np.cos(2.0 * t)
    else:
        raise ValueError(f"jendela tidak dikenal: {name}")
    return w[:N].copy()


def _onesided_psd(X: np.ndarray, nfft: int, scale: float) -> np.ndarray:
    P = (np.abs(X[: nfft // 2 + 1]) ** 2) * scale
    if nfft % 2 == 0:
        P[1:-1] *= 2.0
    else:
        P[1:] *= 2.0
    return P


def periodogram(x, fs: float = 1.0, win: str = "rect", nfft: int | None = None,
                detrend: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """PSD satu sisi (density, satuan^2/Hz). Konvensi = scipy.signal.periodogram."""
    x = _as1d(x)
    N = len(x)
    if nfft is None:
        nfft = N
    w = window(win, N, sym=False)
    xd = x - x.mean() if detrend else x
    X = fft(xd * w, nfft)
    scale = 1.0 / (fs * np.sum(w * w))
    f = np.arange(nfft // 2 + 1) * fs / nfft
    return f, _onesided_psd(X, nfft, scale)


def welch(x, fs: float = 1.0, win: str = "hann", nperseg: int = 256,
          noverlap: int | None = None, nfft: int | None = None,
          detrend: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """PSD Welch (rata-rata periodogram termodifikasi). Konvensi = scipy.signal.welch."""
    x = _as1d(x)
    N = len(x)
    if nperseg > N:
        nperseg = N
    if noverlap is None:
        noverlap = nperseg // 2
    if noverlap >= nperseg:
        raise ValueError("noverlap < nperseg")
    if nfft is None:
        nfft = nperseg
    w = window(win, nperseg, sym=False)
    step = nperseg - noverlap
    nseg = (N - noverlap) // step
    scale = 1.0 / (fs * np.sum(w * w))
    acc = np.zeros(nfft // 2 + 1)
    for i in range(nseg):
        seg = x[i * step: i * step + nperseg]
        if detrend:
            seg = seg - seg.mean()
        acc += _onesided_psd(fft(seg * w, nfft), nfft, scale)
    f = np.arange(nfft // 2 + 1) * fs / nfft
    return f, acc / nseg


def stft(x, fs: float = 1.0, win: str = "hann", nperseg: int = 256,
         noverlap: int | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """STFT satu sisi; konvensi scipy.signal.stft (boundary='zeros', padded=True,
    scaling='spectrum'). Mengembalikan (f, t, Z) dengan Z berukuran (nfreq, nseg)."""
    x = _as1d(x)
    if nperseg > len(x):
        nperseg = len(x)
    if noverlap is None:
        noverlap = nperseg // 2
    step = nperseg - noverlap
    half = nperseg // 2
    xp = np.concatenate([np.zeros(half), x, np.zeros(half)])
    nadd = (-(len(xp) - nperseg) % step) % nperseg
    xp = np.concatenate([xp, np.zeros(nadd)])
    nseg = (len(xp) - nperseg) // step + 1
    w = window(win, nperseg, sym=False)
    scale = 1.0 / w.sum()
    nf = nperseg // 2 + 1
    Z = np.zeros((nf, nseg), dtype=np.complex128)
    for i in range(nseg):
        seg = xp[i * step: i * step + nperseg] * w
        Z[:, i] = fft(seg, nperseg)[:nf] * scale
    f = np.arange(nf) * fs / nperseg
    t = (np.arange(nseg) * step + nperseg / 2 - half) / fs
    return f, t, Z


# ---------------------------------------------------------------------------
# Materi 3: Filter digital
# ---------------------------------------------------------------------------
def _sinc(x: np.ndarray) -> np.ndarray:
    out = np.ones_like(x)
    nz = x != 0
    out[nz] = np.sin(np.pi * x[nz]) / (np.pi * x[nz])
    return out


def fir_design(numtaps: int, cutoff, fs: float = 2.0, kind: str = "lowpass",
               win: str = "hamming") -> np.ndarray:
    """FIR fase linear metode jendela (konvensi scipy.signal.firwin, scale=True)."""
    nyq = fs / 2.0
    c = np.atleast_1d(np.asarray(cutoff, dtype=np.float64)) / nyq
    if np.any(c <= 0) or np.any(c >= 1):
        raise ValueError("cutoff harus di (0, fs/2)")
    kind = kind.lower()
    if kind in ("lowpass", "lp"):
        bands = [(0.0, c[0])]
    elif kind in ("highpass", "hp"):
        bands = [(c[0], 1.0)]
    elif kind in ("bandpass", "bp"):
        bands = [(c[0], c[1])]
    elif kind in ("bandstop", "bs"):
        bands = [(0.0, c[0]), (c[1], 1.0)]
    else:
        raise ValueError(f"kind tidak dikenal: {kind}")
    if bands[-1][1] == 1.0 and numtaps % 2 == 0:
        raise ValueError("numtaps harus ganjil untuk filter yang meloloskan Nyquist")
    m = np.arange(numtaps, dtype=np.float64) - (numtaps - 1) / 2.0
    h = np.zeros(numtaps)
    for left, right in bands:
        h += right * _sinc(right * m)
        if left > 0:
            h -= left * _sinc(left * m)
    h *= window(win, numtaps, sym=True)
    left, right = bands[0]
    if left == 0:
        sf = 0.0
    elif right == 1.0:
        sf = 1.0
    else:
        sf = 0.5 * (left + right)
    h /= np.sum(h * np.cos(np.pi * m * sf))
    return h


def _poly(roots) -> np.ndarray:
    c = np.array([1.0 + 0j])
    for r in roots:
        c = np.concatenate([c, [0j]]) - r * np.concatenate([[0j], c])
    return c


def butter(order: int, cutoff, fs: float = 2.0, kind: str = "lowpass"):
    """Butterworth digital (b, a): prototipe analog -> transformasi frekuensi ->
    bilinear dengan prewarping. Konvensi = scipy.signal.butter(..., fs=fs)."""
    if order < 1:
        raise ValueError("order >= 1")
    Wn = np.atleast_1d(np.asarray(cutoff, dtype=np.float64)) * 2.0 / fs
    if np.any(Wn <= 0) or np.any(Wn >= 1):
        raise ValueError("cutoff harus di (0, fs/2)")
    m = np.arange(-order + 1, order, 2)
    p = -np.exp(1j * np.pi * m / (2 * order))
    z = np.array([], dtype=np.complex128)
    k = 1.0
    fs2 = 2.0  # frekuensi cuplik ternormalisasi
    warped = 2 * fs2 * np.tan(np.pi * Wn / fs2)
    kind = kind.lower()
    if kind in ("lowpass", "lp"):
        wo = warped[0]
        degree = len(p) - len(z)
        z, p, k = z * wo, p * wo, k * wo ** degree
    elif kind in ("highpass", "hp"):
        wo = warped[0]
        degree = len(p) - len(z)
        k = k * np.real(np.prod(-z) / np.prod(-p))
        z = np.concatenate([wo / z, np.zeros(degree)])
        p = wo / p
    elif kind in ("bandpass", "bp"):
        bw = warped[1] - warped[0]
        wo = math.sqrt(warped[0] * warped[1])
        degree = len(p) - len(z)
        zl, pl = z * bw / 2, p * bw / 2
        z = np.concatenate([zl + np.sqrt(zl ** 2 - wo ** 2), zl - np.sqrt(zl ** 2 - wo ** 2),
                            np.zeros(degree)])
        p = np.concatenate([pl + np.sqrt(pl ** 2 - wo ** 2), pl - np.sqrt(pl ** 2 - wo ** 2)])
        k = k * bw ** degree
    elif kind in ("bandstop", "bs"):
        bw = warped[1] - warped[0]
        wo = math.sqrt(warped[0] * warped[1])
        degree = len(p) - len(z)
        k = k * np.real(np.prod(-z) / np.prod(-p))
        zh, ph = (bw / 2) / z, (bw / 2) / p
        z = np.concatenate([zh + np.sqrt(zh ** 2 - wo ** 2), zh - np.sqrt(zh ** 2 - wo ** 2),
                            np.full(degree, 1j * wo), np.full(degree, -1j * wo)])
        p = np.concatenate([ph + np.sqrt(ph ** 2 - wo ** 2), ph - np.sqrt(ph ** 2 - wo ** 2)])
    else:
        raise ValueError(f"kind tidak dikenal: {kind}")
    # bilinear z = (2fs + s)/(2fs - s)
    f2 = 2.0 * fs2
    degree = len(p) - len(z)
    k = k * np.real(np.prod(f2 - z) / np.prod(f2 - p))
    zz = np.concatenate([(f2 + z) / (f2 - z), -np.ones(degree)])
    pz = (f2 + p) / (f2 - p)
    b = np.real(k * _poly(zz))
    a = np.real(_poly(pz))
    return b, a


def _normalize_ba(b, a):
    b = _as1d(b)
    a = _as1d(a)
    if a[0] == 0:
        raise ValueError("a[0] tidak boleh nol")
    b = b / a[0]
    a = a / a[0]
    n = max(len(a), len(b))
    b = np.concatenate([b, np.zeros(n - len(b))])
    a = np.concatenate([a, np.zeros(n - len(a))])
    return b, a


def lfilter(b, a, x, zi=None):
    """Filter IIR/FIR bentuk langsung II tertransposisi.

    Mengembalikan y, atau (y, zf) bila zi diberikan.
    """
    b, a = _normalize_ba(b, a)
    x = _as1d(x)
    n = len(b)
    order = n - 1
    bl = b.tolist()
    al = a.tolist()
    if zi is None:
        z = [0.0] * order
    else:
        z = [float(v) for v in np.asarray(zi, dtype=np.float64).ravel()]
        if len(z) != order:
            raise ValueError("panjang zi harus max(len(a),len(b))-1")
    y = np.empty(len(x))
    b0 = bl[0]
    if order == 0:
        y[:] = b0 * x
    else:
        xs = x.tolist()
        out = [0.0] * len(xs)
        for i, xi in enumerate(xs):
            yi = b0 * xi + z[0]
            for j in range(order - 1):
                z[j] = bl[j + 1] * xi + z[j + 1] - al[j + 1] * yi
            z[order - 1] = bl[order] * xi - al[order] * yi
            out[i] = yi
        y[:] = out
    if zi is None:
        return y
    return y, np.array(z)


def lfilter_zi(b, a) -> np.ndarray:
    """Kondisi awal keadaan-tunak untuk respons step (konvensi SciPy)."""
    b, a = _normalize_ba(b, a)
    n = len(a)
    if n == 1:
        return np.zeros(0)
    # I - A^T, A = companion(a)
    M = np.eye(n - 1)
    M[:, 0] += a[1:]
    for i in range(n - 2):
        M[i, i + 1] -= 1.0
    B = b[1:] - a[1:] * b[0]
    return solve_linear(M, B)


def filtfilt(b, a, x, padlen: int | None = None) -> np.ndarray:
    """Filter fase-nol maju-mundur dengan ekstensi simetris ganjil (padtype='odd')."""
    b = _as1d(b)
    a = _as1d(a)
    x = _as1d(x)
    if padlen is None:
        padlen = 3 * max(len(a), len(b))
    if len(x) <= padlen:
        raise ValueError(f"panjang sinyal ({len(x)}) harus > padlen ({padlen})")
    if padlen > 0:
        left = 2 * x[0] - x[padlen:0:-1]
        right = 2 * x[-1] - x[-2:-(padlen + 2):-1]
        ext = np.concatenate([left, x, right])
    else:
        ext = x
    zi = lfilter_zi(b, a)
    y, _ = lfilter(b, a, ext, zi=zi * ext[0])
    y = y[::-1].copy()
    y, _ = lfilter(b, a, y, zi=zi * y[0])
    y = y[::-1]
    if padlen > 0:
        y = y[padlen:-padlen]
    return y.copy()


def freqz(b, a=1.0, n: int = 512, fs: float = 2 * math.pi):
    """Respons frekuensi H(e^{jw}) pada n titik di [0, fs/2) (konvensi SciPy)."""
    b = np.atleast_1d(np.asarray(b, dtype=np.float64))
    a = np.atleast_1d(np.asarray(a, dtype=np.float64))
    w = np.arange(n) * math.pi / n
    zb = np.exp(-1j * np.outer(w, np.arange(len(b))))
    za = np.exp(-1j * np.outer(w, np.arange(len(a))))
    h = (zb @ b) / (za @ a)
    return w * fs / (2 * math.pi), h


def _pad_nearest(x: np.ndarray, r: int) -> np.ndarray:
    return np.concatenate([np.full(r, x[0]), x, np.full(r, x[-1])])


def median_filter(x, k: int) -> np.ndarray:
    """Filter median panjang k (ganjil); tepi direplikasi (mode 'nearest')."""
    x = _as1d(x)
    if k < 1 or k % 2 == 0:
        raise ValueError("k harus ganjil >= 1")
    r = k // 2
    xp = _pad_nearest(x, r)
    win = np.lib.stride_tricks.sliding_window_view(xp, k)
    return np.sort(win, axis=1)[:, r].copy()


def hampel(x, k: int, nsigma: float = 3.0) -> np.ndarray:
    """Filter Hampel: jendela 2k+1 (k tetangga tiap sisi, tepi 'nearest').

    Sampel dengan |x - med| > nsigma * 1.4826 * MAD diganti median lokal.
    """
    x = _as1d(x)
    if k < 1:
        raise ValueError("k >= 1")
    L = 2 * k + 1
    xp = _pad_nearest(x, k)
    win = np.lib.stride_tricks.sliding_window_view(xp, L)
    med = np.sort(win, axis=1)[:, k]
    mad = np.sort(np.abs(win - med[:, None]), axis=1)[:, k]
    thr = nsigma * 1.4826 * mad
    y = x.copy()
    out = np.abs(x - med) > thr
    y[out] = med[out]
    return y


# ---------------------------------------------------------------------------
# Khusus e-nose
# ---------------------------------------------------------------------------
def baseline_correct(x, n_base: int, mode: str = "difference") -> np.ndarray:
    """Koreksi baseline, y0 = rata-rata n_base sampel pertama.

    difference: x - y0 ; relative: (x - y0)/y0 (pers. 1.2 modul) ;
    ratio: x / y0 ; log: ln(x / y0).
    """
    x = _as1d(x)
    nb = max(1, min(int(n_base), len(x)))
    y0 = float(np.mean(x[:nb]))
    mode = mode.lower()
    if mode in ("difference", "diff"):
        return x - y0
    if y0 == 0.0:
        raise ValueError("baseline nol, mode relatif tidak terdefinisi")
    if mode in ("relative", "rel", "fractional"):
        return (x - y0) / y0
    if mode == "ratio":
        return x / y0
    if mode == "log":
        return np.log(x / y0)
    raise ValueError(f"mode tidak dikenal: {mode}")


def response_features(x, dt: float = 1.0) -> Dict[str, float]:
    """Fitur respons sensor dari sinyal (sebaiknya sudah dikoreksi baseline).

    peak            : nilai x pada |x| maksimum (bertanda)
    t_peak          : waktu puncak (indeks*dt)
    steady_state    : rata-rata 10 % sampel terakhir
    area            : integral trapesium
    max_slope/min_slope : turunan beda-maju maksimum/minimum (per satuan waktu)
    rise_time_10_90 : waktu dari 10 % ke 90 % |peak| (sisi naik, sebelum puncak)
    energy          : sum x^2
    spectral_centroid : sum f P / sum P (x tanpa rata-rata, nfft = next_pow2)
    """
    x = _as1d(x)
    n = len(x)
    if n == 0:
        raise ValueError("input kosong")
    ax = np.abs(x)
    ip = int(np.argmax(ax))
    peak = float(x[ip])
    nss = max(1, n // 10)
    steady = float(np.mean(x[n - nss:]))
    area = float(np.sum((x[1:] + x[:-1]) * 0.5) * dt) if n > 1 else 0.0
    if n > 1:
        d = np.diff(x) / dt
        mx, mn = float(d.max()), float(d.min())
    else:
        mx = mn = 0.0
    rise = 0.0
    ap = abs(peak)
    if ap > 0:
        sgn = 1.0 if peak >= 0 else -1.0
        s = sgn * x[: ip + 1]
        i10 = int(np.argmax(s >= 0.1 * ap))
        i90 = int(np.argmax(s >= 0.9 * ap))
        rise = (i90 - i10) * dt
    energy = float(np.sum(x * x))
    xc = x - x.mean()
    nfft = next_pow2(n)
    X = fft(xc, nfft)[: nfft // 2 + 1]
    P = np.abs(X) ** 2
    f = np.arange(nfft // 2 + 1) / (nfft * dt)
    tot = float(P.sum())
    cen = float(np.sum(f * P) / tot) if tot > 0 else 0.0
    return {
        "peak": peak, "t_peak": ip * dt, "steady_state": steady, "area": area,
        "max_slope": mx, "min_slope": mn, "rise_time_10_90": rise,
        "energy": energy, "spectral_centroid": cen,
    }
