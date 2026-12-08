from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import ndimage, signal

from enose_sps import dsp

FILTERS = (
    ('none', 'Tanpa filter'), ('moving_average', 'Moving average'),
    ('gaussian', 'Gaussian'), ('savgol', 'Savitzky–Golay'),
    ('detrend', 'Linear detrending'), ('median', 'Median'), ('hampel', 'Hampel (MAD)'),
    ('trimmed_mean', 'Trimmed mean'), ('fir-lowpass', 'FIR low-pass'),
    ('fir-highpass', 'FIR high-pass'), ('fir-bandpass', 'FIR band-pass'),
    ('butter-lowpass', 'Butterworth low-pass'), ('butter-highpass', 'Butterworth high-pass'),
    ('butter-bandpass', 'Butterworth band-pass'),
)
LTI = {'moving_average', 'gaussian', 'savgol'}
NONLINEAR = {'median', 'hampel', 'trimmed_mean'}
WINDOWS = {'hann': 'hann', 'hamming': 'hamming', 'blackman': 'blackman', 'rectangular': 'boxcar'}


@dataclass
class Cleaned:
    values: np.ndarray
    stats: pd.DataFrame
    invalid: np.ndarray
    spikes: np.ndarray
    regular: bool
    dt: float


def regularity(axis, axis_type):
    gaps = np.diff(axis)
    dt = float(np.median(gaps)) if len(gaps) else np.nan
    increasing = np.isfinite(axis).all() and (gaps > 0).all()
    regular = increasing and len(axis) >= 3 and axis_type != 'timestamp' and np.allclose(gaps, dt, rtol=.001, atol=0)
    return increasing, bool(regular), dt


def _reconstruct(values, axis, max_gap):
    filled = 0
    mask = ~np.isfinite(values)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for start, end in edges.reshape(-1, 2):
        if 0 < start < end < len(values) and end-start <= max_gap:
            values[start:end] = np.interp(axis[start:end], axis[[start-1, end]], values[[start-1, end]])
            filled += end-start
    return filled


def audit_record(record, settings, correct_spikes=True):
    raw = record.raw
    values = raw.copy()
    increasing, regular, dt = regularity(record.axis, record.axis_type)
    if len(raw) < 3 or not increasing:
        raise ValueError('Sumbu rekaman harus naik, hingga, dan memiliki sedikitnya tiga sampel.')
    saturation = np.zeros_like(raw, dtype=bool)
    if record.dataset == 'calibration':
        saturation = raw < -1000
    invalid = ~np.isfinite(raw) | saturation
    spikes = np.zeros_like(invalid)
    values[invalid] = np.nan
    gap_limit = settings['calibration_max_gap'] if record.dataset == 'calibration' else settings['max_gap']
    finite_delta = np.abs(np.diff(values, axis=0))
    rows = []
    for index, name in enumerate(record.channels):
        col = values[:, index]
        long_saturation = record.dataset == 'calibration' and saturation[:, index].mean() > settings['calibration_max_invalid']
        n_gap = 0 if record.axis_type == 'timestamp' or long_saturation else _reconstruct(col, record.axis, gap_limit)
        if long_saturation or not np.isfinite(col).all():
            status = 'excluded'
            col[:] = np.nan
        else:
            adjacent = finite_delta[:, index]
            adjacent = adjacent[np.isfinite(adjacent)]
            typical = np.median(adjacent) if len(adjacent) else 0.0
            mad = np.median(np.abs(adjacent-typical)) if len(adjacent) else 0.0
            noise = max(typical, 1.4826*mad, np.max(abs(col))*1e-8, 1e-12)
            mid = col[1:-1]
            neighbors = .5*(col[:-2]+col[2:])
            opposite = (mid-col[:-2])*(mid-col[2:]) > 0
            isolated = (abs(col[:-2]-col[2:]) <= 3*noise) & opposite
            spikes[1:-1,index] = isolated & (abs(mid-neighbors) > settings['spike_mad_multiplier']*noise)
            if correct_spikes:
                mid[spikes[1:-1,index]] = neighbors[spikes[1:-1,index]]
            status = 'retained_with_warning' if invalid[:,index].any() or spikes[:,index].any() else 'clean'
        n_spikes = int(spikes[:,index].sum())
        repeated = np.diff(raw[:,index])
        rows.append(dict(channel=name, role='lingkungan' if name in record.environment else 'sensor',
                         status=status, n_invalid=int(invalid[:,index].sum()),
                         n_saturation=int(saturation[:,index].sum()), n_spikes=n_spikes,
                         n_corrected=n_gap+(n_spikes if correct_spikes and status != 'excluded' else 0),
                         quasi_constant=bool(status != 'excluded' and np.std(col) <= max(1e-12, np.max(abs(col))*1e-9)),
                         sample_hold_pct=float(np.mean(repeated == 0)*100), dt_median=dt, regular=regular))
    return Cleaned(values, pd.DataFrame(rows), invalid, spikes, regular, dt)


def phase_table(length, baseline_samples, exposure_start, recovery_start):
    if not exposure_start and not recovery_start:
        return pd.DataFrame([('baseline (jendela estimasi)', 0, min(length, baseline_samples)-1)],
                            columns=['Fase', 'Awal', 'Akhir'])
    baseline_start = exposure_start - baseline_samples
    if not 0 <= baseline_start < exposure_start < recovery_start < length:
        raise ValueError('Marker fase harus berurutan dan berada dalam rekaman.')
    phases = [('preparation', 0, baseline_start-1), ('baseline', baseline_start, exposure_start-1),
              ('exposure', exposure_start, recovery_start-1), ('recovery', recovery_start, length-1)]
    return pd.DataFrame([row for row in phases if row[1] <= row[2]], columns=['Fase', 'Awal', 'Akhir'])


def baseline(x, mode, count, offset=0):
    ref = x[offset:offset+count]
    mean = float(ref.mean())
    if mode == 'none':
        return x.copy()
    if mode == 'difference':
        return x-mean
    if mode == 'relative' and abs(mean) > 1e-12:
        return (x-mean)/mean
    if mode == 'zscore' and np.std(ref) > 1e-12:
        return (x-mean)/np.std(ref)
    raise ValueError('Baseline relatif atau Z-score tidak terdefinisi pada baseline ini.')


def _window(length, samples):
    size = min(length, int(samples))
    size -= 1-size%2
    if size < 3:
        raise ValueError('Jendela efektif harus memiliki minimal tiga sampel.')
    return size


def _coefficients(name, length, opts):
    size = _window(length, opts.window)
    if name == 'moving_average':
        return np.full(size, 1/size)
    if name == 'gaussian':
        coeff = signal.windows.gaussian(size, opts.sigma)
        return coeff/coeff.sum()
    if name == 'savgol':
        if opts.polyorder >= size:
            raise ValueError('Orde SG harus lebih kecil daripada jendela.')
        return signal.savgol_coeffs(size, opts.polyorder)
    mode = name.split('-')[1]
    cutoff = [opts.cutoff, opts.cutoff_high] if mode == 'bandpass' else opts.cutoff
    if mode == 'bandpass' and opts.cutoff_high <= opts.cutoff:
        raise ValueError('Cutoff atas harus lebih besar daripada cutoff bawah.')
    if name.startswith('fir-'):
        return signal.firwin(size, cutoff, fs=1, pass_zero=mode, window='hamming')
    return signal.butter(opts.order, cutoff, btype=mode, fs=1, output='sos')


def digital_filter(name, x, axis, regular, opts):
    if not np.isfinite(x).all():
        raise ValueError('Kanal dikeluarkan saat cleaning. Buka Data Quality.')
    if name == 'none':
        return x.copy()
    if name == 'detrend':
        t = axis-axis[0]
        return x-np.polyval(np.polyfit(t,x,1),t)
    size = _window(len(x), opts.window)
    if name == 'median':
        return ndimage.median_filter(x, size, mode='mirror')
    if name == 'hampel':
        return dsp.hampel(x, size, opts.hampel_sigma)
    if name == 'trimmed_mean':
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, size//2, mode='reflect'), size)
        chop = int(.2*size)
        return np.sort(windows, axis=1)[:,chop:size-chop].mean(axis=1)
    if name in LTI:
        return np.convolve(np.pad(x, size//2, mode='reflect'), _coefficients(name, len(x), opts), 'valid')
    if not regular:
        raise ValueError('Filter selektif membutuhkan sumbu seragam dengan Nyquist yang valid.')
    coeff = _coefficients(name, len(x), opts)
    if name.startswith('butter-'):
        if opts.zero_phase:
            return signal.sosfiltfilt(coeff, x, padlen=min(len(x)-1, 3*(2*len(coeff)+1)))
        return signal.sosfilt(coeff, x, zi=signal.sosfilt_zi(coeff)*x[0])[0]
    if opts.zero_phase:
        return signal.filtfilt(coeff, [1.], x, padlen=min(len(x)-1, 3*len(coeff)))
    return signal.lfilter(coeff, [1.], x, zi=signal.lfilter_zi(coeff, [1.])*x[0])[0]


def convolution(x, coeff, mode, boundary):
    if mode in ('full', 'valid') or boundary == 'zero':
        if mode == 'valid' and len(coeff) > len(x):
            raise ValueError('Mode valid memerlukan kernel yang tidak melebihi panjang sinyal.')
        return signal.convolve(x, coeff, mode)
    left = len(coeff)//2
    return signal.convolve(np.pad(x, (left, len(coeff)-1-left), mode=boundary), coeff, 'valid')


def frequency_response(coeff, dt, forward_backward=False):
    freq, h = (signal.sosfreqz(coeff, fs=1/dt) if np.ndim(coeff) == 2
               else signal.freqz(coeff, fs=1/dt))
    magnitude = abs(h)
    phase = np.unwrap(np.angle(h))
    delay = -np.gradient(phase, freq*dt*2*np.pi)
    if forward_backward:
        magnitude = magnitude**2
        phase[:] = 0
        delay[:] = 0
    phase[magnitude < 1e-8] = np.nan
    delay[magnitude < 1e-8] = np.nan
    return pd.DataFrame({'Frekuensi':freq, 'Magnitudo (dB)':20*np.log10(np.maximum(magnitude, 1e-12)),
                         'Fase (rad)':phase, 'Group delay (sampel)':delay})


def compare_filter(name, raw, cleaned, x, axis, regular, opts):
    started = perf_counter()
    y = digital_filter(name, x, axis, regular, opts)
    elapsed = (perf_counter()-started)*1000
    baseline_offset = opts.exposure_start-opts.baseline_n if opts.exposure_start else 0
    auc_x = np.trapezoid(x, axis)
    auc_y = np.trapezoid(y, axis)
    roughness = np.sqrt(np.mean(np.diff(x)**2))
    peak_x, peak_y = int(np.argmax(abs(x))), int(np.argmax(abs(y)))
    metrics = dict(
        rms_raw=np.sqrt(np.nanmean(np.where(np.isfinite(raw),raw,np.nan)**2)),
        rms_filtered=np.sqrt(np.mean(y*y)),
        baseline_std=np.std(cleaned[baseline_offset:baseline_offset+opts.baseline_n]),
        roughness_ratio=np.sqrt(np.mean(np.diff(y)**2))/roughness if roughness > 0 else np.nan,
        residual_rmse=np.sqrt(np.mean((cleaned-y)**2)),
        peak_shift_samples=peak_y-peak_x,
        peak_amplitude_change_pct=100*(abs(y[peak_y])-abs(x[peak_x]))/abs(x[peak_x]) if x[peak_x] else np.nan,
        auc_change_pct=100*(auc_y-auc_x)/abs(auc_x) if abs(auc_x)>1e-12 else np.nan,
        execution_time_ms=elapsed,
    )
    return y, metrics


def recommend(raw, clean, x, axis, regular, candidates, opts):
    rows = []
    for method in candidates:
        try:
            _, metrics = compare_filter(method, raw, clean, x, axis, regular, opts)
        except (ValueError, FloatingPointError):
            continue
        if not np.isfinite([metrics['roughness_ratio'], metrics['peak_amplitude_change_pct'], metrics['auc_change_pct']]).all():
            continue
        cost = .4*metrics['roughness_ratio'] + .3*abs(metrics['peak_amplitude_change_pct'])/100
        cost += .3*abs(metrics['auc_change_pct'])/100
        rows.append(dict(Filter=dict(FILTERS)[method], Skor=cost,
                         Roughness=metrics['roughness_ratio'], Perubahan_puncak=metrics['peak_amplitude_change_pct'],
                         Perubahan_AUC=metrics['auc_change_pct']))
    return pd.DataFrame(sorted(rows, key=lambda item: item['Skor']))


def spectrum(method, x, y, dt, opts):
    n = len(x)
    if method in ('fft', 'dft'):
        nfft = n if method == 'dft' else (opts.nfft or 1 << (n-1).bit_length())
        if nfft < n or nfft > 131072 or (method == 'dft' and n > 2048):
            raise ValueError('DFT manual maksimal 2.048 sampel. NFFT FFT harus  N–131.072.')
        win = signal.get_window(WINDOWS[opts.window_type], n)
        f = np.fft.rfftfreq(nfft, dt)
        outputs = []
        audit = []
        for tag, values in [('Cleaned', x), ('Processed', y)]:
            windowed = values*win
            full = dsp.dft(windowed) if method == 'dft' else np.fft.fft(windowed, nfft)
            a = abs(full[:len(f)]) * (2/win.sum())
            a[0] *= .5
            if nfft%2 == 0:
                a[-1] *= .5
            energy_x, energy_f = np.dot(windowed, windowed), np.sum(abs(full)**2)/nfft
            audit.append({'Sinyal': tag, 'Energi waktu':energy_x, 'Energi spektrum':energy_f,
                          'Galat Parseval':abs(energy_x-energy_f), 'Resolusi rekaman':1/(n*dt),
                          'Jarak bin':1/(nfft*dt)})
            outputs.append(a)
        return f, outputs, pd.DataFrame(audit)
    seg = min(n, opts.segment)
    overlap = min(seg-1, int(seg*opts.overlap))
    nfft = opts.nfft or seg
    if not seg <= nfft <= 131072:
        raise ValueError('NFFT minimal sepanjang segmen.')
    window = WINDOWS[opts.window_type]
    if method == 'welch':
        options = dict(fs=1/dt, window=window, nperseg=seg, noverlap=overlap, nfft=nfft)
        f, a = signal.welch(x, **options)
        _, b = signal.welch(y, **options)
        return f, [a,b], pd.DataFrame([{'Panjang segmen':seg,'Overlap':overlap,
                                      'Resolusi segmen':1/(seg*dt), 'Jarak bin':1/(nfft*dt)}])
    if (nfft//2+1)*(2+n//(seg-overlap)) > 2_000_000:
        raise ValueError('Spektrogram terlalu besar. Kurangi NFFT atau overlap.')
    options = dict(fs=1/dt, window=window, nperseg=seg, noverlap=overlap, nfft=nfft,
                   boundary=None, padded=False)
    f, t, a = signal.stft(x, **options)
    _, _, b = signal.stft(y, **options)
    return f,t,abs(a)**2,abs(b)**2


def feature_values(x, axis, regular, dt, bins):
    peak = int(np.argmax(abs(x)))
    values = {
        'Mean':np.mean(x), 'Std':np.std(x), 'Min':x.min(), 'Max':x.max(), 'Delta':x[-1]-x[0],
        'AUC':np.trapezoid(x,axis), 'Puncak':x[peak], 'Posisi puncak':axis[peak]-axis[0],
        'Maks |turunan|':max(abs(np.gradient(x,axis))),
    }
    if regular:
        f, p = signal.periodogram(x, fs=1/dt, window='hann')
        total = p.sum()
        values.update({'Frekuensi dominan':f[np.argmax(p)] if total > 0 else 0.0,
                       'Daya pita bawah (0–0,25 Nyquist)':p[f<=.25*f[-1]].sum()*(f[1]-f[0]),
                       'Spectral centroid':np.dot(p,f)/total if total > 0 else 0.0})
        values.update({f'|DFT {i}|':v for i,v in enumerate(abs(np.fft.rfft(x)[:bins])/len(x))})
    return values
