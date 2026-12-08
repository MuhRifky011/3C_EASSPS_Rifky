from __future__ import annotations

import os
import sys
import tomllib
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent
if not getattr(sys, 'frozen', False):
    sys.path.insert(0, str(SOURCE.parent/'python'))
import datasets_backend as loaders

DIRECT = frozenset({
    'explorer', 'quality', 'operations', 'convolution', 'filter', 'frequency',
    'specific', 'validation',
})
BATCH = frozenset({'features', 'pca', 'drift', 'models'})
FILTER_SELECTION = {'lowpass', 'highpass', 'bandpass', 'stopband'}
LABEL_MISSING = {'', 'unknown', 'unlabeled', 'MISSING_LABEL', 'continuous_47cycles'}


@dataclass(frozen=True)
class Dataset:
    id: str
    name: str
    axis: str
    description: str
    capabilities: frozenset[str]
    outcome: tuple[str, ...] = ()
    external: bool = False


COMMON = DIRECT | {'features', 'pca'}
DATASETS = {
    item.id: item for item in (
        Dataset('beef', 'Beef Cuts Spoilage', 'Detik (Ts = 60 s)',
                '11 sensor MQ. Regresi TVC memisahkan sheet pada data latih dan uji.',
                COMMON | {'models'}, ('lda', 'knn', 'ridge')),
        Dataset('pork', 'Pork Adulteration', 'Detik atau indeks sampel',
                'Kode S000–S100 dipertahankan. Interpretasi label modul dan dokumentasi dataset berbeda. '
                'Berkas selain 60 baris memakai indeks karena intervalnya belum terverifikasi.',
                COMMON | {'models'}, ('lda', 'knn')),
        Dataset('nh3h2', 'NH₃/H₂ Mixture', 'Indeks sampel',
                'Waktu fisik belum terverifikasi. Cutoff dan frekuensi dinyatakan dalam siklus per sampel.',
                COMMON | {'models'}, ('ridge',)),
        Dataset('explosives', 'Mixed Explosives', 'Detik',
                'Mode akademik terbatas. Hanya DSP generik pada gelombang.',
                frozenset({'explorer', 'quality', 'convolution', 'filter', 'frequency', 'specific'})),
        Dataset('polymer', 'Polymer Vapor IDA Arrays', 'Detik (Ts = 30 s)',
                'Raw Data memuat 8 array × 7 kanal. Fitur diambil per siklus lengkap.',
                COMMON),
        Dataset('staircase', 'Staircase Thermal Modulation', 'Tegangan heater (V)',
                '15 langkah 2,6–5,4 V. Turunan per volt dan FFT siklus/V tersedia. STFT waktu dinonaktifkan.',
                COMMON | {'models'}, ('lda', 'knn')),
        Dataset('calibration', 'Calibration Chemicals', 'Detik (Ts = 1 s)',
                'Dua batch. Kode saturasi diaudit sebelum filter. Drift memakai grup kalibrasi dan uji terpisah.',
                COMMON | {'drift', 'models'}, ('lda', 'knn', 'ridge')),
        Dataset('fruit', 'Fruits & Vegetables', 'Timestamp asinkron',
                'Sesi per sensor tetap terpisah. Fitur MOS dan NIR hanya digabung saat identitas dan label cocok.',
                COMMON - {'frequency', 'validation'} | {'models'}, ('lda', 'knn')),
    )
}


def configuration():
    installed = Path(sys.executable).parent if getattr(sys, 'frozen', False) else SOURCE
    override = os.environ.get('ENOSE_LAB_SETTINGS')
    path = Path(override).resolve() if override else installed/'config.toml'
    with path.open('rb') as stream:
        settings = tomllib.load(stream)
    files = {key: (path.parent/value).resolve() for key, value in settings['files'].items()}
    files.setdefault('imports', (path.parent/'external_data').resolve())
    for key in files:
        env = os.environ.get(f'ENOSE_LAB_{key.upper()}')
        if env:
            files[key] = Path(env).resolve()
    development_dist = SOURCE.parent/'dist'
    if not override and not getattr(sys, 'frozen', False):
        if not os.environ.get('ENOSE_LAB_DATASET_ZIP') and not files['dataset_zip'].is_file():
            files['dataset_zip'] = development_dist/'Datasets.zip'
    return files, settings['cleaning']


def require(dataset, page, method='', filters=(), *, item=None):
    item = item or DATASETS.get(dataset)
    if item is None or item.id != dataset:
        raise ValueError('Pilih dataset yang tersedia.')
    if page not in item.capabilities:
        raise ValueError(f'{page} tidak tersedia untuk {item.name}.')
    if page == 'models' and method not in item.outcome:
        raise ValueError('Model ini tidak tersedia untuk dataset yang dipilih.')
    if dataset == 'staircase' and page == 'frequency' and method == 'stft':
        raise ValueError('STFT waktu memerlukan sumbu waktu. Staircase memakai tegangan.')
    if dataset == 'fruit' and any(name.startswith(('fir-', 'butter-')) for name in filters):
        raise ValueError('Aliran Fruit asinkron. Pilih smoothing lokal atau analisis fitur per objek.')
    if dataset == 'explosives':
        if page == 'frequency' and method not in ('fft', 'dft'):
            raise ValueError('Mode akademik mengizinkan DFT dan FFT generik.')
        if page == 'filter' and any(name not in ('none', 'moving_average', 'gaussian', 'savgol', 'median', 'hampel', 'trimmed_mean') for name in filters):
            raise ValueError('Mode akademik mengizinkan penghalusan generik.')
    return item


@dataclass(frozen=True)
class RecordingV2:
    dataset: str
    name: str
    axis: np.ndarray
    raw: np.ndarray
    channels: tuple[str, ...]
    gas: tuple[str, ...]
    environment: dict[str, str]
    axis_type: str
    unit: str
    label: str
    meta: dict

    @property
    def frequency_unit(self):
        return {'s': 'Hz', 'V': 'cycles/V', 'sampel': 'cycles/sample'}.get(self.unit, 'cycles/satuan sumbu')

    @classmethod
    def from_recording(cls, rec):
        meta = dict(rec.meta)
        axis = np.array(rec.time, dtype=float, copy=True)
        if rec.dataset == 'pork' and len(axis) != 60:
            axis = np.arange(len(axis), dtype=float)
            meta['axis'] = 'stored_sample_index'
        axis_type, unit = {
            'time_s': ('time', 's'),
            'heater_voltage_V': ('heater_voltage', 'V'),
            'irregular_time_s': ('timestamp', 's'),
        }.get(meta['axis'], ('sample_index', 'sampel'))
        channels = tuple(rec.channels)
        env = {channel: channel for channel in channels if channel in ('Temp', 'RH') or channel.startswith('Env')}
        gas = tuple(channel for channel in channels if channel not in env)
        label = rec.label
        name = rec.name
        if rec.dataset == 'explosives':
            name = f'Rekaman {meta["sample_idx"]+1:03d}'
            label = ''
            meta = {'axis': meta['axis']}
        return cls(rec.dataset, name, axis, np.array(rec.data, dtype=float, copy=True),
                   channels, gas, env, axis_type, unit, label, meta)


class Repository:
    def __init__(self, files):
        from external_data import ExternalLibrary

        self.files = files
        self.external = ExternalLibrary(files['imports'])

    def dataset(self, key):
        return DATASETS[key] if key in DATASETS else self.external.dataset(key)

    @lru_cache(maxsize=3)
    def recordings(self, dataset):
        if dataset not in DATASETS:
            return self.external.recordings(dataset)
        root = self.files['data_root']
        loaders.ensure_raw(self.files['dataset_zip'], root, [dataset])
        if dataset == 'calibration':
            records = loaders.loaders.load_calibration(root, include_env=True)
        elif dataset == 'pork':
            records = loaders.loaders.load_pork(root, include_env=True)
        else:
            records = loaders.load_records(dataset, root)
        result = tuple(map(RecordingV2.from_recording, records))
        if not result:
            raise ValueError('Dataset tidak memiliki rekaman yang dapat dibuka.')
        return result

    def inventory(self):
        root = self.files['data_root']
        available = set()
        if self.files['dataset_zip'].is_file():
            with zipfile.ZipFile(self.files['dataset_zip']) as archive:
                available = {name.split('/')[1] for name in archive.namelist()
                             if name.startswith('Datasets/') and name.count('/') >= 2}
        built_in = [
            dict(id=item.id, name=item.name, axis=item.axis, description=item.description,
                 capabilities=sorted(item.capabilities), outcome=list(item.outcome),
                 available=(root/loaders.FOLDERS[item.id]).is_dir() or loaders.FOLDERS[item.id] in available,
                 external=False)
            for item in DATASETS.values()
        ]
        external = [
            dict(id=item.id, name=item.name, axis=item.axis, description=item.description,
                 capabilities=sorted(item.capabilities), outcome=list(item.outcome),
                 available=True, external=True)
            for item in self.external.items()
        ]
        return built_in + external

    def select(self, dataset, index):
        records = self.recordings(dataset)
        if not 0 <= index < len(records):
            raise ValueError('Rekaman tidak tersedia.')
        return records[index]
