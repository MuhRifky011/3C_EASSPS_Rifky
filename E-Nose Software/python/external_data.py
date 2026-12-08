from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from registry import DIRECT, Dataset, RecordingV2


SUFFIXES = {'.csv', '.xlsx'}
IMPORT_ID = re.compile(r'ext-[0-9a-f]{20}$')
AXIS_FIELDS = {
    'second': ('time_s', 'time_sec', 'time_seconds', 'waktu_s', 'seconds', 'detik', 'elapsed_s'),
    'minute': ('time_min', 'minute', 'minutes', 'menit', 'waktu_menit'),
    'voltage': ('heater_voltage_v', 'heater_voltage', 'voltage_v', 'voltage', 'tegangan_v', 'tegangan'),
    'datetime': ('timestamp', 'datetime', 'date_time', 'created_at'),
    'sample': ('sample_index', 'sample', 'index', 'sampel', 'indeks'),
    'other': ('axis_value', 'time', 'waktu', 'axis', 'sumbu'),
}
ENVIRONMENT = {'temp', 'temperature', 'suhu', 'rh', 'humidity', 'kelembapan'}
METADATA = {'id','sample_id','object_id','label','class','target','group','batch','recording','rekaman'}


def _key(value):
    return re.sub(r'[^\w]+', '_', str(value).strip().casefold()).strip('_')


def _csv(path):
    for encoding in ('utf-8-sig', 'cp1252'):
        try:
            with path.open(encoding=encoding, newline='') as stream:
                header = ''
                skip = 0
                for line in stream:
                    if line.lstrip().startswith('#'):
                        header += ';' + line.lstrip().removeprefix('#').strip()
                    elif line.strip():
                        sample = line + stream.read(16384)
                        break
                    skip += 1
                else:
                    raise ValueError('CSV belum berisi tabel.')
            metadata = dict((part.split('=', 1)[0].strip().lower(), part.split('=', 1)[1].strip())
                            for part in header.split(';') if '=' in part)
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=',;\t').delimiter
            except csv.Error:
                delimiter = ','
            decimal = ',' if delimiter == ';' and re.search(r'\d,\d', sample) else '.'
            yield path.stem, pd.read_csv(path, sep=delimiter, decimal=decimal, skiprows=skip,
                                         encoding=encoding, low_memory=False), metadata
            return
        except UnicodeDecodeError:
            continue
    raise ValueError('Simpan CSV sebagai UTF-8 sebelum diimpor.')


def _sheets(path):
    if path.suffix == '.csv':
        yield from _csv(path)
        return
    with pd.ExcelFile(path, engine='openpyxl') as workbook:
        for name in workbook.sheet_names:
            yield name, pd.read_excel(workbook, sheet_name=name), {}


def _axis(frame, keys, metadata):
    candidate = next(((kind, keys[key]) for kind, names in AXIS_FIELDS.items()
                      for key in names if key in keys), ('sample', None))
    kind, column = candidate
    rate = metadata.get('fs')
    if column is None:
        axis = np.arange(len(frame), dtype=float)
        if rate:
            fs = float(rate)
            if not np.isfinite(fs) or fs <= 0:
                raise ValueError('Sampling rate fs pada header harus positif dan hingga.')
            return axis/fs, 'time', 's', None
        return axis, 'sample_index', 'sampel', None

    values = frame[column]
    axis = pd.to_numeric(values, errors='coerce').to_numpy(float)
    has_dates = pd.api.types.is_datetime64_any_dtype(values)
    if kind == 'datetime' or (kind == 'other' and (has_dates or not np.isfinite(axis).all())):
        is_numeric = np.isfinite(axis).all() and not pd.api.types.is_datetime64_any_dtype(values)
        if kind == 'datetime' and is_numeric:
            raise ValueError('Untuk timestamp berupa angka, beri nama time_s atau time_min sesuai satuannya.')
        times = pd.to_timedelta(values.astype(str), errors='coerce')
        if times.notna().all():
            delta = (times-times.iloc[0]).dt.total_seconds().to_numpy(float)
        else:
            dates = pd.to_datetime(values, errors='coerce', utc=True, format='mixed')
            if dates.isna().any():
                raise ValueError(f'Periksa nilai tanggal atau waktu pada kolom {column}.')
            delta = (dates-dates.iloc[0]).dt.total_seconds().to_numpy(float)
        spacing = np.diff(delta)
        regular = (spacing > 0).all() and np.allclose(spacing, np.median(spacing), rtol=.001, atol=0)
        return delta, 'time' if regular else 'timestamp', 's', column

    types = {
        'second': ('time', 's'), 'minute': ('time', 's'), 'voltage': ('heater_voltage', 'V'),
        'sample': ('sample_index', 'sampel'), 'other': ('axis_value', 'satuan sumbu'),
    }
    if kind == 'other':
        declared = metadata.get('axis', metadata.get('unit', '')).casefold()
        if declared in ('time_s', 's') or (not declared and rate):
            kind = 'second'
        elif declared in ('heater_voltage_v', 'v'):
            kind = 'voltage'
        elif declared in ('stored_sample_index', 'sample_index', 'sampel'):
            kind = 'sample'
    if kind == 'minute':
        axis *= 60
    axis_type, unit = types[kind]
    return axis, axis_type, unit, column


def _record(dataset, name, frame, meta):
    frame = frame.dropna(how='all').reset_index(drop=True)
    if len(frame) < 3:
        raise ValueError('Diperlukan sedikitnya tiga baris data.')
    keys = {_key(col): col for col in frame.columns}
    axis, axis_type, unit, axis_column = _axis(frame, keys, meta)
    if not np.isfinite(axis).all() or not (np.diff(axis)>0).all():
        raise ValueError('Sumbu harus berisi angka atau waktu yang valid dan naik utuh.')
    columns = {}
    missing_codes = {'', 'na', 'n/a', 'nan', '-', 'inf'}
    for col in frame.columns:
        if col == axis_column or _key(col) in METADATA or str(col).startswith('Unnamed:'):
            continue
        numeric = pd.to_numeric(frame[col], errors='coerce').to_numpy(float)
        as_text = frame[col].fillna('').astype(str).str.strip().str.lower()
        recognized = np.isfinite(numeric) | as_text.isin(missing_codes).to_numpy()
        if np.isfinite(numeric).sum() >= 3 and recognized.mean() >= .5:
            columns[str(col)] = numeric
    if not columns:
        raise ValueError('Tidak ada kanal numerik dengan sedikitnya tiga nilai yang dapat dibaca.')
    channels = tuple(columns)
    env = {name: name for name in channels if _key(name) in ENVIRONMENT or _key(name).startswith(('temp_', 'rh_'))}
    label = meta.get('label', '')
    if 'label' in keys:
        labels = frame[keys['label']].dropna().unique()
        label = str(labels[0]) if len(labels) == 1 else ''
    details = {**meta, 'recording': name}
    return RecordingV2(dataset, name, axis, np.column_stack(tuple(columns.values())), channels,
                       tuple(ch for ch in channels if ch not in env), env, axis_type, unit, label, details)


def _read(dataset, path, source):
    records, issues = [], []
    for sheet, frame, metadata in _sheets(path):
        name = Path(source).stem if path.suffix == '.csv' else sheet
        grouping = next((col for col in frame if _key(col) in ('recording', 'rekaman')), None)
        groups = frame.groupby(grouping, sort=False, dropna=False) if grouping is not None else [(None, frame)]
        for group, data in groups:
            display = name if group is None else f'{name} / {group}'
            try:
                if group is not None and pd.isna(group):
                    raise ValueError('Kolom rekaman belum diisi.')
                records.append(_record(dataset, display, data, {**metadata, 'source':source}))
            except ValueError as exc:
                issues.append(f'{display}: {exc}')
    if not records:
        raise ValueError(issues[0] if issues else 'Tidak ada tabel numerik yang dapat diimpor.')
    return tuple(records), issues


class ExternalLibrary:
    def __init__(self, folder):
        self.folder = folder

    def metadata(self, key):
        if not IMPORT_ID.fullmatch(key):
            raise ValueError('ID dataset eksternal tidak dikenal.')
        directory = self.folder/key
        folder = directory.resolve()
        if folder.parent != self.folder.resolve():
            raise ValueError('Folder dataset eksternal berada di luar pustaka.')
        info = json.loads((folder/'dataset.json').read_text(encoding='utf-8'))
        if info['id'] != key or info['suffix'] not in SUFFIXES:
            raise ValueError('Metadata dataset eksternal tidak valid.')
        return folder, info

    def _dataset(self, info):
        capabilities = DIRECT | {'features'}
        if info['n_records'] >= 2:
            capabilities |= {'pca'}
        return Dataset(info['id'], info['name'], ', '.join(info['axis_labels']),
                       f'{info["source"]} · {info["n_records"]} rekaman eksternal',
                       capabilities, external=True)

    def items(self):
        result = []
        for folder in sorted(self.folder.glob('ext-*')):
            try:
                _, info = self.metadata(folder.name)
                result.append(self._dataset(info))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(result, key=lambda item: (item.name.casefold(), item.id))

    def dataset(self, key):
        _, info = self.metadata(key)
        return self._dataset(info)

    def recordings(self, key):
        folder, info = self.metadata(key)
        records, _ = _read(key, folder/f'source{info["suffix"]}', info['source'])
        return records

    def install(self, source):
        if source.suffix.lower() not in SUFFIXES or not source.is_file():
            raise ValueError('Pilih berkas CSV atau XLSX yang masih tersedia.')
        with source.open('rb') as stream:
            return self._install_stream(source.name, stream)

    def install_archive(self, archive):
        imported, issues = [], []
        for member in archive.infolist():
            path = PurePosixPath(member.filename.replace('\\', '/'))
            if (member.is_dir() or '__MACOSX' in path.parts or path.name.startswith('._')
                    or path.suffix.lower() not in SUFFIXES):
                continue
            try:
                with archive.open(member) as stream:
                    imported.append(self._install_stream(path.name, stream))
            except Exception as exc:
                issues.append(f'{path.name}: {str(exc) or "Berkas tidak dapat dibaca."}')
        if not imported and not issues:
            issues.append('ZIP tidak berisi berkas CSV atau XLSX.')
        return imported, issues

    def _install_stream(self, name, stream):
        suffix = PurePosixPath(name).suffix.lower()
        self.folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.folder, prefix='.import-') as temp:
            staged = Path(temp)/'dataset'
            staged.mkdir()
            copy = staged/f'source{suffix}'
            with copy.open('wb') as output:
                shutil.copyfileobj(stream, output)
            with copy.open('rb') as saved:
                digest = hashlib.file_digest(saved, 'sha256').hexdigest()
            key = f'ext-{digest[:20]}'
            target = self.folder/key
            if not target.is_dir():
                records, issues = _read(key, copy, name)
                info = {'id':key, 'digest':digest, 'suffix':suffix, 'source':name,
                        'name':PurePosixPath(name).stem, 'n_records':len(records),
                        'axis_labels':sorted({rec.unit for rec in records}), 'warnings':issues}
                (staged/'dataset.json').write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                                   encoding='utf-8')
                try:
                    staged.rename(target)
                    return info, False
                except OSError:
                    if not target.is_dir():
                        raise
            _, info = self.metadata(key)
            if info['digest'] != digest or info['suffix'] != suffix:
                raise ValueError('Salinan dataset memiliki identitas yang bertabrakan.')
            return info, True
