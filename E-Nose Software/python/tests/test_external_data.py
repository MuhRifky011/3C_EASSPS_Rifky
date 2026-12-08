import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets_backend import FOLDERS, ensure_raw
from engine import Engine, Options
from external_data import ExternalLibrary
from registry import Repository


def test_csv_import_is_persistent_and_deduplicated(tmp_path):
    src = tmp_path/'Sinyal üji.CSV'
    original = '# label=Coba\ntime_s;MQ2;temp;object_id\n0;2,1;27;a\n0,5;2,2;27;a\n1,0;2,4;28;a\n1,5;2,5;28;a\n'
    src.write_text(original, encoding='utf-8-sig')
    library = ExternalLibrary(tmp_path/'saved')
    entry, duplicate = library.install(src)
    assert not duplicate
    assert library.install(src) == (entry, True)
    assert src.read_text(encoding='utf-8-sig') == original
    saved = ExternalLibrary(tmp_path/'saved')
    (rec,) = saved.recordings(entry['id'])
    assert saved.dataset(entry['id']).external
    assert rec.channels == ('MQ2', 'temp') and rec.gas == ('MQ2',)
    assert np.allclose(rec.raw[:,0], [2.1,2.2,2.4,2.5])
    assert np.allclose(rec.axis, np.arange(4)*.5) and rec.unit == 's'
    assert rec.label == 'Coba'


def test_workbook_import_reports_bad_sheet_and_opens_multiple_recordings(tmp_path):
    src = tmp_path/'Pembacaan.xlsx'
    with pd.ExcelWriter(src, engine='openpyxl') as file:
        for sheet in ('Run 1', 'Run 2'):
            pd.DataFrame({'time_s':[0.,1.,2.,3.], 'MQ2':[1.,2.,3.,4.]}).to_excel(file,sheet_name=sheet,index=False)
        pd.DataFrame({'Komentar':['a','b','c']}).to_excel(file,sheet_name='Info',index=False)
    library = ExternalLibrary(tmp_path/'saved')
    entry, _ = library.install(src)
    assert entry['n_records'] == 2 and entry['warnings'][0].startswith('Info:')
    assert 'pca' in library.dataset(entry['id']).capabilities
    assert [rec.name for rec in library.recordings(entry['id'])] == ['Run 1','Run 2']


def test_csv_records_without_clock_and_invalid_axis(tmp_path):
    src = tmp_path/'sim.csv'
    src.write_text('recording,MQ2\nA,1\nA,2\nA,3\nB,7\nB,8\nB,9\n', encoding='utf-8')
    library = ExternalLibrary(tmp_path/'saved')
    entry, _ = library.install(src)
    first, second = library.recordings(entry['id'])
    assert np.array_equal(first.axis, second.axis) and first.unit == 'sampel'
    assert {first.name, second.name} == {'sim / A','sim / B'}
    broken = tmp_path/'unsorted.csv'
    broken.write_text('time_s,MQ2\n0,1\n3,2\n2,3\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Sumbu'):
        library.install(broken)
    assert len(library.items()) == 1


def test_zip_import_keeps_valid_nested_tables_and_deduplicates(tmp_path):
    workbook = tmp_path/'Sinyal.xlsx'
    pd.DataFrame({'time_s':[0.,1.,2.], 'MQ2':[4.,5.,6.]}).to_excel(
        workbook, sheet_name='Sensor', engine='openpyxl', index=False)
    bundle = tmp_path/'Pengukuran.ZIP'
    with ZipFile(bundle, 'w') as archive:
        archive.writestr('run-A/Percobaan.CSV', 'MQ2\n1\n2\n3\n')
        archive.write(workbook, 'run-B/Sinyal.xlsx')
        archive.writestr('run-B/rusak.csv', 'MQ2\n1\n')
        archive.writestr('README.txt', 'Catatan pengukuran')
    library = ExternalLibrary(tmp_path/'saved')
    with ZipFile(bundle) as archive:
        entries, issues = library.install_archive(archive)
        duplicates, _ = library.install_archive(archive)
    assert [(entry['name'], duplicate) for entry, duplicate in entries] == [
        ('Percobaan', False), ('Sinyal', False)]
    assert len(issues) == 1 and issues[0].startswith('rusak.csv:')
    assert all(duplicate for _, duplicate in duplicates)
    assert library.install(workbook) == (entries[1][0], True)
    saved = ExternalLibrary(tmp_path/'saved')
    assert [saved.recordings(entry['id'])[0].name for entry, _ in entries] == [
        'Percobaan', 'Sensor']


def test_full_module_zip_persists_and_extracts_selected_dataset(tmp_path):
    source = tmp_path/'Paket Modul.zip'
    with ZipFile(source, 'w') as archive:
        for folder in FOLDERS.values():
            archive.writestr(f'Datasets/{folder}/raw/signals.csv', 'MQ2\n1\n2\n3\n')
    files = dict(imports=tmp_path/'library', data_root=tmp_path/'raw_data', dataset_zip=tmp_path/'missing.zip')
    repo = Repository(files)
    with ZipFile(source) as archive:
        assert repo.install_module_archive(source, archive) == len(FOLDERS)
        assert repo.install_module_archive(source, archive) == len(FOLDERS)
    source.unlink()

    repo = Repository(files)
    assert all(item['available'] for item in repo.inventory())
    assert not files['data_root'].exists()
    ensure_raw(repo.module_zip(), files['data_root'], ['nh3h2'])
    assert (files['data_root']/FOLDERS['nh3h2']/'raw'/'signals.csv').is_file()
    assert not (files['data_root']/FOLDERS['beef']).exists()


def test_external_dataset_enters_normal_engine_flow(tmp_path, monkeypatch):
    src = tmp_path/'osilasi.csv'
    times = np.arange(64)*.5
    pd.DataFrame({'time_s':times,'MQ2':np.sin(times/3)+2.}).to_csv(src,index=False)
    monkeypatch.setenv('ENOSE_LAB_IMPORTS', str(tmp_path/'imports'))
    engine = Engine()
    entry, _ = engine.repo.external.install(src)
    name = entry['id']
    assert engine.describe(name,0)['channels'] == ['MQ2']
    assert len(engine.repo.inventory()) == 9
    opts = Options.read(dict(dataset=name,page='filter'),engine.repo.dataset(name))
    result = engine.execute(opts,lambda _: None)
    assert len(result.tables['Processed']) == 64
    assert len(result.tables['Rekomendasi']) >= 5
    opts = Options.read(dict(dataset=name,page='frequency',method='fft'),engine.repo.dataset(name))
    assert engine.execute(opts,lambda _: None).tables['Spektrum'].columns[0] == 'Hz'


def test_import_protocol_partial_success(tmp_path):
    good = tmp_path/'valid.csv'
    good.write_text('MQ2\n1\n2\n3\n4\n', encoding='utf-8')
    bad = tmp_path/'missing.xlsx'
    messages = [{'action':'import','request_id':1,'dataset_generation':3,'paths':[str(bad),str(good)]}]
    process = subprocess.run(
        [sys.executable,str(Path(__file__).resolve().parents[1]/'worker.py')],
        input=''.join(json.dumps(message)+'\n' for message in messages),
        env={**os.environ, 'ENOSE_LAB_IMPORTS':str(tmp_path/'library')},
        capture_output=True, encoding='utf-8', timeout=40, check=True)
    events = [json.loads(line) for line in process.stdout.splitlines()]
    assert events[0]['event'] == 'ready'
    assert events[-1]['event'] == 'import' and events[-1]['dataset_generation'] == 3
    imported=events[-1]['value']
    assert imported['imported'][0]['name'] == 'valid' and len(imported['warnings']) == 1
    assert imported['datasets'][-1]['external']
