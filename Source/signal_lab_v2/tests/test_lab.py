import io
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy import signal

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine import Engine, Options
from models import _fruit_fusion, calibrate_drift, group_cv
from registry import DATASETS, RecordingV2, require
from signals import audit_record, convolution, digital_filter, spectrum
from worker import export_result, pack_result

SETTINGS = {'calibration_max_gap':10,'max_gap':3,'calibration_max_invalid':.01,'spike_mad_multiplier':10}


def record(dataset='calibration', samples=240):
    x=np.arange(samples,dtype=float)
    y=3+np.sin(x/9)
    return RecordingV2(dataset,'test',x,y[:,None],('S1',),('S1',),{},'time','s','sample',{})


def test_cleaning_keeps_raw_and_reports_corrected_points():
    rec=record()
    rec.raw[10,0]=-5000
    rec.raw[40,0]=np.nan
    rec.raw[80,0]=200
    clean=audit_record(rec,SETTINGS)
    assert np.isfinite(clean.values).all()
    assert rec.raw[10,0]==-5000 and np.isnan(rec.raw[40,0]) and rec.raw[80,0]==200
    stats=clean.stats.iloc[0]
    assert stats.n_invalid==2 and stats.n_spikes==1 and stats.n_corrected==3
    rec.raw[100:120,0]=-5000
    assert audit_record(rec,SETTINGS).stats.iloc[0].status=='excluded'


@pytest.mark.parametrize('mode',['same','full','valid'])
def test_convolution_matches_numpy(mode):
    x=record().raw[:,0]
    h=np.array([1.,.5,.25])
    assert np.allclose(convolution(x,h,mode,'zero'),np.convolve(x,h,mode))


@pytest.mark.parametrize('method',['dft','fft'])
def test_fft_amplitude_and_parseval(method):
    n=64
    x=np.sin(2*np.pi*8*np.arange(n)/n)
    opts=Options(window_type='rectangular',nfft=128)
    f,(raw,after),checks=spectrum(method,x,x,1,opts)
    assert f[raw.argmax()]==pytest.approx(8/n)
    assert raw.max()==pytest.approx(1,abs=1e-12)
    assert np.allclose(raw,after)
    assert checks['Galat Parseval'].max()<1e-10
    if method=='fft':
        assert checks['Jarak bin'].iloc[0]<checks['Resolusi rekaman'].iloc[0]


@pytest.mark.parametrize('mode',['lowpass','highpass','bandpass'])
@pytest.mark.parametrize('zero_phase',[False,True])
def test_butterworth_sos(mode,zero_phase):
    rec=record()
    opts=Options(zero_phase=zero_phase)
    x=rec.raw[:,0]
    cutoff=[opts.cutoff,opts.cutoff_high] if mode=='bandpass' else opts.cutoff
    sos=signal.butter(4,cutoff,btype=mode,fs=1,output='sos')
    truth=(signal.sosfiltfilt(sos,x) if zero_phase else signal.sosfilt(sos,x,zi=signal.sosfilt_zi(sos)*x[0])[0])
    assert np.allclose(digital_filter(f'butter-{mode}',x,rec.axis,True,opts),truth)


@pytest.mark.parametrize(('dataset','page','method'),[
    ('staircase','frequency','stft'),('fruit','frequency','fft'),('fruit','frequency','stft'),
    ('polymer','models','ridge'),('explosives','models','lda'),('explosives','pca',''),
    ('explosives','drift',''),('explosives','frequency','welch'),
])
def test_capability_guard(dataset,page,method):
    with pytest.raises(ValueError):
        require(dataset,page,method)


def test_fruit_feature_fusion_uses_identity_and_label():
    data=pd.DataFrame([
        ('apple/A','fresh','as7263',8.),('apple/A','fresh','mq4',1.),
        ('apple/B','fresh','as7263',2.),('apple/B','spoiled','mq4',5.),
        ('pear/A','fresh','mq4',10.),
    ],columns=['Grup','Label','Sensor','Signal / Mean'])
    joined=_fruit_fusion(data,['Signal / Mean'])
    assert joined.Grup.tolist()==['apple/A']
    assert joined['as7263 / Signal / Mean'].tolist()==[8.]
    assert joined['mq4 / Signal / Mean'].tolist()==[1.]


def test_group_cv_keeps_all_rows_of_group_in_same_fold():
    rows=[{'Rekaman':f'r{i}_{j}','Grup':f'g{i}','Label':str(j%2),
           'x':2*(j%2)+i/100,'y':i+j/10,'Target TVC':i+j} for i in range(12) for j in range(6)]
    dataset=pd.DataFrame(rows)
    for method in ('lda','knn','ridge'):
        predictions,metrics,_=group_cv(dataset,['x','y'],method,Options(folds=4))
        assert len(predictions)==len(dataset)
        assert predictions.groupby('Grup').Lipatan.nunique().max()==1
        assert any(name.startswith('Permutasi') for name in metrics)


def test_drift_correction_uses_distinct_calibration_groups():
    rows=[{'Batch':f'b{b}','Label':str(label),'Grup':f'{label}/10/{group}',
           'Rekaman':f'{b}-{label}-{group}','x':10*label+group*.1+b*3,
           'y':5*label+group*.2+b*2} for b in (1,2) for label in (0,1) for group in range(8)]
    before,after,rank,split=calibrate_drift(pd.DataFrame(rows),['x','y'],'additive')
    assert len(before)==len(after)==16 and len(rank)==2
    assert split.iloc[0]['Grup kalibrasi']==split.iloc[0]['Grup held-out']==8
    assert not before[['PC1','PC2']].equals(after[['PC1','PC2']])


@pytest.fixture(scope='session')
def real_engine():
    root=os.environ.get('ENOSE_LAB_TEST_DATA_ROOT')
    if not root:
        pytest.skip('Atur ENOSE_LAB_TEST_DATA_ROOT untuk integration test dataset.')
    engine=Engine()
    engine.files['data_root']=Path(root)
    return engine


@pytest.mark.parametrize('dataset',list(DATASETS))
def test_eight_dataset_loaders(real_engine,dataset):
    info=real_engine.describe(dataset,0)
    assert info['recordings'] and info['channels'] and info['samples']>=3
    props=DATASETS[dataset]
    assert set(info['capabilities'])==props.capabilities
    if dataset=='staircase':
        assert info['unit']=='V'
    elif dataset=='nh3h2':
        assert info['unit']=='sampel'
    elif dataset=='fruit':
        assert info['axis']=='timestamp'
    elif dataset=='explosives':
        item=real_engine.repo.select(dataset,0)
        assert info['record']=='Rekaman 001' and not item.label
        assert set(item.meta)=={'axis'}


def test_review_export(real_engine,tmp_path):
    opts=Options(dataset='beef',page='filter')
    payload=real_engine.execute(opts,lambda _:None)
    assert set(('Raw','Cleaned','Processed','Audit','Residual'))<set(payload.tables)
    assert np.allclose(payload.tables['Residual'].Residual,
                       payload.tables['Processed'].Cleaned-payload.tables['Processed'].Filtered)
    assert pack_result(payload)['plots']
    exported=export_result(payload,opts,tmp_path)
    path=Path(exported['path'])
    assert all((path/name).stat().st_size for name in exported['files'])
    png=next(path.glob('*.png'))
    with Image.open(png) as image:
        assert image.info['dpi'][0]==pytest.approx(300,abs=.01)
        assert tuple(image.convert('RGB').getpixel((0,0)))==(255,255,255)
    assert '<svg' in next(path.glob('*.svg')).read_text(encoding='utf-8')
    assert json.loads((path/'summary.json').read_text(encoding='utf-8'))['settings']['dataset']=='beef'


def test_worker_stdio(real_engine,tmp_path):
    env={**os.environ,'ENOSE_LAB_DATA_ROOT':str(real_engine.files['data_root']),
         'ENOSE_LAB_RUNS':str(tmp_path/'runs'),'ENOSE_LAB_EXPORTS':str(tmp_path/'exports')}
    client=json.dumps({'action':'analyze','request_id':4,'dataset_generation':2,
                       'options':{'dataset':'staircase','page':'frequency','method':'fft'}})
    stale=json.dumps({'action':'export','request_id':5,'dataset_generation':3,'result_id':4})
    result=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'worker.py')],
                          input=f'{client}\n{stale}\n',text=True,encoding='utf-8',env=env,
                          capture_output=True,check=True,timeout=50)
    events=[json.loads(line) for line in io.StringIO(result.stdout)]
    assert events[0]['event']=='ready' and len(events[0]['datasets'])==8
    assert events[-2]['event']=='analyze' and events[-2]['dataset_generation']==2
    assert events[-1]['event']=='error' and events[-1]['request_id']==5
    assert list((tmp_path/'runs').glob('*/summary.json'))
