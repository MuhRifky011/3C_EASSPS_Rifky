from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd
from scipy import signal

from registry import DATASETS, BATCH, Repository, configuration, require
from models import calibrate_drift, group_cv, make_features, projection
from signals import (
    FILTERS, LTI, NONLINEAR, WINDOWS, _coefficients, audit_record, baseline, compare_filter,
    convolution, digital_filter, feature_values, frequency_response, phase_table, recommend, spectrum,
)

CHOICES = {
    'operations': ('add','subtract','multiply','weighted','difference','derivative','autocorrelation'),
    'frequency': ('dft','fft','welch','stft'),
    'models': ('lda','knn','ridge'),
    'drift': ('additive','ratio','affine'),
}


@dataclass
class Options:
    dataset: str = 'beef'
    page: str = 'explorer'
    method: str = ''
    record: int = 0
    channel: int = 0
    other_channel: int = 1
    filter: str = 'gaussian'
    window: int = 11
    sigma: float = 2.
    polyorder: int = 2
    order: int = 4
    cutoff: float = .05
    cutoff_high: float = .15
    zero_phase: bool = True
    hampel_sigma: float = 3.
    baseline: str = 'none'
    baseline_n: int = 10
    correct_spikes: bool = True
    exposure_start: int = 0
    recovery_start: int = 0
    weight: float = .5
    kernel: str = '0.25, 0.5, 0.25'
    mode: str = 'same'
    boundary: str = 'reflect'
    window_type: str = 'hann'
    nfft: int = 0
    segment: int = 128
    overlap: float = .5
    folds: int = 5
    neighbors: int = 3
    alpha: float = 1.0
    feature_bins: int = 4
    records_limit: int = 0
    channels_limit: int = 0

    @classmethod
    def read(cls, request, item=None):
        opts = cls(**{field.name:request[field.name] for field in fields(cls) if field.name in request})
        require(opts.dataset, opts.page, opts.method, (opts.filter,), item=item)
        if opts.page in CHOICES and opts.method not in CHOICES[opts.page]:
            raise ValueError('Pilih metode yang tersedia.')
        for value, options in (
            (opts.filter,dict(FILTERS)), (opts.baseline,('none','difference','relative','zscore')),
            (opts.mode,('full','same','valid')), (opts.boundary,('reflect','edge','zero')),
            (opts.window_type,WINDOWS),
        ):
            if value not in options:
                raise ValueError(f'Pilihan parameter tidak dikenal: {value}')
        if not 3<=opts.window<=301 or not 1<=opts.order<=8 or not 0<=opts.polyorder<=8:
            raise ValueError('Jendela 3–301, orde Butterworth 1–8, orde SG 0–8.')
        if not .05<=opts.sigma<=100 or not 0<opts.cutoff<.5 or not 0<opts.cutoff_high<.5:
            raise ValueError('Sigma harus positif. Cutoff harus berada di bawah 0,5 cycles/sample.')
        if not .1<=opts.hampel_sigma<=20 or not 0<=opts.overlap<1 or not 4<=opts.segment<=8192:
            raise ValueError('Periksa sigma Hampel, ukuran segmen, dan overlap.')
        if not 1<=opts.baseline_n<=100000 or not 2<=opts.folds<=20 or opts.neighbors<1 or opts.alpha<0:
            raise ValueError('Periksa jumlah sampel baseline dan parameter validasi.')
        if not 0<=opts.weight<=1 or not 1<=opts.feature_bins<=64:
            raise ValueError('Bobot 0–1 dan jumlah bin DFT 1–64.')
        if min(opts.record,opts.channel,opts.other_channel,opts.records_limit,opts.channels_limit,
               opts.exposure_start,opts.recovery_start,opts.nfft)<0:
            raise ValueError('Indeks dan batas harus bernilai nonnegatif.')
        return opts


@dataclass
class Plot:
    title: str
    kind: str
    xlabel: str
    ylabel: str
    data: object
    marks: tuple[tuple[float,str], ...] = ()


@dataclass
class Result:
    title: str
    detail: str
    tables: dict[str,pd.DataFrame]
    plots: list[Plot]
    metrics: dict | None = None


def lines(title, frame, xlabel, ylabel, roles=(), marks=()):
    labels = list(frame.columns)
    data = [(name,frame.iloc[:,0].to_numpy(float),frame[name].to_numpy(float),
             roles[i] if i<len(roles) else '') for i,name in enumerate(labels[1:])]
    return Plot(title,'lines',xlabel,ylabel,data,marks)


def grouped(title, frame, xc, yc, group):
    data = [(str(tag),table[xc].to_numpy(float),table[yc].to_numpy(float),'')
            for tag,table in frame.groupby(group)]
    return Plot(title,'scatter',xc,yc,data)


def response_plots(frame, unit):
    return [lines(metric, frame[['Frekuensi',metric]], unit, metric)
            for metric in frame.columns[1:]]


def pack_spectrogram(f, t, a, b, axis_label, freq_label):
    largest = max(np.max(a),np.max(b),1e-24)
    upper = 10*np.log10(largest)
    lower = upper-75
    return [Plot(f'STFT {tag}','heatmap',axis_label,freq_label,(t,f,10*np.log10(np.maximum(values,1e-24)),lower,upper))
            for tag,values in [('Cleaned',a),('Filtered',b)]]


class Engine:
    def __init__(self):
        self.files,self.settings = configuration()
        self.repo = Repository(self.files)

    def describe(self, dataset, index):
        records = self.repo.recordings(dataset)
        rec = self.repo.select(dataset,index)
        item = self.repo.dataset(dataset)
        return {'recordings':[item.name for item in records], 'channels':list(rec.channels),
                'record':rec.name,'axis':rec.axis_type,'unit':rec.unit,'samples':len(rec.axis),
                'environment':list(rec.environment), 'capabilities':sorted(item.capabilities),
                'outcome':list(item.outcome)}

    def execute(self, opts, progress):
        item = require(opts.dataset,opts.page,opts.method,(opts.filter,),item=self.repo.dataset(opts.dataset))
        rec = self.repo.select(opts.dataset,opts.record)
        if opts.page == 'frequency' and opts.method == 'stft' and rec.unit == 'V':
            raise ValueError('STFT waktu dinonaktifkan pada rekaman dengan sumbu tegangan.')
        if opts.page in BATCH:
            return self.batch(opts, rec, progress)
        progress('Mengaudit sinyal sumber…')
        audit = audit_record(rec,self.settings,opts.correct_spikes)
        if opts.channel >= len(rec.channels):
            raise ValueError('Kanal tidak tersedia.')
        raw = rec.raw[:,opts.channel]
        x = rec.axis
        unit = rec.unit
        channel = rec.channels[opts.channel]
        channel_info = f'{rec.name} · {channel} · {len(x)} sampel · {rec.axis_type} ({unit})'
        axis_label = f'Sumbu ({unit})'
        clean = audit.values[:,opts.channel]
        raw_table = pd.DataFrame(np.column_stack((x,rec.raw)),columns=['Sumbu',*rec.channels])
        clean_table = pd.DataFrame(np.column_stack((x,audit.values)),columns=['Sumbu',*rec.channels])
        tables = {'Raw':raw_table,'Cleaned':clean_table,'Audit':audit.stats}
        phases = phase_table(len(x),opts.baseline_n,opts.exposure_start,opts.recovery_start)
        marks = tuple((x[start],phase) for phase,start,_ in phases.itertuples(index=False,name=None)
                      if opts.exposure_start and phase != 'preparation')
        if opts.page in ('quality','explorer','specific'):
            anomalies = pd.DataFrame({'Sumbu':x,'Tidak valid':audit.invalid[:,opts.channel],
                                      'Spike':audit.spikes[:,opts.channel]})
            overlay = pd.DataFrame({'Sumbu':x,'Raw':raw,'Cleaned':clean})
            overlay['Spike'] = np.where(audit.spikes[:,opts.channel],raw,np.nan)
            if opts.dataset != 'explosives' and np.isfinite(clean).any():
                tables['Fitur kanal'] = pd.DataFrame([feature_values(clean,x,audit.regular,audit.dt,opts.feature_bins)])
            if opts.page=='explorer':
                names=rec.gas[:8]
                multi=raw_table[['Sumbu',*names]]
                traces = [lines(name,raw_table[['Sumbu',name]],axis_label,'Respons',(name,))
                          for name in names]
                traces.insert(0,lines('Overlay kanal sensor',multi,axis_label,'Respons',names))
            else:
                traces = []
            tables['Titik diaudit'] = anomalies.loc[anomalies[['Tidak valid','Spike']].any(axis=1)]
            tables['Fase'] = phases
            tables['Provenansi'] = pd.DataFrame([{
                'Rekaman':rec.name,'Dataset':item.name,'Sumbu':rec.axis_type,'Satuan':unit,
                'Δ sumbu median':audit.dt,'Seragam':audit.regular,'Kanal sensor':len(rec.gas),
                'Kanal lingkungan':len(rec.environment),'Catatan':item.description,
            }])
            traces.insert(0,lines('Raw dan Cleaned',overlay,axis_label,'Respons',('Raw','Cleaned','Outlier'),marks))
            title = {'explorer':'Dataset Explorer','specific':'Dataset-Specific','quality':'Data Quality'}[opts.page]
            return Result(title,channel_info,tables,traces)
        if not np.isfinite(clean).all():
            raise ValueError('Kanal dikeluarkan saat cleaning. Periksa Data Quality atau ganti kanal.')
        start = opts.exposure_start-opts.baseline_n if opts.exposure_start else 0
        xbase = baseline(clean,opts.baseline,opts.baseline_n,start)
        if opts.page=='filter':
            progress('Mengukur filter dan membandingkan kandidat…')
            y, metrics = compare_filter(opts.filter,raw,clean,xbase,x,audit.regular,opts)
            frame = pd.DataFrame({'Sumbu':x,'Raw':raw,'Cleaned':clean,'Filtered':y})
            residual = pd.DataFrame({'Sumbu':x,'Residual':clean-y})
            tables.update({'Processed':frame,'Residual':residual,'Metrik':pd.DataFrame([metrics]),'Fase':phases})
            plots = [lines('Raw, Cleaned dan Filtered',frame,axis_label,'Respons',('Raw','Cleaned','Filtered'),marks),
                     lines('Residual · Cleaned − Filtered',residual,axis_label,'Respons',('Residual',),marks)]
            if opts.filter in NONLINEAR or opts.filter == 'detrend':
                deviation = residual.assign(Residual=abs(residual.Residual)).rename(columns={'Residual':'Deviasi lokal'})
                plots.append(lines('Deviasi lokal |x − y|',deviation,axis_label,'Respons',('Residual',)))
                channel_info += ' · H(f) LTI tidak berlaku pada metode ini.'
            elif opts.filter != 'none' and audit.regular:
                freq = frequency_response(_coefficients(opts.filter,len(x),opts),audit.dt,
                                          opts.zero_phase and opts.filter.startswith(('butter-','fir-')))
                tables['Respons frekuensi'] = freq
                plots.extend(response_plots(freq,rec.frequency_unit))
            candidates = [key for key,_ in FILTERS if key not in ('none','detrend')]
            acceptable = []
            for method in candidates:
                try:
                    require(opts.dataset,'filter','',(method,),item=item)
                except ValueError:
                    continue
                acceptable.append(method)
            tables['Rekomendasi'] = recommend(raw,clean,xbase,x,audit.regular,acceptable,opts)
            return Result('Digital Filter Lab',channel_info,tables,plots,metrics)
        if opts.page=='convolution':
            coeff = np.array([float(value) for value in opts.kernel.split(',')])
            if not 1<=len(coeff)<=1024 or not np.isfinite(coeff).all():
                raise ValueError('Kernel harus berisi 1–1.024 koefisien hingga.')
            y = convolution(xbase,coeff,opts.mode,opts.boundary)
            manual = np.convolve(xbase,coeff,opts.mode) if opts.mode!='same' or opts.boundary=='zero' else np.convolve(
                np.pad(xbase,(len(coeff)//2,len(coeff)-1-len(coeff)//2),mode=opts.boundary),coeff,'valid')
            start_idx = {'full':0,'same':(len(coeff)-1)//2,'valid':len(coeff)-1}[opts.mode]
            frame = pd.DataFrame({'Indeks keluaran':np.arange(len(y))+start_idx,'SciPy':y,'Konvolusi langsung':manual})
            tables['Processed']=frame
            error = float(np.max(abs(y-manual)))
            metrics={'Galat maksimum NumPy–SciPy':error,'Delay kernel simetris (sampel)':(len(coeff)-1)/2 if np.allclose(coeff,coeff[::-1]) else np.nan}
            plots=[lines('Hasil konvolusi',frame,'Indeks sampel','Respons',('Filtered','Cleaned'))]
            if audit.regular:
                tables['Respons kernel']=freq=frequency_response(coeff,audit.dt)
                plots.extend(response_plots(freq,rec.frequency_unit))
            return Result('Convolution Lab',channel_info,tables,plots,metrics)
        if opts.page=='operations':
            mode = opts.method
            if mode in ('derivative','difference','autocorrelation'):
                if mode=='autocorrelation':
                    vals=xbase-xbase.mean()
                    energy=np.dot(vals,vals)
                    if not energy:
                        raise ValueError('Autokorelasi tidak terdefinisi untuk kanal konstan.')
                    horizontal=np.arange(len(vals))
                    y=signal.correlate(vals,vals,mode='full')[len(vals)-1:]/energy
                    axis_label='Lag (sampel)'
                else:
                    horizontal=x
                    y=(np.gradient(xbase,x) if mode=='derivative' else np.r_[np.nan,np.diff(xbase)])
            else:
                if opts.other_channel>=len(rec.channels):
                    raise ValueError('Kanal kedua tidak tersedia.')
                other=audit.values[:,opts.other_channel]
                if not np.isfinite(other).all():
                    raise ValueError('Kanal kedua tidak lolos cleaning.')
                other=baseline(other,opts.baseline,opts.baseline_n,start)
                horizontal=x
                y={'add':np.add,'subtract':np.subtract,'multiply':np.multiply,
                   'weighted':lambda a,b:opts.weight*a+(1-opts.weight)*b}[mode](xbase,other)
            frame=pd.DataFrame({'Sumbu':horizontal,'Hasil':y})
            tables['Processed']=frame
            ylabel = f'Respons/{unit}' if mode=='derivative' else 'Korelasi' if mode=='autocorrelation' else 'Respons'
            return Result('Signal Operations',channel_info,tables,[lines('Hasil operasi',frame,axis_label,ylabel,('Filtered',))])
        if not audit.regular:
            raise ValueError('Analisis spektral memerlukan sumbu seragam terverifikasi.')
        if opts.page=='validation':
            return self.validate(clean,audit.dt,opts,channel_info)
        after=digital_filter(opts.filter,xbase,x,audit.regular,opts)
        result=spectrum(opts.method,xbase,after,audit.dt,opts)
        if opts.method=='stft':
            f,t,a,b=result
            t=t+x[0]
            frame=pd.DataFrame({axis_label:np.tile(t,len(f)),rec.frequency_unit:np.repeat(f,len(t)),
                                'Daya Cleaned':a.ravel(),'Daya Filtered':b.ravel()})
            plots=pack_spectrogram(f,t,a,b,axis_label,rec.frequency_unit)
        else:
            f,(a,b),notes=result
            frame=pd.DataFrame({rec.frequency_unit:f,'Cleaned':a,'Filtered':b})
            plots=[lines('PSD Welch' if opts.method=='welch' else 'Spektrum amplitudo',frame,rec.frequency_unit,
                         f'PSD per {rec.frequency_unit}' if opts.method=='welch' else 'Amplitudo',('Cleaned','Filtered'))]
            tables['Resolusi dan validasi']=notes
        tables['Spektrum']=frame
        return Result('Frequency Analysis',channel_info,tables,plots)

    def batch(self, opts, selected, progress):
        choices = self.repo.recordings(opts.dataset)
        if opts.dataset=='pork' or self.repo.dataset(opts.dataset).external:
            choices = tuple(rec for rec in choices if rec.unit==selected.unit)
        frame, cols, omitted = make_features(choices,opts.page,opts,self.settings,progress)
        tables={'Fitur':frame}
        if len(omitted):
            tables['Dilewati']=omitted
        detail=f'{len(frame)} rekaman · {len(cols)} fitur lengkap · {len(omitted)} rekaman dilewati'
        if opts.dataset=='pork':
            detail += f' · kohort sumbu {selected.unit}'
        plots=[]
        if opts.page=='pca':
            scores,loadings,scree=projection(frame,cols)
            tables.update({'Skor PCA':scores,'Top loadings':loadings,'Variansi':scree})
            plots=[grouped('Score plot',scores,'PC1','PC2','Label'),
                   lines('Scree plot',scree,'Komponen','Variansi (%)',('Cleaned','Filtered'))]
        elif opts.page=='models':
            preds,metrics,targets=group_cv(frame,cols,opts.method,opts)
            tables.update({'Prediksi':preds,'GroupKFold dan permutasi':metrics})
            if opts.method=='ridge':
                for target in targets:
                    table=preds[[f'{target} aktual',f'{target} prediksi']].assign(Seri=target)
                    plots.append(grouped(target,table,*table.columns[:2],'Seri'))
            else:
                matrix=pd.crosstab(preds['Label aktual'],preds['Label prediksi'])
                tables['Matriks konfusi']=matrix.reset_index()
                plots=[Plot('Matriks konfusi','heatmap','Kelas prediksi','Kelas aktual',
                            (np.arange(matrix.shape[1]),np.arange(matrix.shape[0]),matrix.to_numpy(float),0,
                             max(1,matrix.to_numpy().max())))]
        elif opts.page=='drift':
            before,after,ranking,counts=calibrate_drift(frame,cols,opts.method)
            tables.update({'Silhouette held-out':ranking,'Pemisahan grup':counts,
                           'Sebelum':before,'Sesudah':after})
            plots=[grouped(title,data,'PC1','PC2','Batch')
                   for title,data in [('Sebelum kompensasi',before),('Sesudah kompensasi',after)]]
        return Result({'features':'Feature Analysis','pca':'PCA Visualization','models':'Classification & Regression',
                       'drift':'Drift Compensation'}[opts.page],detail,tables,plots)

    @staticmethod
    def validate(x,dt,opts,detail):
        from enose_sps import dsp
        y=x[:min(len(x),1024)]
        manual=dsp.dft(y)
        spectrum_np=np.fft.fft(y)
        coeff=np.array([.25,.5,.25])
        manual_conv=np.convolve(y,coeff,'full')
        checks = [
            ('DFT manual / NumPy FFT',np.max(abs(manual-spectrum_np)),1e-8),
            ('Konvolusi NumPy / SciPy',np.max(abs(manual_conv-signal.convolve(y,coeff,'full'))),1e-8),
            ('Parseval',abs(np.dot(y,y)-np.sum(abs(spectrum_np)**2)/len(y)),max(1e-8,np.dot(y,y)*1e-12)),
        ]
        table=pd.DataFrame([(name,error,limit,'Lulus' if error<=limit else 'Gagal') for name,error,limit in checks],
                           columns=['Uji','Galat absolut','Toleransi','Status'])
        matrix=pd.DataFrame([{'Dataset':d.name,'Sumbu':d.axis,'Metode':', '.join(sorted(d.capabilities)),
                              'Model':', '.join(d.outcome)} for d in DATASETS.values()])
        return Result('Validation Center',detail,{'Validasi numerik':table,'Matriks kapabilitas':matrix},[])
