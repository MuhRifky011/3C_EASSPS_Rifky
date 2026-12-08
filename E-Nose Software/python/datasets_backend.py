"""SPS 8 dataset: Python audit & cleaning -> Rust dua metode -> Python validasi/grafik.
Satu sensor/kanal diolah terpisah, dua metode yang sama pada semua dataset.
"""
from __future__ import annotations
import argparse, csv, json, ntpath, re, shutil, subprocess, sys, zipfile
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from enose_sps import loaders
from enose_sps.loaders import Recording
from dsp_two_methods import process_signal, compute_metrics

ROOT=Path(__file__).resolve().parent.parent
ALL=["nh3h2","beef","pork","explosives","polymer","staircase","calibration","fruit"]
FOLDERS={
 "nh3h2":"NH3H2 Gas mixture dataset for Electronic Nose system",
 "beef":"Dataset for electronic nose from various beef cuts",
 "pork":"The dataset for pork adulteration from electronic nose system",
 "explosives":"Mixed explosives dataset",
 "polymer":"Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation",
 "staircase":"Staircase thermal modulation artificial OB dataset",
 "calibration":"Calibration chemicals selection for electronic noses based on Silhouette coefficient",
 "fruit":"MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables",
}

def slug(s, n=110):
    return (re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(s)).strip("._") or "record")[:n]

def module_members(archive):
    for member in archive.infolist():
        parts = member.filename.replace('\\', '/').split('/')
        if (not member.is_dir() and len(parts) >= 3 and parts[0] == 'Datasets'
                and '__MACOSX' not in parts and not parts[-1].startswith('._')):
            yield member, parts[1], parts[2:]


def ensure_raw(zip_path, data_root, keys):
    missing = {FOLDERS[key] for key in keys if not (data_root/FOLDERS[key]).is_dir()}
    if not missing:
        return
    if not zip_path.is_file():
        raise FileNotFoundError("Arsip dataset modul belum tersedia.")
    data_root.mkdir(parents=True, exist_ok=True)
    print(f"[DATA] Ekstraksi {len(missing)} dataset dari {zip_path.name}")
    is_reserved = getattr(ntpath, 'isreserved', lambda part: PureWindowsPath(part).is_reserved())
    with TemporaryDirectory(dir=data_root, prefix='.extract-') as temp, zipfile.ZipFile(zip_path) as archive:
        staged = Path(temp)
        for member, folder, parts in module_members(archive):
            if folder not in missing:
                continue
            if any(part in ('', '.', '..') or ':' in part or is_reserved(part) for part in parts):
                raise ValueError("Arsip modul memuat nama berkas yang tidak dapat digunakan.")
            target = staged.joinpath(folder, *parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)
        for folder in sorted(missing):
            target = data_root/folder
            source = staged/folder
            if not source.is_dir() and not target.is_dir():
                raise FileNotFoundError(f"Folder dataset hilang: {folder}")
            if target.is_dir():
                continue
            try:
                source.rename(target)
            except OSError:
                if not target.is_dir():
                    raise

def fruit_records(root):
    """Tidak menggabungkan sensor, objek atau sesi; timestamp NIR asli dipertahankan."""
    for item in loaders.load_fruit_raw_tables(root):
        df=item['df'].copy()
        cols=[c for c in df.columns if c not in ('id','object_id','timestamp','label')]
        for obj,g in df.groupby('object_id',sort=True):
            g=g.sort_values('timestamp').reset_index(drop=True)
            if g.empty:continue
            ts=(g.timestamp-g.timestamp.iloc[0]).dt.total_seconds().to_numpy(float)
            cuts=[0]
            # Pengukuran gas terpisah antarsesi bila jeda > 1 jam.
            if item['sensor']!='as7263':cuts.extend((np.flatnonzero(np.diff(ts)>3600)+1).tolist())
            cuts.append(len(g))
            for session,(lo,hi) in enumerate(zip(cuts[:-1],cuts[1:]),1):
                part=g.iloc[lo:hi];axis=ts[lo:hi]-ts[lo]
                vals=part[cols].to_numpy(float)
                label=str(part.label.mode().iloc[0]) if not part.label.mode().empty else 'unknown'
                name=slug(f"{item['commodity']}_{item['sensor']}_{obj}_session{session:03d}")
                yield Recording('fruit',name,axis,vals,cols,0.0,label,{
                    'axis':'irregular_time_s','commodity':item['commodity'],'object_id':str(obj),
                    'session':session,'sensor':item['sensor'],'file':str(item['path'].name)})

def load_records(key,root):
    if key=='fruit':return fruit_records(root)
    funcs={'nh3h2':loaders.load_nh3h2,'beef':loaders.load_beef,
           'pork':loaders.load_pork,'explosives':loaders.load_explosives,
           'polymer':loaders.load_polymer,'staircase':loaders.load_staircase,
           'calibration':loaders.load_calibration}
    return iter(funcs[key](root))

def fill_small_gaps(data,max_gap):
    filled=0
    for j in range(data.shape[1]):
        col=data[:,j]
        invalid=~np.isfinite(col)
        i=0
        while i<len(col):
            if not invalid[i]:i+=1;continue
            k=i
            while k<len(col) and invalid[k]:k+=1
            if i>0 and k<len(col) and k-i<=max_gap and np.isfinite(col[i-1]) and np.isfinite(col[k]):
                col[i:k]=np.linspace(col[i-1],col[k],k-i+2)[1:-1];filled+=k-i
            i=k
    return filled

def audit_clean(rec):
    data=np.asarray(rec.data,dtype=float).copy()
    axis=np.asarray(rec.time,dtype=float)
    if data.ndim!=2 or len(axis)!=len(data) or len(rec.channels)!=data.shape[1]:
        raise ValueError("Data, axis dan channels tidak selaras")
    missing=int(np.isnan(data).sum()); inf=int(np.isinf(data).sum())
    duplicate=int(np.all(np.diff(data,axis=0)==0,axis=1).sum()) if len(data)>1 else 0
    saturation=0
    if rec.dataset=='calibration':
        saturation=int((data<-1000).sum())
        if saturation/data.size>0.01:
            return None,{'status':'excluded_saturation_gt_1pct','nan_before':missing,'inf_before':inf,
                         'saturated':saturation,'duplicate_adjacent':duplicate,'interpolated':0}
        data[data<-1000]=np.nan
    interpolated=0
    if rec.dataset!='fruit':
        interpolated=fill_small_gaps(data,10 if rec.dataset=='calibration' else 3)
    if not np.isfinite(data).all() or not np.isfinite(axis).all():
        status='excluded_unresolved_invalid'
        return None,{'status':status,'nan_before':missing,'inf_before':inf,'saturated':saturation,
                     'duplicate_adjacent':duplicate,'interpolated':interpolated}
    if len(axis)>1 and not np.all(np.diff(axis)>0):
        return None,{'status':'excluded_non_increasing_axis','nan_before':missing,'inf_before':inf,
                     'saturated':saturation,'duplicate_adjacent':duplicate,'interpolated':interpolated}
    return data,{'status':'processed','nan_before':missing,'inf_before':inf,'saturated':saturation,
                 'duplicate_adjacent':duplicate,'interpolated':interpolated}

def export_clean(path,rec,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if rec.dataset == 'pork' and len(data) != 60:
        axis=np.arange(len(data),dtype=float)   # durasi S010 & S090 tidak pasti
        axis_kind='stored_sample_index'
    else:
        axis=np.asarray(rec.time,float);axis_kind=str(rec.meta.get('axis','unspecified'))
    with open(path,'w',encoding='utf8',newline='') as f:
        f.write(f"# dataset={rec.dataset}; axis={axis_kind}; name={slug(rec.name)}\n")
        w=csv.writer(f);w.writerow(['axis_value']+list(rec.channels))
        for i,v in enumerate(data):w.writerow([format(float(axis[i]),'.17g')]+[format(float(x),'.17g') for x in v])
    return axis,axis_kind

def plot_channel(frame,kind,channel,record,path,window):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
    t=frame.axis_value
    axes[0].plot(t,frame.raw,label='Mentah',lw=.9)
    axes[0].plot(t,frame.moving_average,label=f'MA valid (M={window})',lw=1.2)
    axes[0].legend();axes[0].set_ylabel('Nilai sensor')
    axes[1].plot(t,frame.first_difference,label='First Difference',lw=.9)
    axes[1].legend();axes[1].set_ylabel('Δ nilai per langkah')
    for ax in axes:ax.grid(alpha=.2)
    axes[-1].set_xlabel({'staircase':'Tegangan pemanas (V)','fruit':'Waktu relatif (s)',
       'nh3h2':'Indeks sampel tersimpan','pork':'Indeks sampel tersimpan'}.get(kind,'Waktu (s)'))
    fig.suptitle(f'{kind.upper()} / {record} / {channel} (satu kanal, dua metode)')
    fig.tight_layout();fig.savefig(path,dpi=130);plt.close(fig)

def run_one(key,root,out,limit,window,plot_records,plot_channels):
    base=out/key
    for sub in ('cleaned','processed_python','processed_rust','figures'):
        p=base/sub
        if p.exists():shutil.rmtree(p)
        p.mkdir(parents=True,exist_ok=True)
    rows=[];metrics=[];seen=0;processed=0;channels=0
    for record in load_records(key,root):
        if limit and processed>=limit:break
        seen+=1;name=slug(record.name)
        item={'recording':name,'n_samples':len(record.time),'n_channels':len(record.channels),
              'label':str(record.label),'axis_kind':str(record.meta.get('axis','unknown'))}
        try:
            clean,details=audit_clean(record)
            item.update(details)
            if clean is None:rows.append(item);continue
            axis,kind=export_clean(base/'cleaned'/(name+'.csv'),record,clean)
            for i,ch in enumerate(record.channels):
                frame,m=process_signal(axis,clean[:,i],window=window)
                stem=f'{i+1:03d}_{slug(ch,50)}'
                folder=base/'processed_python'/name;folder.mkdir(parents=True,exist_ok=True)
                frame.to_csv(folder/(stem+'.csv'),index=False,float_format='%.17g',na_rep='')
                mets=compute_metrics(frame,m,kind)
                metrics.append({'recording':name,'channel':str(ch),'stem':stem,**mets})
                channels+=1
                if (plot_records<0 or processed<plot_records) and (plot_channels==0 or i<plot_channels):
                    plot_channel(frame,key,str(ch),name,base/'figures'/name/(stem+'.png'),m)
            processed+=1
            if processed<=2 or processed%50==0:
                print(f'    [{processed}] {name}: {len(clean)} titik, {clean.shape[1]} kanal')
        except Exception as e:
            item.update({'status':'ERROR','error':str(e)[:400]})
            print(f'    [ERROR] {name}: {e}')
        rows.append(item)
    pd.DataFrame(rows).to_csv(base/'audit.csv',index=False)
    pd.DataFrame(metrics).to_csv(base/'metrics_python.csv',index=False)
    summ={'dataset':key,'records_seen':seen,'records_processed':processed,'channels_processed':channels,
          'records_excluded':seen-processed,'methods':['moving_average','first_difference'],
          'window_requested':window,'rust_status':'not_run'}
    (base/'summary.json').write_text(json.dumps(summ,indent=2),encoding='utf8')
    return summ

def run_rust(key,base,mode,window):
    if mode=='skip':return 'skipped'
    cargo=shutil.which('cargo')
    if not cargo:
        if mode=='required':raise RuntimeError('Cargo belum tersedia; instal Rust/rustup dan buka terminal baru.')
        print('    [RUST] Cargo tidak ditemukan: skip; Python tetap tersimpan.')
        return 'missing_cargo'
    command=[cargo,'run','--release','--manifest-path',str(ROOT/'rust'/'Cargo.toml'),
             '--',str(base/'cleaned'),str(base/'processed_rust'),str(window)]
    result=subprocess.run(command,cwd=ROOT,check=False)
    if result.returncode!=0:
        if mode=='required':raise RuntimeError(f'Rust failed code {result.returncode}')
        return f'failed_{result.returncode}'
    return 'completed'

def compare(key,base,atol=1e-9,rtol=1e-8):
    py=base/'processed_python';rust=base/'processed_rust'
    records=[]
    for a in sorted(py.rglob('*.csv')):
        rel=a.relative_to(py);b=rust/rel
        if not b.exists():records.append({'file':rel.as_posix(),'status':'rust_missing'});continue
        try:
            x=pd.read_csv(a);y=pd.read_csv(b)
            if list(x.columns)!=list(y.columns) or x.shape!=y.shape:
                records.append({'file':rel.as_posix(),'status':'schema_mismatch'});continue
            xx=x.to_numpy(float);yy=y.to_numpy(float)
            ok=np.allclose(xx,yy,atol=atol,rtol=rtol,equal_nan=True)
            maximum=np.abs(xx-yy)
            maximum=maximum[np.isfinite(maximum)]
            records.append({'file':rel.as_posix(),'status':'PASS' if ok else 'FAIL',
                            'max_abs_error':float(maximum.max()) if maximum.size else 0.0})
        except Exception as e:
            records.append({'file':rel.as_posix(),'status':'ERROR','error':str(e)[:200]})
    pd.DataFrame(records).to_csv(base/'comparison.csv',index=False)
    return {'PASS':sum(x['status']=='PASS' for x in records),
            'missing':sum(x['status']=='rust_missing' for x in records),
            'FAIL':sum(x['status'] in ('FAIL','schema_mismatch','ERROR') for x in records)}

def main():
    parser=argparse.ArgumentParser(description='8 Dataset SPS, dua metode sama per kanal')
    parser.add_argument('--dataset',choices=['all']+ALL,default='nh3h2')
    parser.add_argument('--zip',default=str(ROOT/'Datasets.zip'))
    parser.add_argument('--data-root',default=str(ROOT/'raw_data'/'extracted'/'Datasets'))
    parser.add_argument('--output',default=str(ROOT/'results'))
    parser.add_argument('--window',type=int,default=5,help='MA window ganjil, default 5')
    parser.add_argument('--max-recordings',type=int,default=1,help='1=preview; 0=seluruh rekaman')
    parser.add_argument('--rust',choices=['skip','auto','required'],default='auto')
    parser.add_argument('--plot-recordings',type=int,default=1,help='-1=semua rekaman, 0=tanpa grafik')
    parser.add_argument('--plot-channels',type=int,default=2,help='0=semua kanal')
    args=parser.parse_args()
    if args.window<1 or args.window%2!=1:parser.error('--window harus ganjil positif')
    root=Path(args.data_root).resolve();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    keys=ALL if args.dataset=='all' else [args.dataset]
    ensure_raw(Path(args.zip).resolve(),root,keys)
    errors=[];summaries=[]
    for key in keys:
        print(f'\n========== {key.upper()} ==========')
        try:
            summ=run_one(key,root,out,args.max_recordings,args.window,args.plot_recordings,args.plot_channels)
            base=out/key
            summ['rust_status']=run_rust(key,base,args.rust,args.window)
            comp=compare(key,base);summ['comparison']=comp
            (base/'summary.json').write_text(json.dumps(summ,indent=2),encoding='utf8')
            summaries.append(summ)
            print(f'    DONE: {summ["records_processed"]} rekaman / {summ["channels_processed"]} kanal; Rust={summ["rust_status"]}; compare={comp}')
            if comp['FAIL'] or (summ['rust_status']=='completed' and comp['missing']):errors.append(f'{key}: hasil Python/Rust berbeda')
        except Exception as e:
            errors.append(f'{key}: {e}')
            print('[ERROR]',e)
    (out/'run_summary.json').write_text(json.dumps({'datasets':summaries,'errors':errors},indent=2),encoding='utf8')
    if errors:
        print('Ada masalah:',errors)
        return 1
    return 0

if __name__=='__main__':sys.exit(main())
