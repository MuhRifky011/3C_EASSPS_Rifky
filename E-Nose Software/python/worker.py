from __future__ import annotations

import contextlib
import json
import math
import sys
from zipfile import BadZipFile, ZipFile
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure

from engine import Engine, Options
from signals import FILTERS

PLOT_COLORS = {
    'Raw':'#59696B', 'Cleaned':'#245D92', 'Filtered':'#086B64',
    'Residual':'#A85120', 'Outlier':'#97363B',
}
SERIES = ('#245D92','#086B64','#784675','#A85120','#526868','#484A82')


def clean_json(value):
    if isinstance(value, dict):
        return {str(key):clean_json(item) for key,item in value.items()}
    if isinstance(value, (list,tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value,float) and not math.isfinite(value):
        return None
    return value


def _sample_line(x, y, kind):
    if len(x) <= 2400:
        return x,y
    if kind=='scatter':
        take=np.linspace(0,len(x)-1,2400,dtype=int)
    else:
        size=(len(x)+1199)//1200
        blocks=np.pad(y,(0,(-len(y))%size),constant_values=np.nan).reshape(-1,size)
        starts=np.arange(len(blocks))*size
        low=starts+np.argmin(np.where(np.isfinite(blocks),blocks,np.inf),axis=1)
        high=starts+np.argmax(np.where(np.isfinite(blocks),blocks,-np.inf),axis=1)
        take=np.unique(np.r_[0,low,high,len(x)-1])
        take=take[take<len(x)]
    return x[take],y[take]


def pack_plot(plot):
    data=dict(title=plot.title, kind=plot.kind, xlabel=plot.xlabel, ylabel=plot.ylabel, marks=list(plot.marks))
    if plot.kind=='heatmap':
        x,y,z,low,high=plot.data
        cols=np.linspace(0,len(x)-1,min(len(x),250),dtype=int)
        rows=np.linspace(len(y)-1,0,min(len(y),192),dtype=int)
        v=np.clip((z[np.ix_(rows,cols)]-low)/max(high-low,1e-12),0,1)
        rgb=matplotlib.colormaps['viridis'](v,bytes=True)[...,:3].ravel().tolist()
        x_step=(x[-1]-x[0])/(len(x)-1) if len(x)>1 else 1
        y_step=(y[-1]-y[0])/(len(y)-1) if len(y)>1 else 1
        unit='dB' if plot.title.startswith('STFT') else 'hitungan'
        data['heatmap']=dict(width=len(cols),height=len(rows),rgb=rgb,
                             extent=[float(x[0]-x_step/2),float(x[-1]+x_step/2),
                                     float(y[0]-y_step/2),float(y[-1]+y_step/2)],
                             scale=f'{low:.3g} – {high:.3g} {unit}')
    else:
        series=[]
        for i,(label,x,y,role) in enumerate(plot.data):
            x,y=_sample_line(x,y,plot.kind)
            series.append(dict(label=label, color=PLOT_COLORS.get(role,SERIES[i%len(SERIES)]),
                               points=list(zip(x.tolist(),y.tolist()))))
        data['series']=series
    return data


def pack_result(result):
    return dict(title=result.title, detail=result.detail, metrics=result.metrics or {},
                tables=[dict(name=name,columns=list(frame.columns),rows=frame.head(250).to_numpy().tolist(),
                             total=len(frame)) for name,frame in result.tables.items()],
                plots=[pack_plot(plot) for plot in result.plots])


def _file_name(label):
    return ''.join(c if c.isalnum() or c in '-_' else '_' for c in label).strip('_')


def _save_plot(plot, file):
    fig=Figure(figsize=(8,4.7),facecolor='white',layout='constrained')
    ax=fig.subplots()
    ax.set(title=plot.title,xlabel=plot.xlabel,ylabel=plot.ylabel,facecolor='white')
    if plot.kind=='heatmap':
        x,y,z,low,high=plot.data
        surface=ax.pcolormesh(x,y,z,cmap='viridis',shading='auto',vmin=low,vmax=high)
        color_unit='Daya (dB)' if plot.title.startswith('STFT') else 'Hitungan'
        fig.colorbar(surface,ax=ax,label=color_unit)
    else:
        for i,(label,x,y,role) in enumerate(plot.data):
            color=PLOT_COLORS.get(role,SERIES[i%len(SERIES)])
            if plot.kind=='scatter' or role=='Outlier':
                ax.scatter(x,y,label=label,s=12,color=color)
            else:
                ax.plot(x,y,label=label,color=color,lw=1.2)
        for x,label in plot.marks:
            ax.axvline(x,color='#657f90',linestyle='--',lw=.8,label=label)
        ax.grid(axis='y',color='#dde7ef',lw=.6)
        if plot.data:
            ax.legend(frameon=False)
    fig.savefig(file.with_suffix('.png'),dpi=300,facecolor='white')
    with matplotlib.rc_context({'svg.fonttype':'none'}):
        FigureCanvasSVG(fig).print_svg(file.with_suffix('.svg'))


def export_result(result, opts, directory):
    now=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    path=directory/f'{now}_{opts.dataset}_{opts.page}'
    path.mkdir(parents=True,exist_ok=False)
    names=[]
    for i,(name,frame) in enumerate(result.tables.items(),1):
        target=path/f'{i:02d}_{_file_name(name)}.csv'
        frame.to_csv(target,index=False,encoding='utf-8-sig')
        names.append(target.name)
    for i,plot in enumerate(result.plots,1):
        target=path/f'grafik_{i:02d}_{_file_name(plot.title)}'
        _save_plot(plot,target)
        names.extend((target.with_suffix('.png').name,target.with_suffix('.svg').name))
    names.append('summary.json')
    info=clean_json(dict(title=result.title,detail=result.detail,settings=asdict(opts),
                         metrics=result.metrics,files=names))
    (path/'summary.json').write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return dict(path=str(path),files=names)


def save_run(result, opts, directory):
    now=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder=directory/f'{now}_{opts.dataset}_{opts.page}'
    folder.mkdir(parents=True,exist_ok=False)
    files=[]
    for name in ('Raw','Cleaned','Processed','Residual','Audit','Provenansi','Fase','Fitur'):
        if name in result.tables:
            target=folder/f'{name.lower()}.csv'
            result.tables[name].to_csv(target,index=False)
            files.append(target.name)
    summary=dict(title=result.title,detail=result.detail,settings=asdict(opts),metrics=result.metrics,files=files)
    (folder/'summary.json').write_text(json.dumps(clean_json(summary),ensure_ascii=False,indent=2,allow_nan=False),
                                      encoding='utf-8')
    return folder.name


def serve():
    protocol=sys.stdout
    engine=Engine()
    last=None

    def send(payload):
        print(json.dumps(clean_json(payload),ensure_ascii=False,allow_nan=False),file=protocol,flush=True)

    send({'event':'ready','datasets':engine.repo.inventory(),
          'filters':[dict(id=key,name=label) for key,label in FILTERS]})
    for line in sys.stdin:
        request_id, generation = 0,0
        try:
            request=json.loads(line)
            request_id,generation=request['request_id'],request['dataset_generation']
            meta=dict(request_id=request_id,dataset_generation=generation)
            action=request['action']
            with contextlib.redirect_stdout(sys.stderr):
                if action=='describe':
                    value=engine.describe(request['dataset'],request['record'])
                elif action=='import':
                    paths=request['paths']
                    if not isinstance(paths,list) or any(not isinstance(path,str) for path in paths):
                        raise ValueError('Pilih berkas impor melalui menu Dataset.')
                    imported, warnings = [], []
                    module_datasets = 0
                    for path in map(Path,paths):
                        send(dict(event='progress',message=f'Membaca {path.name}…',**meta))
                        try:
                            if path.suffix.lower() == '.zip':
                                with ZipFile(path) as archive:
                                    modules = engine.repo.install_module_archive(path, archive)
                                    if modules:
                                        module_datasets = modules
                                        continue
                                    entries, issues = engine.repo.external.install_archive(archive)
                                warnings.extend(f'{path.name} / {issue}' for issue in issues)
                            else:
                                entries = [engine.repo.external.install(path)]
                        except BadZipFile:
                            warnings.append(f'{path.name}: Struktur arsip tidak dapat dibaca.')
                            continue
                        except Exception as exc:
                            warnings.append(f'{path.name}: {str(exc) or "berkas tidak dapat dibaca"}')
                            continue
                        for entry, duplicate in entries:
                            imported.append(dict(id=entry['id'],name=entry['name'],records=entry['n_records'],
                                                 duplicate=duplicate))
                            warnings.extend(f'{path.name}: {warning}' for warning in entry['warnings'])
                    value=dict(imported=imported,warnings=warnings,module_datasets=module_datasets,
                               datasets=engine.repo.inventory())
                elif action=='analyze':
                    settings=request['options']
                    opts=Options.read(settings,engine.repo.dataset(settings.get('dataset','beef')))
                    result=engine.execute(opts,lambda message:send(dict(event='progress',message=message,**meta)))
                    run_id=save_run(result,opts,engine.files['runs'])
                    result.detail += f' · run {run_id}'
                    value=pack_result(result)
                    last=(request_id,generation,opts,result)
                elif action=='export':
                    if last is None or last[:2]!=(request['result_id'],generation):
                        raise ValueError('Hasil yang dibuka sudah berganti. Jalankan analisis kembali.')
                    directory=engine.files['exports']
                    value=export_result(last[3],last[2],directory)
                else:
                    raise ValueError('Permintaan worker tidak dikenal.')
            send(dict(event=action,value=value,**meta))
        except Exception as exc:
            send(dict(event='error',request_id=request_id,dataset_generation=generation,
                      message=str(exc) or 'Perhitungan gagal.'))


if __name__=='__main__':
    import os
    if os.name=='nt':
        sys.stdin.reconfigure(encoding='utf-8')
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    serve()
