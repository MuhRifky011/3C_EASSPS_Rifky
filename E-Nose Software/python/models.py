from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_squared_error, r2_score, silhouette_samples
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from registry import LABEL_MISSING
from signals import audit_record, baseline, digital_filter, feature_values


def _units(records, page, method):
    for rec in records:
        if rec.dataset == 'beef' and page == 'models':
            outcome = rec.meta['tvc'] if method == 'ridge' else rec.meta['quality_label']
            for lo in range(0, len(rec.axis)-29, 30):
                segment = slice(lo, lo+30)
                target = outcome[segment]
                if method != 'ridge' and not np.all(target == target[0]):
                    continue
                label = rec.label if method == 'ridge' else str(target[0])
                yield replace(rec, name=f'{rec.name}:{lo+1}', axis=rec.axis[segment], raw=rec.raw[segment],
                              label=label, meta={**rec.meta,'group':rec.name,'target':float(np.nanmean(target))})
        elif rec.dataset == 'polymer':
            size = rec.meta['cycle_samples']
            for lo in range(0, len(rec.axis)-size+1, size):
                segment = slice(lo, lo+size)
                yield replace(rec, name=f'Siklus {lo//size+1}', axis=rec.axis[segment], raw=rec.raw[segment],
                              meta={**rec.meta,'group':rec.name})
        else:
            yield rec


def _snapshot(rec, opts, settings):
    audit = audit_record(rec, settings, opts.correct_spikes)
    measures = {}
    selected = rec.gas[:opts.channels_limit] if opts.channels_limit else rec.gas
    for channel in selected:
        ch = rec.channels.index(channel)
        x = audit.values[:,ch]
        if not np.isfinite(x).all():
            continue
        before = baseline(x, opts.baseline, opts.baseline_n)
        y = digital_filter(opts.filter, before, rec.axis, audit.regular, opts)
        values = feature_values(y, rec.axis, audit.regular, audit.dt, opts.feature_bins)
        measures.update({f'{channel} / {name}': value for name,value in values.items()})
    return measures


def _group(rec):
    if rec.dataset == 'pork':
        return f'Ulangan {rec.meta["rep"]}'
    if rec.dataset == 'fruit':
        return f'{rec.meta["commodity"]}/{rec.meta["object_id"]}'
    if rec.dataset == 'calibration':
        return f'{rec.label}/{rec.meta["conc_ppm"]}/{rec.meta["rep"]}'
    return str(rec.meta.get('group',rec.name))


def _fruit_fusion(frame, cols):
    per_sensor = frame.groupby(['Grup','Label','Sensor'], sort=True)[cols].mean().reset_index()
    values = per_sensor.pivot(index=['Grup','Label'], columns='Sensor', values=cols)
    values = values.dropna(axis=1, how='all')
    sensors = per_sensor.groupby(['Grup','Label'])['Sensor'].agg(set)
    eligible = sensors.map(lambda found: 'as7263' in found and len(found) >= 2)
    values = values.loc[eligible]
    if values.empty:
        raise ValueError('Tidak ada objek dan label yang cocok pada data MOS dan NIR terpilih.')
    values.columns = [f'{sensor} / {name}' for name,sensor in values.columns]
    values = values.reset_index()
    values.insert(0, 'Rekaman', values['Grup'])
    values['Batch'] = ''
    return values


def make_features(records, page, opts, settings, progress):
    rows, skipped = [], []
    first = records[0]
    for i, rec in enumerate(_units(records, page, opts.method)):
        if opts.records_limit and i >= opts.records_limit:
            break
        if i%10 == 0:
            progress(f'Menghitung fitur rekaman {i+1}…')
        try:
            features = _snapshot(rec, opts, settings)
            if not features:
                raise ValueError('Tidak ada kanal sensor yang lolos cleaning.')
            row = {'Rekaman':rec.name, 'Grup':_group(rec), 'Label':rec.label,
                   'Batch':rec.meta.get('batch',''), 'Satuan sumbu':rec.unit}
            if rec.dataset == 'fruit':
                if rec.label in LABEL_MISSING or rec.meta['object_id'] in ('','unknown'):
                    raise ValueError('Identitas atau label tidak tersedia.')
                row['Sensor'] = rec.meta['sensor']
            if rec.dataset == 'nh3h2':
                row.update({'Target NH₃':rec.meta['gas_a'], 'Target H₂':rec.meta['gas_b']})
            elif rec.dataset == 'calibration':
                row['Target konsentrasi'] = rec.meta['conc_ppm']
            elif rec.dataset == 'beef' and opts.method == 'ridge':
                row['Target TVC'] = rec.meta['target']
            rows.append({**row, **features})
        except (ValueError, FloatingPointError) as exc:
            skipped.append({'Rekaman':rec.name, 'Alasan':str(exc)})
    if not rows:
        raise ValueError('Tidak ada rekaman dengan fitur yang valid.')
    frame = pd.DataFrame(rows)
    if first.dataset == 'fruit':
        frame = _fruit_fusion(frame, [c for c in frame if ' / ' in c])
    elif frame['Satuan sumbu'].nunique() > 1:
        raise ValueError('Rentang mencampur satuan waktu dan indeks. Pilih kohort dengan sumbu sejenis.')
    columns = [c for c in frame if ' / ' in c and np.isfinite(frame[c]).all()]
    if not columns:
        raise ValueError('Tidak ada fitur lengkap untuk rekaman yang dipilih.')
    return frame, columns, pd.DataFrame(skipped, columns=['Rekaman','Alasan'])


def projection(frame, cols):
    x = frame[cols].to_numpy()
    if min(x.shape) < 2 or not np.any(np.std(x, axis=0) > 0):
        raise ValueError('PCA membutuhkan minimal dua rekaman dan dua fitur dengan variasi.')
    model = PCA(svd_solver='full')
    score = model.fit_transform(StandardScaler().fit_transform(x))
    variance = model.explained_variance_ratio_*100
    displayed = frame[['Rekaman','Label','Batch']].assign(PC1=score[:,0], PC2=score[:,1])
    loadings = pd.DataFrame({'Fitur':cols,'PC1':model.components_[0],'PC2':model.components_[1]})
    loadings = loadings.iloc[np.argsort(-np.linalg.norm(loadings[['PC1','PC2']],axis=1))]
    scree = pd.DataFrame({'Komponen':np.arange(1,len(variance)+1),'Variansi (%)':variance,
                          'Kumulatif (%)':np.cumsum(variance)})
    return displayed, loadings, scree


def _class_scores(target, predicted):
    return {'Akurasi':accuracy_score(target,predicted), 'Akurasi seimbang':balanced_accuracy_score(target,predicted)}


def _ridge_scores(target, predicted):
    return {'RMSE':np.sqrt(mean_squared_error(target,predicted)),
            'R²':r2_score(target,predicted) if len(target)>1 else np.nan}


def group_cv(frame, cols, method, opts):
    regression = method == 'ridge'
    targets = [name for name in frame if name.startswith('Target')] if regression else ['Label']
    if not targets:
        raise ValueError('Dataset ini tidak memiliki target numerik yang sesuai.')
    train = frame.dropna(subset=targets) if regression else frame.loc[~frame.Label.isin(LABEL_MISSING)]
    train = train.reset_index(drop=True)
    groups = train.Grup.to_numpy()
    k = min(len(set(groups)), opts.folds)
    if k < 2:
        raise ValueError('Validasi membutuhkan sedikitnya dua grup independen.')
    x = train[cols].to_numpy()
    estimators = {'lda':LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'),
                  'knn':KNeighborsClassifier(n_neighbors=opts.neighbors),
                  'ridge':Ridge(alpha=opts.alpha)}
    model = make_pipeline(StandardScaler(), estimators[method])
    y = train[targets].to_numpy(float) if regression else train.Label.to_numpy(str)
    measure = _ridge_scores if regression else _class_scores
    rng = np.random.default_rng(307)
    predictions, metrics = [], []
    for fold,(tr,te) in enumerate(GroupKFold(n_splits=k).split(x, y, groups), 1):
        if set(groups[tr]) & set(groups[te]):
            raise RuntimeError('Grup latih dan uji beririsan.')
        if not regression and len(set(y[tr])) < 2:
            raise ValueError('Lipatan pelatihan memiliki satu kelas. Pilih data dengan kelas di beberapa grup.')
        if method == 'knn' and len(tr) < opts.neighbors:
            raise ValueError('Jumlah tetangga melebihi data latih.')
        predicted = model.fit(x[tr],y[tr]).predict(x[te])
        shuffled = model.fit(x[tr],y[rng.permutation(tr)]).predict(x[te])
        if regression:
            predicted = np.asarray(predicted).reshape(len(te),len(targets))
            shuffled = np.asarray(shuffled).reshape(len(te),len(targets))
        page = train.iloc[te][['Rekaman','Grup']].assign(Lipatan=fold)
        metrics_row = {'Lipatan':fold, 'Grup latih':len(set(groups[tr])), 'Grup uji':len(set(groups[te]))}
        for j,name in enumerate(targets):
            truth, estimate, reference = (y[te,j], predicted[:,j], shuffled[:,j]) if regression else (y[te],predicted,shuffled)
            page[f'{name} aktual'], page[f'{name} prediksi'] = truth,estimate
            scores = measure(truth,estimate)
            chance = measure(truth,reference)
            metrics.append({**metrics_row,'Target':name,**scores,**{f'Permutasi {m}':v for m,v in chance.items()}})
        predictions.append(page)
    return pd.concat(predictions,ignore_index=True),pd.DataFrame(metrics),targets


def silhouette_ranking(values, label, batches):
    rows = []
    labels = label.to_numpy()
    for name in sorted(set(labels)):
        match = np.flatnonzero(labels == name)
        groups = batches.iloc[match]
        counts = groups.value_counts()
        if len(counts) != 2 or min(counts)<2:
            continue
        scores = silhouette_samples(values[match], groups)
        rows.append({'Bahan':name,'Silhouette':scores.mean(),'Rekaman':len(match)})
    return pd.DataFrame(sorted(rows,key=lambda row: -row['Silhouette']),
                        columns=['Bahan','Silhouette','Rekaman'])


def calibrate_drift(frame, cols, method):
    groups = frame['Grup']
    batches = sorted(set(frame.Batch)-{''})
    if len(batches) != 2:
        raise ValueError('Kompensasi drift membutuhkan kedua batch Calibration.')
    old, new = batches
    group_counts = frame.groupby('Grup').Batch.nunique()
    matched = sorted(group_counts.index[group_counts==2])
    by_level = {}
    for key in matched:
        by_level.setdefault(key.rsplit('/',1)[0], []).append(key)
    fit_groups = {key for group in by_level.values() if len(group)>1 for key in group[:max(1,len(group)//2)]}
    if not fit_groups:
        raise ValueError('Dibutuhkan pasangan kalibrasi bahan dan konsentrasi yang berulang pada kedua batch.')
    fit = frame.loc[groups.isin(fit_groups)]
    evaluate = frame.loc[~groups.isin(fit_groups)].reset_index(drop=True)
    if evaluate.Batch.nunique() != 2 or min(evaluate.Batch.value_counts()) < 2:
        raise ValueError('Subset held-out membutuhkan sedikitnya dua rekaman per batch.')
    stats = fit.groupby(['Grup','Batch'])[cols].mean()
    a = stats.xs(old, level='Batch').to_numpy()
    b = stats.xs(new, level='Batch').to_numpy()
    shift, scale = np.median(a-b,axis=0), np.ones(len(cols))
    if method == 'ratio':
        a_med, b_med = np.median(a, axis=0), np.median(b, axis=0)
        safe = abs(b_med)>1e-12
        scale = np.divide(a_med,b_med,out=np.ones_like(a_med),where=safe)
        shift = np.where(safe,0,shift)
    elif method == 'affine':
        a_mean,b_mean = a.mean(axis=0),b.mean(axis=0)
        denominator = np.sum((b-b_mean)**2,axis=0)
        scale = np.divide(np.sum((a-a_mean)*(b-b_mean),axis=0),denominator,
                          out=np.ones_like(a_mean),where=denominator>1e-20)
        shift = a_mean-scale*b_mean
    reference = fit.loc[fit.Batch==old,cols].to_numpy()
    before = evaluate[cols].to_numpy()
    after = before.copy()
    adjust = evaluate.Batch.to_numpy() == new
    after[adjust] = after[adjust]*scale+shift
    normalizer = StandardScaler().fit(reference)
    before, after = normalizer.transform(before),normalizer.transform(after)
    pca = PCA(n_components=2,svd_solver='full').fit(normalizer.transform(reference))
    result = []
    for data in (before,after):
        points = pca.transform(data)
        result.append(evaluate[['Rekaman','Batch','Label']].assign(PC1=points[:,0],PC2=points[:,1]))
    rank_before = silhouette_ranking(before,evaluate.Label,evaluate.Batch)
    rank_after = silhouette_ranking(after,evaluate.Label,evaluate.Batch)
    rank = rank_before.merge(rank_after,on='Bahan',suffixes=(' sebelum',' sesudah'))
    counts = pd.DataFrame([{'Grup kalibrasi':len(fit_groups),'Grup held-out':evaluate.Grup.nunique(),
                            'Rekaman kalibrasi':len(fit),'Rekaman held-out':len(evaluate)}])
    return result[0],result[1],rank,counts
