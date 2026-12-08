"""enose_sps.loaders -- pembaca seragam untuk ke-8 dataset e-nose + CSV terpadu.

Aturan kebersihan data:
- Selalu mengabaikan folder ``__MACOSX`` dan berkas berawalan ``._``.
- Tidak melakukan koreksi diam-diam (mis. duplikat & (180,2) di NH3/H2 dipertahankan;
  saturasi <-1000 di calibration ditandai eksplisit di metadata).
- Sumbu independen (waktu / indeks tersimpan / tegangan pemanas / timestamp tak seragam)
  didokumentasikan eksplisit pada ``Recording.meta``.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = ROOT / "raw_data" / "extracted" / "Datasets"

CALIB_CHEM_MAP = {
    "anqi": "ammonia",
    "ben": "benzene",
    "bingtong": "acetone",
    "jiaben": "toluene",
    "jiaquan": "formaldehyde",
    "silvyixi": "tetrachloroethylene",
    "siqingfunan": "tetrahydrofuran",
    "yibingcun": "isopropanol",
    "yichun": "ethanol",
    "yiquan": "acetaldehyde",
    "yisuan": "acetic_acid",
    "yisuanyizhi": "ethyl_acetate",
    "zhengdingan": "n_butylamine",
    "zhengjiwan": "n_hexane",
}

PORK_CHANNELS = ["MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138"]
PORK_ENV = ["Temp", "RH"]


@dataclass
class Recording:
    dataset: str
    name: str
    time: np.ndarray          # sumbu independen (detik / indeks / tegangan V)
    data: np.ndarray          # matriks (N, C) float64
    channels: List[str]
    fs: float                 # Hz (atau sampel/satuan sumbu)
    label: str
    meta: Dict[str, Any] = field(default_factory=dict)


def _is_valid_path(p: Path) -> bool:
    parts = p.parts
    if "__MACOSX" in parts:
        return False
    return not p.name.startswith("._")


def _clean_files(root: Path, pattern: str) -> List[Path]:
    return sorted(p for p in root.rglob(pattern) if p.is_file() and _is_valid_path(p))


# ---------------------------------------------------------------------------
# Format CSV terpadu (kompatibel dengan Rust enose-dsp::io)
# ---------------------------------------------------------------------------
def write_unified_csv(path: Path | str, rec: Recording, time_col: str = "time_s") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_pairs = [
        f"dataset={rec.dataset}",
        f"name={rec.name}",
        f"label={rec.label}",
        f"fs={rec.fs:.10g}",
    ]
    for k in ("axis", "batch", "conc", "commodity", "object_id", "invalid"):
        if k in rec.meta:
            meta_pairs.append(f"{k}={rec.meta[k]}")
    header_line = "# " + "; ".join(meta_pairs) + "\n"
    cols = [time_col] + list(rec.channels)
    df = pd.DataFrame(rec.data, columns=rec.channels)
    df.insert(0, time_col, rec.time)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(header_line)
        df.to_csv(f, index=False, float_format="%.8g")
    return path


def read_unified_csv(path: Path | str) -> Recording:
    path = Path(path)
    meta: Dict[str, Any] = {}
    lines: List[str] = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                for kv in s[1:].split(";"):
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        meta[k.strip()] = v.strip()
            else:
                lines.append(line)
    import io as _io
    df = pd.read_csv(_io.StringIO("".join(lines)))
    time = df.iloc[:, 0].to_numpy(dtype=np.float64)
    channels = list(df.columns[1:])
    data = df.iloc[:, 1:].to_numpy(dtype=np.float64)
    fs = float(meta.get("fs", 1.0))
    return Recording(
        dataset=str(meta.get("dataset", "unknown")),
        name=str(meta.get("name", path.stem)),
        time=time,
        data=data,
        channels=channels,
        fs=fs,
        label=str(meta.get("label", "")),
        meta=meta,
    )


# ---------------------------------------------------------------------------
# 1. Beef cuts (12 potongan, 2220 menit, Ts = 60 s)
# ---------------------------------------------------------------------------
def load_beef(data_root: Path = DEFAULT_DATA_ROOT) -> List[Recording]:
    xlsx = data_root / "Dataset for electronic nose from various beef cuts" / "e-nose_dataset_12_beef_cuts.xlsx"
    xl = pd.ExcelFile(xlsx)
    recs: List[Recording] = []
    for idx, sh in enumerate(xl.sheet_names, start=1):
        df = pd.read_excel(xlsx, sheet_name=sh)
        mq_cols = [c for c in df.columns if str(c).startswith("MQ")]
        minutes = df["Minute"].to_numpy(dtype=np.float64)
        time_s = (minutes - minutes[0]) * 60.0
        recs.append(Recording(
            dataset="beef",
            name=sh.replace(".", "_").replace("-", "_"),
            time=time_s,
            data=df[mq_cols].to_numpy(dtype=np.float64),
            channels=mq_cols,
            fs=1.0 / 60.0,
            label=sh,
            meta={
                "axis": "time_s",
                "sheet_name": sh,
                "sheet_idx": idx,
                "minute": minutes,
                "tvc": df["TVC"].to_numpy(dtype=np.float64),
                "quality_label": df["Label"].to_numpy(dtype=np.int64),
            },
        ))
    return recs


# ---------------------------------------------------------------------------
# 2. Pork adulteration (420 CSV, 7 kelas S000..S100, 8 MQ + Temp, RH)
# ---------------------------------------------------------------------------
def load_pork(data_root: Path = DEFAULT_DATA_ROOT, include_env: bool = False) -> List[Recording]:
    folder = data_root / "The dataset for pork adulteration from electronic nose system" / "Data_Pork_Adulteration"
    files = _clean_files(folder, "*.csv")
    recs: List[Recording] = []
    for f in files:
        m = re.match(r"^(S\d+)_(\d+)\.csv$", f.name)
        if not m:
            continue
        cls, rep = m.group(1), int(m.group(2))
        df = pd.read_csv(f, header=None)
        arr = df.to_numpy(dtype=np.float64)
        n = arr.shape[0]
        if include_env:
            data = arr[:, :10]
            ch = PORK_CHANNELS + PORK_ENV
        else:
            data = arr[:, :8]
            ch = list(PORK_CHANNELS)
        # Paper: 120 s per siklus; 60 baris -> Ts=2 s (fs=0.5 Hz).
        # Untuk berkas 120 baris (S010, S090), simpan fs=0.5 Hz dan catat n_rows=120 untuk audit.
        fs = 0.5
        time_s = np.arange(n, dtype=np.float64) / fs
        recs.append(Recording(
            dataset="pork",
            name=f.stem,
            time=time_s,
            data=data,
            channels=ch,
            fs=fs,
            label=cls,
            meta={
                "axis": "time_s",
                "rep": rep,
                "n_rows": n,
                "temp_mean": float(np.mean(arr[:, 8])),
                "rh_mean": float(np.mean(arr[:, 9])),
            },
        ))
    return recs


# ---------------------------------------------------------------------------
# 3. NH3/H2 Gas mixture (35 campuran x 1501 sampel, tanpa timestamp -> indeks)
# ---------------------------------------------------------------------------
def load_nh3h2(data_root: Path = DEFAULT_DATA_ROOT) -> List[Recording]:
    csv_path = data_root / "NH3H2 Gas mixture dataset for Electronic Nose system" / "Private Dataset mix NH3H2.csv"
    df = pd.read_csv(csv_path)
    feat_cols = [f"feature {i}" for i in range(1, 11)]
    ch_names = [f"S{i:02d}" for i in range(1, 11)]
    recs: List[Recording] = []
    # Pertahankan urutan asli file dan 34 duplikat tanpa penghapusan diam-diam
    for lbl, grp in df.groupby("Label", sort=True):
        gas_a = float(grp["Gas A"].iloc[0])
        gas_b = float(grp["Gas B"].iloc[0])
        data = grp[feat_cols].to_numpy(dtype=np.float64)
        idx = np.arange(len(grp), dtype=np.float64)
        recs.append(Recording(
            dataset="nh3h2",
            name=f"mix_{int(lbl):02d}_A{gas_a:g}_B{gas_b:g}",
            time=idx,
            data=data,
            channels=ch_names,
            fs=1.0,  # cycles / stored-sample (bukan Hz)
            label=f"NH3={gas_a:g},H2={gas_b:g}",
            meta={
                "axis": "stored_sample_index",
                "mix_id": int(lbl),
                "gas_a": gas_a,
                "gas_b": gas_b,
                "n_duplicates_in_group": int(grp.duplicated().sum()),
            },
        ))
    return recs


# ---------------------------------------------------------------------------
# 4. Mixed explosives (420 sampel x 6 MOX x 300 s, kanal 0 = suhu dibuang)
# ---------------------------------------------------------------------------
def load_explosives(data_root: Path = DEFAULT_DATA_ROOT) -> List[Recording]:
    folder = data_root / "Mixed explosives dataset" / "mixed_explosives_dataset"
    with h5py.File(folder / "sensors_data_augmented.h5", "r") as h5:
        raw = h5["dataset_1"][:]  # (420, 7, 300)
    labels = (folder / "binary_labels_augmented.txt").read_text(encoding="utf-8").split()
    assert len(labels) == raw.shape[0]
    ch = [f"MOX{i}" for i in range(1, 7)]
    time_s = np.arange(raw.shape[2], dtype=np.float64)
    recs: List[Recording] = []
    for i in range(raw.shape[0]):
        temp = raw[i, 0, :].astype(np.float64)
        mox = raw[i, 1:7, :].T.astype(np.float64)  # (300, 6)
        recs.append(Recording(
            dataset="explosives",
            name=f"exp_{i:03d}_{labels[i]}",
            time=time_s,
            data=mox,
            channels=ch,
            fs=1.0,
            label=labels[i],
            meta={"axis": "time_s", "sample_idx": i, "temp_mean": float(np.mean(temp))},
        ))
    return recs


# ---------------------------------------------------------------------------
# 5. Polymer vapour array / Multi-Task SNN (1 rekaman 3800 x 56, Ts = 30 s)
# ---------------------------------------------------------------------------
def load_polymer(data_root: Path = DEFAULT_DATA_ROOT) -> List[Recording]:
    folder = data_root / "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation"
    xlsx = sorted(p for p in folder.glob("*.xlsx") if _is_valid_path(p))[0]
    df = pd.read_excel(xlsx, sheet_name="Raw Data", header=None)
    ida_row = df.iloc[0].ffill().tolist()
    sen_row = df.iloc[1].tolist()
    channels = [
        f"{str(ida).replace(' ', '').replace('#', '')}_{str(sen).replace(' ', '')}"
        for ida, sen in zip(ida_row, sen_row)
    ]
    data = df.iloc[2:].apply(pd.to_numeric).to_numpy(dtype=np.float64)
    fs = 1.0 / 30.0
    time_s = np.arange(data.shape[0], dtype=np.float64) * 30.0
    return [Recording(
        dataset="polymer",
        name="polymer_array_56ch",
        time=time_s,
        data=data,
        channels=channels,
        fs=fs,
        label="continuous_47cycles",
        meta={"axis": "time_s", "dt_s": 30.0, "cycle_samples": 80, "n_full_cycles": data.shape[0] // 80},
    )]


# ---------------------------------------------------------------------------
# 6. Staircase thermal modulation OB (99 bau x 30 MOS x 15 tegangan pemanas)
# ---------------------------------------------------------------------------
def load_staircase(data_root: Path = DEFAULT_DATA_ROOT) -> List[Recording]:
    folder = data_root / "Staircase thermal modulation artificial OB dataset"
    X = pd.read_excel(folder / "data.xlsx", header=None).to_numpy(dtype=np.float64)  # (99, 450)
    y = pd.read_excel(folder / "label.xlsx", header=None)[0].to_numpy(dtype=np.int64)
    voltages = np.round(2.6 + 0.2 * np.arange(15), 2)
    channels = [f"S{i:02d}" for i in range(1, 31)]
    recs: List[Recording] = []
    for i in range(X.shape[0]):
        # Urutan dokumentasi: 15 elemen pertama = sensor 1 (2.6..5.4 V), dst.
        mat = X[i].reshape(30, 15).T  # (15, 30)
        recs.append(Recording(
            dataset="staircase",
            name=f"ob_{i:02d}_class{int(y[i]):02d}",
            time=voltages.copy(),
            data=mat,
            channels=channels,
            fs=5.0,  # 5 langkah per volt (dV = 0.2 V), bukan Hz
            label=f"odor_{int(y[i]):02d}",
            meta={"axis": "heater_voltage_V", "odor_class": int(y[i]), "sample_idx": i, "dV": 0.2},
        ))
    return recs


# ---------------------------------------------------------------------------
# 7. Calibration chemicals (419 TXT, 2 batch, 39 gas + 7 env, Ts = 1 s)
# ---------------------------------------------------------------------------
def load_calibration(data_root: Path = DEFAULT_DATA_ROOT, include_env: bool = False) -> List[Recording]:
    folder = (
        data_root
        / "Calibration chemicals selection for electronic noses based on Silhouette coefficient"
        / "data"
        / "dataset"
    )
    files = _clean_files(folder, "*.txt")
    gas_cols = [f"G{i:02d}" for i in range(1, 40)]
    env_cols = [f"Env{i}" for i in range(1, 8)]
    recs: List[Recording] = []
    pat = re.compile(r"^(\d{8})-([a-z]+)-(\d+)-?ppm-(\d+)\.txt$", re.IGNORECASE)
    for f in files:
        batch_dir = f.parent.name  # jiaozhun (Batch 1 Dec21/Jan22) | jiaozhdf (Batch 2 Apr22)
        batch = "batch1_Dec2021" if batch_dir == "jiaozhun" else "batch2_Apr2022"
        m = pat.match(f.name)
        if not m:
            continue
        date_str, chem_cn, conc_str, rep_str = m.groups()
        chem_en = CALIB_CHEM_MAP.get(chem_cn.lower(), chem_cn.lower())
        df = pd.read_csv(f, sep=r"\s+", header=None, encoding="latin1")
        env = df.iloc[:, 5:12].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        gas = df.iloc[:, 12:51].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        frac_sat = float(np.mean(gas < -1000.0))
        n_neg = int(np.sum(gas < -1000.0))
        sah_frac = float(np.mean(np.diff(gas, axis=0) == 0.0))
        is_invalid = frac_sat > 0.01  # aturan audit: >1% saturasi = tidak valid
        data = np.hstack([gas, env]) if include_env else gas
        ch = (gas_cols + env_cols) if include_env else gas_cols
        time_s = np.arange(len(df), dtype=np.float64)
        recs.append(Recording(
            dataset="calibration",
            name=f"{batch_dir}_{f.stem}",
            time=time_s,
            data=data,
            channels=ch,
            fs=1.0,
            label=chem_en,
            meta={
                "axis": "time_s",
                "batch": batch,
                "batch_dir": batch_dir,
                "date": date_str,
                "chem_pinyin": chem_cn.lower(),
                "conc": f"{conc_str}ppm",
                "conc_ppm": int(conc_str),
                "rep": int(rep_str),
                "filename_quirk": "-ppm-" in f.name,
                "frac_lt_neg1000": frac_sat,
                "count_lt_neg1000": n_neg,
                "sah_frac": sah_frac,
                "invalid": is_invalid,
            },
        ))
    return recs


# ---------------------------------------------------------------------------
# 8. Fruit/Vegetable quality (40 CSV, 10 komoditas, 3 gas + 6 kanal NIR)
#    Audit ketat: pisahkan objek, simpan timestamp UTC asli, JANGAN interpolasi lintas objek
# ---------------------------------------------------------------------------
def load_fruit_raw_tables(data_root: Path = DEFAULT_DATA_ROOT) -> List[Dict[str, Any]]:
    """Kembalikan daftar 40 tabel teraudit (per komoditas & sensor) tanpa interpolasi lintas objek."""
    folder = (
        data_root
        / "MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables"
        / "Dataset"
    )
    files = _clean_files(folder, "*.csv")
    tables: List[Dict[str, Any]] = []
    for f in files:
        category = f.parent.parent.name  # Fruits / Vegetables
        commodity = f.parent.name
        sensor = f.stem.split("-")[0].lower()  # as7263 / mq135 / mq4 / tgs2602
        df = pd.read_csv(f)
        df.columns = [str(c).strip() for c in df.columns]
        ts = pd.to_datetime(df["created_at"], utc=True)
        # Audit keberadaan kolom label (temuan nyata: Mango NIR memakai 'level';
        # Strawberry NIR & Carrot MQ4 tidak memiliki kolom label!)
        if "label" in df.columns:
            label_col = "label"
            labels = df["label"].fillna("MISSING_LABEL").astype(str).str.strip()
        elif "level" in df.columns:
            label_col = "level"
            labels = df["level"].fillna("MISSING_LABEL").astype(str).str.strip()
        else:
            label_col = "MISSING"
            labels = pd.Series(["MISSING_LABEL"] * len(df), index=df.index)
        # Pisah object_id dan payload numerik
        parts = df["value"].astype(str).str.split(":", n=1, expand=True)
        if parts.shape[1] == 1:
            obj_ids = pd.Series(["unknown"] * len(df), index=df.index)
            payload = parts[0].str.strip()
        else:
            obj_ids = parts[0].str.strip()
            payload = parts[1].fillna("").str.strip()
        if sensor == "as7263":
            # 6 nilai NIR diberi nama channel_1..channel_6 (tidak mengarang panjang gelombang)
            vals = payload.str.split(",", expand=True).apply(pd.to_numeric, errors="coerce")
            vals.columns = [f"NIR_ch{i}" for i in range(1, vals.shape[1] + 1)]
        else:
            vals = pd.DataFrame({sensor.upper(): pd.to_numeric(payload, errors="coerce")})
        out_df = pd.concat([
            pd.DataFrame({
                "id": df["id"],
                "object_id": obj_ids,
                "timestamp": ts,
                "label": labels,
            }),
            vals,
        ], axis=1)
        tables.append({
            "path": f,
            "category": category,
            "commodity": commodity,
            "sensor": sensor,
            "label_col": label_col,
            "df": out_df,
        })
    return tables


def load_fruit(data_root: Path = DEFAULT_DATA_ROOT) -> List[Recording]:
    """Muat rekaman per objek (gas MQ4/MQ135/TGS2602 & NIR) dengan sumbu waktu tak seragam asli.

    Untuk representasi seragam di CSV terpadu, tiap objek memakai timestamp relatif (detik)
    dari sensor MQ135 (atau gas utama) tanpa interpolasi lintas objek; ``fs`` diisi median
    laju dalam sesi (<600 s) dan ditandai ``axis=irregular_time_s``.
    """
    tables = load_fruit_raw_tables(data_root)
    by_comm: Dict[str, Dict[str, pd.DataFrame]] = {}
    for item in tables:
        by_comm.setdefault(item["commodity"], {})[item["sensor"]] = item["df"]

    recs: List[Recording] = []
    for comm, smap in sorted(by_comm.items()):
        # Ambil objek dari mq135 (atau sensor gas pertama)
        ref_sensor = "mq135" if "mq135" in smap else sorted(smap.keys())[0]
        ref_df = smap[ref_sensor]
        for obj_id, grp in ref_df.groupby("object_id", sort=True):
            g = grp.sort_values("timestamp").reset_index(drop=True)
            t0 = g["timestamp"].iloc[0]
            t_s = (g["timestamp"] - t0).dt.total_seconds().to_numpy(dtype=np.float64)
            dt = np.diff(t_s)
            dt_short = dt[(dt > 0) & (dt < 600)]
            fs_med = float(1.0 / np.median(dt_short)) if len(dt_short) else 0.0
            val_col = [c for c in g.columns if c not in ("id", "object_id", "timestamp", "label")][0]
            lbl_mode = str(g["label"].mode().iloc[0]) if len(g) else "unknown"
            recs.append(Recording(
                dataset="fruit",
                name=f"{comm.lower()}_{obj_id}_{ref_sensor}",
                time=t_s,
                data=g[[val_col]].to_numpy(dtype=np.float64),
                channels=[val_col],
                fs=fs_med,
                label=lbl_mode,
                meta={
                    "axis": "irregular_time_s",
                    "commodity": comm,
                    "object_id": obj_id,
                    "sensor": ref_sensor,
                    "dt_min_s": float(dt.min()) if len(dt) else 0.0,
                    "dt_median_s": float(np.median(dt)) if len(dt) else 0.0,
                    "dt_max_s": float(dt.max()) if len(dt) else 0.0,
                },
            ))
    return recs
