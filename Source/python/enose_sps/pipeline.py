"""enose_sps.pipeline -- pipeline DSP terpadu per kanal dan per rekaman.

Urutan default (identik dengan ``enose-dsp::pipeline::process_channel`` di Rust):
    Hampel (hapus spike) -> Butterworth low-pass filtfilt (fase nol)
    -> koreksi baseline -> ekstraksi 9 fitur respons.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from . import dsp as py_dsp
from .backend import HAS_RUST_PYO3, get_backend


@dataclass
class PipelineConfig:
    hampel_k: int = 3
    nsigma: float = 3.0
    cutoff: float = 0.0
    order: int = 4
    n_base: int = 10
    baseline_mode: str = "difference"


def process_channel(
    x,
    fs: float,
    cfg: PipelineConfig | None = None,
    backend: str = "python",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Proses satu kanal sinyal e-nose dan kembalikan (sinyal_terproses, dict_fitur)."""
    if cfg is None:
        cfg = PipelineConfig()
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("process_channel: input harus 1-D tidak kosong")

    if backend == "rust" or (backend == "auto" and HAS_RUST_PYO3):
        be = get_backend("rust")
        return be.process_channel(
            x, fs,
            hampel_k=cfg.hampel_k, nsigma=cfg.nsigma,
            cutoff=cfg.cutoff, order=cfg.order,
            n_base=cfg.n_base, baseline_mode=cfg.baseline_mode,
        )

    be = py_dsp
    y = x.copy()
    if cfg.hampel_k > 0 and len(y) > 2 * cfg.hampel_k:
        y = be.hampel(y, cfg.hampel_k, cfg.nsigma)
    padlen = 3 * (cfg.order + 1)
    if cfg.cutoff > 0.0 and cfg.cutoff < fs / 2.0 and cfg.order > 0 and len(y) > padlen:
        b, a = be.butter(cfg.order, cfg.cutoff, fs, "lowpass")
        y = be.filtfilt(b, a, y)
    y = be.baseline_correct(y, cfg.n_base, cfg.baseline_mode)
    feats = be.response_features(y, 1.0 / fs)
    return y, feats


def process_recording(
    data_2d: np.ndarray,
    channels: list[str],
    fs: float,
    cfg: PipelineConfig | None = None,
    backend: str = "auto",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Proses matriks sinyal (N, C) dan kembalikan (Y_proc, flat_feature_dict)."""
    if cfg is None:
        cfg = PipelineConfig()
    N, C = data_2d.shape
    Y = np.empty((N, C), dtype=np.float64)
    all_feats: Dict[str, float] = {}
    for c, name in enumerate(channels):
        yc, fc = process_channel(data_2d[:, c], fs, cfg, backend=backend)
        Y[:, c] = yc
        for fk, fv in fc.items():
            all_feats[f"{name}__{fk}"] = fv
    return Y, all_feats
