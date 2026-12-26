#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""demo_clips.py — 为「演示台」挑选可视化用的真实信号片段。

只读 runs/ 里已缓存的窗张量与 TUAB 原始目录树（只读文件名，不读 EDF 内容），
输出：docs/analagent/mockups/clips/<name>.json（供 GUI 回放）+ <name>.png（预览）。
不做任何训练/评测，不写 runs/、metrics/、figures/。

用法：.venv-dl/bin/python tools/demo_clips.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/analagent/mockups/clips"
TUAB_ROOT = Path("/home/argonaut/DataDisk/Abnormal/TUAB/edf")

BIP16 = ["Fp1-F7", "F7-T3", "T3-T5", "T5-O1", "Fp2-F8", "F8-T4", "T4-T6", "T6-O2",
         "Fp1-F3", "F3-C3", "C3-P3", "P3-O1", "Fp2-F4", "F4-C4", "C4-P4", "P4-O2"]
TUSL_CH = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
           "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ"]
HMC_CH = ["F4-M1", "C4-M1", "O2-M1", "C3-M2"]
HMC_CLS = {0: "W 清醒", 1: "N1 浅睡", 2: "N2 浅睡", 3: "N3 深睡", 4: "R 快速眼动"}
# GUI 里只显示这几条，避免 16/19 条挤成"电线墙"
TUAB_SHOW = [0, 2, 4, 6, 9, 14]     # Fp1-F7, T3-T5, Fp2-F8, T4-T6, F3-C3, C4-P4
TUSL_SHOW = [2, 4, 6, 8, 3, 5]      # F3, C3, P3, O1, F4, C4
TUSL_CLS = {0: "bckg 背景", 1: "slow 慢波", 2: "seiz 发作"}


def bandpass(x: np.ndarray, fs: float, lo: float = 0.5, hi: float = 40.0) -> np.ndarray:
    sos = butter(2, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x.astype(np.float64), axis=-1).astype(np.float32)


def rel_power(x: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    """x: (N, C, T) → 每窗口 [lo,hi] Hz 功率占 0.5–40 Hz 总功率的比例。"""
    n = x.shape[0]
    f = np.fft.rfftfreq(x.shape[-1], 1 / fs)
    p = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    tot = p[:, :, (f >= 0.5) & (f <= 40)].sum(axis=-1) + 1e-12
    sub = p[:, :, (f >= lo) & (f <= hi)].sum(axis=-1)
    return (sub / tot).mean(axis=1)


def clean_score(x: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    """先按「干净度」筛窗（幅度不爆、漂移不大），再按目标频段相对功率排序。"""
    xf = bandpass(x, fs)
    amp = np.percentile(np.abs(xf), 95, axis=-1).mean(axis=1)
    drift = np.ptp(x, axis=-1).mean(axis=1)
    ok = (amp > 1e-3) & (amp < 5 * np.median(amp) + 1e-9) & (drift < 40 * amp + 1e-9)
    score = rel_power(xf, fs, lo, hi)
    score[~ok] = -1.0
    return score


def decimate(x: np.ndarray, n: int = 700) -> np.ndarray:
    """按桶保留绝对值最大的样本，保留尖波形态。x: (C, T) -> (C, n)"""
    c, t = x.shape
    if t <= n:
        return x.astype(np.float32)
    edges = np.linspace(0, t, n + 1).astype(int)
    out = np.empty((c, n), dtype=np.float32)
    for i in range(n):
        a, b = edges[i], max(edges[i] + 1, edges[i + 1])
        seg = x[:, a:b]
        out[:, i] = seg[np.arange(c), np.abs(seg).argmax(axis=1)]
    return out


def render(path: Path, traces: np.ndarray, chans, title: str, sub: str) -> None:
    c, n = traces.shape
    xf = bandpass(traces, 200.0)
    scale = float(np.median(np.percentile(np.abs(xf), 90, axis=1))) + 1e-9
    norm = np.clip(xf / scale * 0.42, -1.1, 1.1)
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#070d18")
    t = np.linspace(0, 1, n)
    for i in range(c):
        ax.plot(t, norm[c - 1 - i] + (c - 1 - i), color="#6f9ad8", lw=0.6)
        ax.text(-0.008, c - 1 - i, chans[i], ha="right", va="center",
                fontsize=6.5, color="#7f93b5")
    ax.set_xlim(-0.01, 1)
    ax.set_ylim(-0.7, c - 0.3)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "¼", "½", "¾", "末"], fontsize=7, color="#5d6a88")
    for s in ax.spines.values():
        s.set_color("#1d2942")
    ax.tick_params(colors="#5d6a88", length=2)
    ax.set_title(title, color="#dfe8f7", fontsize=9.5, loc="left", pad=8)
    ax.text(1.0, 1.045, sub, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color="#6f83a6")
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_clip(name: str, traces: np.ndarray, chans, sfreq: float, dur: float,
              dataset: str, task: str, label: str, source: dict,
              show=None, verdict: str = "", en: str = "", ba: float = 0.0,
              kappa: float = 0.0, judges: str = "") -> dict:
    idx = list(show) if show is not None else list(range(len(chans)))
    tr = bandpass(traces[idx], sfreq)
    scale = float(np.percentile(np.abs(tr), 99)) + 1e-9
    dec = decimate(np.clip(tr / scale, -1.6, 1.6), 700)
    meta = {
        "id": name, "dataset": dataset, "task": task, "label": label,
        "sfreq": sfreq, "duration_s": dur,
        "channels": [chans[i] for i in idx],
        "n_channels_total": len(chans),
        "traces": [[round(float(v), 3) for v in row] for row in dec],
        "verdict": {"zh": verdict, "en": en, "ba": ba, "kappa": kappa, "judges": judges},
        "source": source,
    }
    (OUT / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False))
    return meta


def tuab_label_map() -> dict:
    """stem -> normal|abnormal（只列目录，不读 EDF）。"""
    m = {}
    for split in ("train", "eval"):
        for lab in ("normal", "abnormal"):
            d = TUAB_ROOT / split / lab
            if not d.is_dir():
                continue
            for f in d.rglob("*.edf"):
                m[f.stem] = lab
    return m


def pick_tuab(label: str, k: int = 3, max_files: int = 45, seed: int = 7):
    wins = ROOT / "runs/exp275-dl-tuab-windows-20261119/wins"
    lm = tuab_label_map()
    stems = [s for s, l in lm.items() if l == label and (wins / f"{s}.win.npy").exists()]
    rng = np.random.default_rng(seed)
    stems = list(rng.permutation(sorted(stems))[:max_files])
    best = None
    for s in stems:
        x = np.asarray(np.load(wins / f"{s}.win.npy", mmap_mode="r"), dtype=np.float32)
        sc = clean_score(x, 200.0, 1.0, 8.0)
        i = int(np.argmax(sc))
        if sc[i] < 0:
            continue
        if best is None or sc[i] > best[0]:
            best = (float(sc[i]), s, int(x.shape[0]), i, x[i])
    return best, len(stems)


def pick_indexed(index_path: str, y_val: int, seg_dir: str, seed: int = 3, topk: int = 3):
    z = np.load(ROOT / index_path, allow_pickle=True)
    y = z["y"]
    files = z["file_win_files"]
    idx = np.where(y == y_val)[0]
    rng = np.random.default_rng(seed)
    idx = idx[rng.permutation(len(idx))[:topk]]
    best = None
    for i in idx:
        x = np.squeeze(np.load(ROOT / str(files[i]))).astype(np.float32)
        sc = float(clean_score(x[None], 200.0, 3.0, 20.0)[0])
        if best is None or sc > best[0]:
            best = (sc, i, x.astype(np.float32))
    return best


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    clips = []

    # ---- TUAB：异常 / 正常（10 s，16 双极；只显示 6 条）----
    for label, verdict, en, note in (
        ("abnormal", "异常", "ABNORMAL", "命中 3 条异常判据"),
        ("normal", "正常", "NORMAL", "异常判据均未命中"),
    ):
        (sc, stem, nwin, wi, x), n = pick_tuab(label)
        name = f"tuab-{label}"
        render(OUT / f"{name}.png", x, BIP16,
               f"TUAB · {label} · 10 s · 16 导联双极",
               f"{stem}.edf  第 {wi}/{nwin} 窗")
        clips.append(save_clip(
            name, x, BIP16, 200.0, 10.0, "TUAB", "异常 / 正常（二分类）", label,
            {"edf": f"{stem}.edf", "window": wi, "n_windows": nwin,
             "source": "runs/exp275-dl-tuab-windows-20261119",
             "protocol": "16 双极 10 s@200 Hz", "split": "official"},
            show=TUAB_SHOW, verdict=verdict, en=en, ba=0.8461, judges=note))
        print("TUAB", name, stem, "win", wi, "score", round(sc, 3))

    # ---- TUSL：发作 / 背景（10 s，19 导；只显示 6 条）----
    for yv, tag in ((2, "seiz"), (0, "bckg")):
        sc, i, x = pick_indexed("runs/exp291-dl-tusl-20261119/index.npz", yv, "")
        z = np.load(ROOT / "runs/exp291-dl-tusl-20261119/index.npz", allow_pickle=True)
        group = str(z["group"][i])
        name = f"tusl-{tag}"
        render(OUT / f"{name}.png", x, TUSL_CH,
               f"TUSL · {TUSL_CLS[yv]} · 10 s · 19 导联",
               f"患者 {group}  seg_{i:05d}")
        clips.append(save_clip(
            name, x, TUSL_CH, 200.0, 10.0, "TUSL", "背景 / 慢波 / 发作（三分类）",
            TUSL_CLS[yv],
            {"patient": group, "segment": int(i),
             "source": "runs/exp291-dl-tusl-20261119"},
            show=TUSL_SHOW, verdict={"seiz": "发作", "bckg": "背景"}[tag],
            en=tag.upper(), ba=0.6718,
            judges="命中 3 条发作判据" if tag == "seiz" else "未命中发作判据"))
        print("TUSL", name, group, "seg", i, "score", round(sc, 3))

    # ---- HMC：深睡 / REM（30 s，4 导，全显示）----
    z = np.load(ROOT / "runs/exp280-dl-hmc-windows-20261119/index.npz", allow_pickle=True)
    y, unit, files, nwin = z["y"], z["unit"], z["file_win_files"], z["file_nwin"]
    offs = np.concatenate([[0], np.cumsum(nwin)])
    for yv, tag, verdict in ((3, "n3", "深睡 N3"), (4, "rem", "REM")):
        cand = np.where(y == yv)[0]
        rng = np.random.default_rng(11)
        cand = cand[rng.permutation(len(cand))[:4]]
        best = None
        for wi in cand:
            arr = np.load(ROOT / str(files[unit[wi]]), mmap_mode="r")
            local = int(wi - offs[unit[wi]])
            x = np.asarray(arr[local], dtype=np.float32)
            sc = float(clean_score(x[None], 200.0, 0.5, 4.0)[0])
            if best is None or sc > best[0]:
                best = (sc, x, str(files[unit[wi]]), local, str(z["group"][wi]))
        sc, x, fpath, local, group = best
        name = f"hmc-{tag}"
        render(OUT / f"{name}.png", x, HMC_CH,
               f"HMC · {HMC_CLS[yv]} · 30 s · 4 导联",
               f"{group}  第 {local} 个 epoch")
        clips.append(save_clip(
            name, x, HMC_CH, 200.0, 30.0, "HMC", "睡眠五期（W/N1/N2/N3/R）", HMC_CLS[yv],
            {"subject": group, "epoch": local, "file": fpath,
             "source": "runs/exp280-dl-hmc-windows-20261119"},
            show=[0, 1, 2, 3], verdict=verdict, ba=0.7334,
            judges="符合深睡特征（慢波占优）" if tag == "n3" else "符合 REM 特征（低幅混合频率）"))
        print("HMC", name, group, "epoch", local, "score", round(sc, 3))

    js = "window.DEMO_CLIPS = " + json.dumps(clips, ensure_ascii=False) + ";\n"
    (OUT / "clips.js").write_text(js)
    (OUT / "candidates.json").write_text(
        json.dumps([{k: c[k] for k in ("id", "dataset", "label", "verdict")} for c in clips],
                   ensure_ascii=False, indent=1))
    print("wrote", OUT, "|", len(clips), "clips |", len(js) // 1024, "KB js")
    return 0


if __name__ == "__main__":
    sys.exit(main())
