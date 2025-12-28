import numpy as np
import matplotlib.pyplot as plt
import pywt


def morlet_opt(
    df,
    fs: float = 30.0,
    resolution_bands=None,
    space: str = "lin",
    out: str = "abs",
    wavelet: str = "cmor",
    cmor_bandwidth: float = 1.5,
    cmor_center: float = 1.0,
    lowfreq_correction: bool = False,
    v0: float = 5.0,
    return_freqs: bool = False      # ★ 추가: 기본값 False
):
    """
    Morlet/CMOR CWT + (옵션) 저주파 보정
    return_freqs=False → (N, C×K)
    return_freqs=True  → ((N, C×K), freqs)
    """
    X = df.values if hasattr(df, "values") else np.asarray(df)
    X = np.asarray(X, dtype=float)
    N, C = X.shape

    if resolution_bands is None:
        resolution_bands = [(1.0, min(fs/2.0, 15.0), 30)]

    target_freqs = []
    for fmin, fmax, n in resolution_bands:
        n = int(n)
        if space == "lin":
            freqs = np.linspace(fmin, fmax, n)
        elif space == "log":
            freqs = np.logspace(np.log10(fmin), np.log10(fmax), n)
        target_freqs.extend(freqs)

    freqs = np.sort(np.unique(np.asarray(target_freqs, dtype=float)))
    K = len(freqs)
    if K == 0:
        raise ValueError("No frequencies generated.")

    dt = 1.0 / fs

    if wavelet.lower() == "morl":
        wname = "morl"
    elif wavelet.lower() == "cmor":
        wname = f"cmor{cmor_bandwidth}-{cmor_center}"
    else:
        raise ValueError("wavelet must be 'morl' or 'cmor'")

    fc = pywt.central_frequency(wname)
    scales = fc / (freqs * dt)

    if lowfreq_correction:
        Ccorr = (np.pi**(-0.25)) / np.sqrt(2.0*scales) * np.exp(
            0.25 * (v0 - np.sqrt(v0**2 + 2.0))**2
        )
    else:
        Ccorr = None

    feats = np.empty((N, C * K), dtype=np.float32)
    for m in range(C):
        coef, _ = pywt.cwt(X[:, m], scales, wname, sampling_period=dt)
        mag = np.abs(coef)
        if out == "abs":
            Y = mag
            if lowfreq_correction:
                Y = Y / Ccorr[:, None]
        elif out == "power":
            Y = mag**2
            if lowfreq_correction:
                Y = Y / Ccorr[:, None]
        else:
            raise ValueError("out must be 'abs' or 'power'")

        for i in range(K):
            feats[:, i*C + m] = Y[i, :].astype(np.float32)

    # 반환 형태 옵션
    if return_freqs:
        return feats, freqs
    else:
        return feats

import numpy as np
import matplotlib.pyplot as plt

def plot_wavelet(
    df,
    fs: float = 30.0,

    # ---- wavelet settings ----
    resolution_bands=None,
    bands_preset: str | None = "medium",
    fmin: float = 1.0,
    fmax: float | None = None,
    n_total_freqs: int = 60,
    space: str = "lin",
    out: str = "abs",
    wavelet: str = "cmor",
    cmor_bandwidth: float = 1.5,
    cmor_center: float = 1.0,
    lowfreq_correction: bool = False,
    v0: float = 5.0,

    # ---- plot options ----
    mode: str = "loghist",          # "hist" | "loghist" | "box" | "summary" | "heatmap"
    channels=None,
    freqs_to_plot=None,
    n_freqs_to_plot: int = 6,
    bins: int = 80,
    density: bool = True,
    clip_quantiles=(0.0, 0.995),
    log_eps: float = 1e-9,
    figsize=None,
    title: str | None = None,
    show: bool = True,
    return_data: bool = False,

    # ---- heatmap options ----
    heatmap_stat: str = "mean",     # "mean" | "median"
    heatmap_log: bool = True,       # True면 log10(feat+eps)로 그리기
    heatmap_time_downsample: int = 1,  # 1이면 그대로, 2면 시간축 1/2로 다운샘플
    heatmap_aspect: str = "auto",
):
    """
    morlet_opt()를 내부에서 호출하고 wavelet feature들의 분포/요약/heatmap을 그림.
    heatmap: (freq x time)로, 선택한 채널들의 feature를 통계(평균/중앙값)로 합쳐 시각화.
    """

    if fmax is None:
        fmax = min(fs / 2.0, 15.0)

    def _make_bands(preset: str, fmin: float, fmax: float, n_total: int):
        preset = (preset or "").lower()
        if preset in ("none", ""):
            return [(fmin, fmax, int(n_total))]
        if preset in ("coarse", "c"):
            n1 = int(round(n_total * 0.45))
            n2 = max(5, n_total - n1)
            split = fmin + (fmax - fmin) * 0.45
            return [(fmin, split, n1), (split, fmax, n2)]
        if preset in ("medium", "m"):
            n1 = int(round(n_total * 0.35))
            n2 = int(round(n_total * 0.45))
            n3 = max(5, n_total - n1 - n2)
            s1 = fmin + (fmax - fmin) * 0.33
            s2 = fmin + (fmax - fmin) * 0.70
            return [(fmin, s1, n1), (s1, s2, n2), (s2, fmax, n3)]
        if preset in ("fine", "f"):
            edges = np.linspace(fmin, fmax, 6)
            weights = np.array([0.26, 0.22, 0.20, 0.18, 0.14], dtype=float)
            counts = np.maximum(4, np.round(weights / weights.sum() * n_total).astype(int))
            diff = n_total - counts.sum()
            if diff != 0:
                counts[np.argmax(counts)] += diff
            return [(float(edges[i]), float(edges[i+1]), int(counts[i])) for i in range(5)]
        raise ValueError("bands_preset must be one of: None/'none', 'coarse', 'medium', 'fine'")

    if resolution_bands is None:
        resolution_bands_used = _make_bands(bands_preset, float(fmin), float(fmax), int(n_total_freqs))
    else:
        # (튜플 하나만 들어오면 리스트로 감싸주기)
        if isinstance(resolution_bands, tuple):
            resolution_bands_used = [resolution_bands]
        else:
            resolution_bands_used = resolution_bands

    # ---- morlet_opt 실행 ----
    feats, freqs = morlet_opt(
        df,
        fs=fs,
        resolution_bands=resolution_bands_used,
        space=space,
        out=out,
        wavelet=wavelet,
        cmor_bandwidth=cmor_bandwidth,
        cmor_center=cmor_center,
        lowfreq_correction=lowfreq_correction,
        v0=v0,
        return_freqs=True,
    )

    X = df.values if hasattr(df, "values") else np.asarray(df)
    X = np.asarray(X, dtype=float)
    N, C = X.shape
    K = len(freqs)
    if feats.shape != (N, C * K):
        raise ValueError(f"Unexpected feats shape {feats.shape}. Expected {(N, C*K)}")

    feats_3d = feats.reshape(N, K, C)  # (time, freq, channel)

    # ---- 채널 선택 ----
    if channels is None:
        ch_idx = list(range(C))
    elif isinstance(channels, (int, np.integer)):
        ch_idx = [int(channels)]
    else:
        ch_idx = [int(c) for c in channels]
    for c in ch_idx:
        if c < 0 or c >= C:
            raise ValueError(f"channel index out of range: {c} (C={C})")

    # ---- 공통: clip ----
    lo_q, hi_q = clip_quantiles
    if not (0.0 <= lo_q < 1.0 and 0.0 < hi_q <= 1.0 and lo_q < hi_q):
        raise ValueError("clip_quantiles must satisfy 0<=lo<hi<=1")

    def _clip(arr):
        if (lo_q > 0.0) or (hi_q < 1.0):
            lo = np.quantile(arr, lo_q)
            hi = np.quantile(arr, hi_q)
            return np.clip(arr, lo, hi)
        return arr

    if title is None:
        title = (
            f"Wavelet feature ({wavelet}, out={out}, fs={fs}Hz)\n"
            f"bands={resolution_bands_used}"
        )

    # =========================
    #  HEATMAP 모드 추가
    # =========================
    if mode == "heatmap":
        # 선택 채널만 사용: (N,K,nCsel)
        A = feats_3d[:, :, ch_idx].astype(float)

        # heatmap_log 적용
        if heatmap_log:
            A = np.log10(A + log_eps)

        # clip(시각화 안정)
        A = _clip(A)

        # 채널 통계로 합치기 -> (N,K)
        if heatmap_stat == "mean":
            H = A.mean(axis=2)
        elif heatmap_stat == "median":
            H = np.median(A, axis=2)
        else:
            raise ValueError("heatmap_stat must be 'mean' or 'median'")

        # 시간 다운샘플
        ds = int(max(1, heatmap_time_downsample))
        if ds > 1:
            H = H[::ds, :]

        # (freq x time)로 imshow하려면 transpose -> (K, N_ds)
        img = H.T

        if figsize is None:
            figsize = (12, 5)

        plt.figure(figsize=figsize)
        plt.imshow(img, origin="lower", aspect=heatmap_aspect)

        plt.xlabel(f"Time index (downsample={ds})")
        plt.ylabel("Frequency (Hz)")
        # y축 tick을 Hz로 표시 (너무 많으면 자동으로 줄임)
        max_ticks = 10
        if K <= max_ticks:
            yticks = np.arange(K)
        else:
            yticks = np.linspace(0, K-1, max_ticks).round().astype(int)
        plt.yticks(yticks, [f"{freqs[i]:.3g}" for i in yticks])

        plt.title(title + f"\nheatmap: stat={heatmap_stat}, log={heatmap_log}, channels={ch_idx}")
        plt.colorbar(label=("log10(feat+eps)" if heatmap_log else "feat"))

        plt.tight_layout()
        if show:
            plt.show()

        if return_data:
            return feats_3d, freqs, resolution_bands_used
        return None

    # -------------------------
    # 아래는 기존 모드들 (hist/loghist/box/summary)
    # -------------------------
    def _pick_freq_indices(freqs_arr, freqs_to_plot, n_pick):
        if freqs_to_plot is None:
            idx = np.linspace(0, len(freqs_arr) - 1, n_pick).round().astype(int)
            return np.unique(idx).tolist()
        if isinstance(freqs_to_plot, (int, np.integer)):
            return [int(freqs_to_plot)]
        if isinstance(freqs_to_plot, float):
            return [int(np.argmin(np.abs(freqs_arr - freqs_to_plot)))]
        out_idx = []
        for v in freqs_to_plot:
            if isinstance(v, (int, np.integer)):
                out_idx.append(int(v))
            else:
                out_idx.append(int(np.argmin(np.abs(freqs_arr - float(v)))))
        out_idx = [i for i in out_idx if 0 <= i < len(freqs_arr)]
        out_idx = list(dict.fromkeys(out_idx))
        return out_idx

    if mode not in ("hist", "loghist", "box", "summary"):
        raise ValueError("mode must be one of: 'hist', 'loghist', 'box', 'summary', 'heatmap'")

    f_idx = _pick_freq_indices(freqs, freqs_to_plot, n_freqs_to_plot)
    if len(f_idx) == 0:
        raise ValueError("No frequency indices selected.")

    data = feats_3d[:, f_idx, :][:, :, ch_idx].astype(float)  # (N, nF, nCsel)
    data = _clip(data)

    nF = len(f_idx)
    nCsel = len(ch_idx)

    if figsize is None:
        if mode in ("hist", "loghist"):
            figsize = (min(18, 4 * nF), max(3.2, 3.0 * nCsel))
        elif mode == "box":
            figsize = (min(18, 1.3 * nF + 6), 4.8)
        else:
            figsize = (10, 4.8)

    plt.figure(figsize=figsize)

    if mode in ("hist", "loghist"):
        for ri, c in enumerate(ch_idx):
            for ci, fi in enumerate(f_idx):
                ax = plt.subplot(nCsel, nF, ri * nF + ci + 1)
                v = data[:, ci, ri]
                if mode == "loghist":
                    v = np.log10(v + log_eps)
                ax.hist(v, bins=bins, density=density)
                ax.set_title(f"ch {c}, f≈{freqs[fi]:.3g} Hz")
                if ri == nCsel - 1:
                    ax.set_xlabel("log10(feat+eps)" if mode == "loghist" else "feat")
                if ci == 0:
                    ax.set_ylabel("density" if density else "count")
        plt.suptitle(title, y=1.02)
        plt.tight_layout()

    elif mode == "box":
        box_data = [data[:, ci, :].reshape(-1) for ci in range(nF)]
        plt.boxplot(box_data, showfliers=False)
        plt.xticks(range(1, nF + 1), [f"{freqs[fi]:.3g}" for fi in f_idx])
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Feature value")
        plt.title(title)
        plt.tight_layout()

    elif mode == "summary":
        full = feats_3d[:, :, ch_idx].astype(float)  # (N,K,nCsel)
        flat = full.reshape(-1, K)
        flat = _clip(flat)
        med = np.median(flat, axis=0)
        q25 = np.quantile(flat, 0.25, axis=0)
        q75 = np.quantile(flat, 0.75, axis=0)
        mean = np.mean(flat, axis=0)

        plt.plot(freqs, med, label="median")
        plt.plot(freqs, mean, label="mean")
        plt.plot(freqs, q25, label="q25")
        plt.plot(freqs, q75, label="q75")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Feature value")
        plt.title(title + f"\n(summary over channels={ch_idx})")
        plt.legend()
        plt.tight_layout()

    if show:
        plt.show()

    if return_data:
        return feats_3d, freqs, resolution_bands_used
    return None

'''
bands = [(1, 4, 20), (4, 10, 30), (10, 15, 15)]  # (fmin, fmax, n_points)
plot_wavelet(df, fs=30, resolution_bands=bands, out="abs", mode="hist", channels=[0,1])

plot_wavelet(df, fs=30, out="power", bands_preset="fine", mode="summary")

bands = [(1, 10, 30)]
plot_wavelet(df, fs=30, resolution_bands=bands, mode="heatmap", channels=[0,1])

'''