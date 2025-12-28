import os
import numpy as np
import matplotlib
#matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import umap
import hdbscan
from sklearn.metrics import silhouette_score
import re
import pywt
from matplotlib.cm import get_cmap
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objs as go
import plotly.express as px
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA
from matplotlib.colors import LogNorm
from pathlib import Path
from typing import Literal, Union
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import norm

#몰렛 함수 파라미터 조정하기
def cwt_morlet(df, fs=30.0, num=25):

    sampling_period = 1 / fs
    freqs = np.logspace(np.log10(1), np.log10(fs/2), num=num)
    fc = pywt.central_frequency('morl')
    scales = fc / (freqs*sampling_period)

    coeffs = []
    for col in df.columns:
        signal = df[col].values  # 🔧 수정된 부분
        coef, _ = pywt.cwt(signal, scales, 'morl', sampling_period=sampling_period)
        amps = np.abs(coef)
        coeffs.append(amps)

    all_amps = np.vstack(coeffs)
    features = all_amps.T

    return features 
#사용방법
#df = pd.read_csv("data.csv")
#features1 = cwt_morlet(df)

#이거 1부터 15까지 24개로 쪼갠거
def log_morlet(
    df,
    fs=30.0,
    num=24,                 # 밴드 수(20~24 권장)
    fmin=1.0,               # ↔ 1 Hz부터 시작
    fmax_cap=15.0,          # ↔ 15 Hz까지(단, 실제 fmax=min(15, fs/2))
    low_frac=0.75,          # 저주파 비중(1~5 Hz에 밴드의 70~80%)
    fsplit=5.0,             # 저/고 대역 경계
    return_freqs=False      # True면 (features, freqs) 반환
):
    """
    Morlet CWT 기반 스펙트럼 특징.
    - 1~fmax 범위를 로그 스케일로 분할하되 1~5 Hz에 밴드를 더 촘촘히 배치.
    - 진폭은 log1p로 압축(저주파 과지배 완화).
    반환:
      features: (T, C*F)
      (옵션) freqs: (F,)
    """
    sampling_period = 1.0 / fs
    fmax = min(float(fmax_cap), fs / 2.0)
    if fmax <= fmin:
        raise ValueError(f"fmax({fmax:.2f}) must be greater than fmin({fmin:.2f}).")

    # piecewise 로그 분할: 저주파(1~fsplit) 촘촘, 고주파(fsplit~fmax) 성글게
    n_low  = max(2, int(round(num * low_frac)))
    n_high = max(1, num - n_low)
    fsplit = min(max(fsplit, fmin + 1e-9), fmax - 1e-9)

    f_low  = np.logspace(np.log10(fmin),   np.log10(fsplit), num=n_low,  endpoint=False)
    f_high = np.logspace(np.log10(fsplit), np.log10(fmax),   num=n_high, endpoint=True)
    freqs  = np.unique(np.concatenate([f_low, f_high]))

    # Morlet 스케일
    fc = pywt.central_frequency('morl')
    scales = fc / (freqs * sampling_period)

    # 모든 채널 처리 → (C*F, T) → (T, C*F)
    coeffs = []
    for col in df.columns:
        sig = df[col].to_numpy()
        coef, _ = pywt.cwt(sig, scales, 'morl', sampling_period=sampling_period)  # (F,T)
        amps = np.abs(coef)
        amps = np.log1p(amps)   # 큰 에너지 압축 & 작은 대역 상대적 부각
        coeffs.append(amps)

    features = np.vstack(coeffs).T  # (T, C*F)

    return (features, freqs) if return_freqs else features
'''
features = log_morlet(df, fs=30.0, num=24, fmin=0.5, fmax_cap=10.0, low_frac=0.75)
'''



def plot_freq_distribution_from_df(df, fs=30.0, num=20, fmin=1.0, fmax_cap=15.0, use_log1p=True):
    """각 주파수 밴드의 평균 에너지(전체 채널/시간 평균)를 그래프로 표시"""
    sampling_period = 1.0 / fs
    fmax = min(fmax_cap, fs/2.0)
    freqs = np.logspace(np.log10(fmin), np.log10(fmax), num=num)

    fc = pywt.central_frequency('morl')
    scales = fc / (freqs * sampling_period)

    # 모든 채널의 (F x T) 진폭을 합산
    total = np.zeros((num,), dtype=float)
    count_T = 0
    for col in df.columns:
        sig = df[col].to_numpy()
        coef, _ = pywt.cwt(sig, scales, 'morl', sampling_period=sampling_period)  # (F,T)
        amps = np.abs(coef)
        
        if use_log1p:
            amps = np.log1p(amps)
        total += amps.mean(axis=1)      # 시간 평균 → (F,)
        count_T = amps.shape[1]

    prof = total / len(df.columns)       # 채널 평균
    prof = prof / (prof.sum() + 1e-12)   # 분포(합=1)로 정규화

    # ---- Plot ----
    plt.figure(figsize=(6,4))
    plt.plot(freqs, prof, marker='o')
    plt.xscale('log')                    # 로그 축이면 해석 쉬움
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Normalized energy')
    plt.title('Frequency-band energy distribution')
    plt.grid(True, alpha=0.3)
    plt.show()

    return freqs, prof

'''
freqs, prof = plot_freq_distribution_from_df(df, fs=30.0, num=20, fmin=1.0, fmax_cap=15.0, use_log1p=True)
'''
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
'''
features = morlet_opt(df, fs=30.0)

# 2) 주파수도 같이 받을 때
features, freqs = morlet_opt(df, fs=30.0, return_freqs=True)


F = morlet_opt(df, fs=30.0, resolution_bands=[(1, 15, 30)], space='log', out='power')

# 2) 저주파 보정 ON + freqs도 함께 받기
F_corr, freqs = morlet_opt(
    df,
    fs=30.0,
    resolution_bands=[(1, 15, 30)],
    space='log',
    out='power',
    lowfreq_correction=True,  # Appendix C 보정
    v0=5.0,
    return_freqs=True
)

# 3) 복소 Morlet(cmor)로 계산 (위상 쓰진 않지만 파워/진폭 계산은 동일)
F_cmor = morlet_opt(
    df,
    fs=60.0,
    resolution_bands=[(1, 20, 40)],
    space='log',
    out='abs',
    wavelet='cmor',
    cmor_bandwidth=1.5,
    cmor_center=1.0,
    lowfreq_correction=True,
    return_freqs=True
)
'''





def plot_frequency_graph(
    input_data: Union[str, pd.DataFrame],
    *,
    fs: float = 30.0,
    num: int = 40,
    fmin: float = 1.0,
    fmax_cap: float = 15.0,
    mode: Literal["power", "log"] = "power",   # 출력 형태 선택
    v0: float = 5.0,                            # Appendix C 보정용 v0
    title: str = "Frequency-band energy (corrected)",
    normalize: bool = False,                    # True면 주파수축 L1 정규화(형상만 비교용)
    return_values: bool = False                 # (freqs, profile) 반환 여부
):
    """
    CSV/DataFrame -> Morlet CWT -> Appendix C 보정(C(s)) 적용 -> 단일 주파수 프로파일 플롯
    - before/after 비교 없이 '보정된' 결과만 그림.
    - mode="power" : |W|^2 기준(권장, 논문 맥락)
      mode="log"   : log1p(|W|) 기준(시각화 범위 압축)
    """
    # 1) 입력 로드
    if isinstance(input_data, str):
        df = pd.read_csv(input_data)
    elif isinstance(input_data, pd.DataFrame):
        df = input_data
    else:
        raise TypeError("input_data는 CSV 경로(str) 또는 pandas.DataFrame 이어야 합니다.")

    # 2) 주파수/스케일 셋업
    dt = 1.0 / fs
    fmax = min(float(fmax_cap), fs / 2.0)
    if fmax <= fmin:
        raise ValueError(f"fmax({fmax:.3f}) must be greater than fmin({fmin:.3f}).")
    freqs = np.logspace(np.log10(fmin), np.log10(fmax), num=num)   # (F,)
    fc = pywt.central_frequency("morl")
    scales = fc / (freqs * dt)                                     # (F,)

    # 3) Appendix C 보정 인자 C(s) 계산
    C = (np.pi**(-0.25)) / np.sqrt(2.0*scales) * np.exp(
        0.25 * (v0 - np.sqrt(v0**2 + 2.0))**2
    )  # (F,)

    # 4) 채널별 CWT → 보정 → 시간 평균 → 채널 평균
    n_channels = len(df.columns)
    accum = np.zeros_like(freqs, dtype=float)  # (F,)

    for col in df.columns:
        sig = df[col].to_numpy(dtype=float)
        coef, _ = pywt.cwt(sig, scales, "morl", sampling_period=dt)   # (F, T)
        mag = np.abs(coef)                                            # (F, T)

        if mode == "power":
            X = (mag**2) / C[:, None]     # 보정된 power
        elif mode == "log":
            X = np.log1p(mag / C[:, None])  # 보정 후 log1p(진폭)
        else:
            raise ValueError("mode must be 'power' or 'log'")

        accum += X.mean(axis=1)            # 시간 평균 (→ F,)

    profile = accum / max(n_channels, 1)   # 채널 평균

    # (선택) 형상 비교용 정규화
    if normalize:
        s = profile.sum()
        if s > 0:
            profile = profile / s

    # 5) 플롯 (저장 없이 바로 화면에 출력)
    plt.figure(figsize=(8, 4))
    plt.plot(freqs, profile, marker="o", lw=1.6)
    plt.xscale("log")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Mean Wavelet Power (corrected)" if mode=="power"
               else "Mean log-amplitude (corrected)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    if return_values:
        return freqs, profile
    
'''
plot_frequency_graph(
    "normalized_mouse_data.csv",
    fs=30.0, num=40, fmin=1.0, fmax_cap=15.0,
    mode="power",
    v0=5.0,
    save_plot="freq_profile_power_corrected.png",
    normalize=True  # 형상 비교 원하면 켜기
)

'''    


def _morlet_C_from_scales(scales, v0=5.0):
    """
    Berman et al. Appendix C 기반 보정항 C(s).
    scales: (F,)
    """
    s = np.asarray(scales, float)
    return (np.pi**(-0.25)) / np.sqrt(2.0*s) * np.exp(
        0.25 * (v0 - np.sqrt(v0**2 + 2.0))**2
    )

def plot_low_freq_correction(
    df, *,
    fs=30.0, num=40, fmin=1.0, fmax_cap=15.0,
    use_log1p=True, v0=5.0, title="Frequency-band energy (before/after correction)"
):
    """
    각 컬럼(채널) 시계열에 대해 Morlet CWT를 계산하고,
    저주파 보정 C(s) 적용 전/후의 주파수 분포(시간·채널 평균)를 비교 플롯.

    Parameters
    ----------
    df : pandas.DataFrame
        각 컬럼이 하나의 채널 시계열.
    fs : float
        샘플링 주파수(Hz).
    num : int
        주파수 밴드 개수(로그 간격).
    fmin : float
        최저 주파수(Hz).
    fmax_cap : float
        최댓값 캡(Hz). 실제 상한은 min(fmax_cap, fs/2).
    use_log1p : bool
        진폭에 log1p 압축을 적용할지 여부(동적 범위 축소).
    v0 : float
        Morlet 중심주파수 파라미터(논문은 5 사용).
    title : str
        플롯 제목.

    Returns
    -------
    freqs : (F,) ndarray
    prof_before : (F,) ndarray  # 보정 전, L1 정규화
    prof_after  : (F,) ndarray  # 보정 후, L1 정규화
    ratio       : (F,) ndarray  # after / before (합이 1이라 절대량 의미보단 상대 형상 비교용)
    """
    sampling_period = 1.0 / fs
    fmax = min(fmax_cap, fs/2.0)
    freqs = np.logspace(np.log10(fmin), np.log10(fmax), num=num)

    # pywt morl 기준 scale 변환
    fc = pywt.central_frequency('morl')
    scales = fc / (freqs * sampling_period)       # (F,)
    C = _morlet_C_from_scales(scales, v0=v0)      # (F,)

    total_before = np.zeros((num,), dtype=float)
    total_after  = np.zeros((num,), dtype=float)
    n_channels = len(df.columns)

    for col in df.columns:
        sig = df[col].to_numpy()
        coef, _ = pywt.cwt(sig, scales, 'morl', sampling_period=sampling_period)  # (F,T)
        amps = np.abs(coef)               # (F,T) 보정 전
        amps_corr = amps / C[:, None]     # (F,T) 보정 후 (주파수별 스케일 편향 제거)

        if use_log1p:
            amps = np.log1p(amps)
            amps_corr = np.log1p(amps_corr)

        # 시간 평균 → (F,)
        total_before += amps.mean(axis=1)
        total_after  += amps_corr.mean(axis=1)

    # 채널 평균
    prof_before = total_before / max(n_channels, 1)
    prof_after  = total_after  / max(n_channels, 1)

    # 주파수축 L1 정규화(분포 형상만 비교)
    eps = 1e-12
    prof_before = prof_before / (prof_before.sum() + eps)
    prof_after  = prof_after  / (prof_after.sum() + eps)

    ratio = (prof_after + eps) / (prof_before + eps)

    # -------- Plot --------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True,
                                   gridspec_kw={"height_ratios":[3,1]})

    # 상단: 분포 곡선(보정 전/후)
    ax1.plot(freqs, prof_before, marker='o', label='before correction')
    ax1.plot(freqs, prof_after,  marker='o', label='after correction')
    ax1.set_xscale('log')
    ax1.set_ylabel('Normalized energy')
    ax1.set_title(title)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # 하단: after/before 비율
    ax2.plot(freqs, ratio, marker='o')
    ax2.axhline(1.0, ls='--', lw=1)
    ax2.set_xscale('log')
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('ratio')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    return freqs, prof_before, prof_after, ratio

'''
freqs, before, after, ratio = plot_low_freq_correction(
    df, fs=30.0, num=20, fmin=1.0, fmax_cap=15.0, use_log1p=True, v0=5.0
)

'''
def power_after_morlet(W, scales, v0=5.0):
    """
    Morlet 변환 결과 W (T,K,F) 로부터
    Berman식 저주파 보정이 적용된 power S = |W| / C(s)를 계산.

    Parameters
    ----------
    W : np.ndarray
        Morlet CWT 복소 계수, shape (T, K, F)
        (T=시간 프레임 수, K=채널/모드 수, F=주파수 밴드 수)
    scales : array-like, shape (F,)
        각 주파수 밴드에 대응하는 scale 값
    v0 : float
        Morlet 중심주파수 파라미터 (논문은 5 사용)

    Returns
    -------
    S : np.ndarray, shape (T,K,F)
        저주파 보정된 power (amplitude 기반)
    C : np.ndarray, shape (F,)
        보정 상수 C(s)
    """
    s = np.asarray(scales, float)
    C = (np.pi**(-0.25)) / np.sqrt(2.0*s) * np.exp(
        0.25 * (v0 - np.sqrt(v0**2 + 2.0))**2
    )   # (F,)
    S = np.abs(W) / C[None, None, :]   # broadcasting
    return S, C







#파라미터 기본값 조정해보기
def plot_hdbscan(embedding, min_cluster_size=100, min_samples=100, save_csv=True):
    """
    Perform HDBSCAN clustering on embedded data, show plot, and save result to CSV.

    Args:
        embedding (np.ndarray): UMAP-reduced data of shape (n_samples, 2).
        min_cluster_size (int): Minimum cluster size for HDBSCAN.
        min_samples (int): Minimum samples for HDBSCAN.
        save_csv (bool): If True, saves CSV as 'embedding_with_cluster.csv'.

    Returns:
        labels (np.ndarray): Cluster labels (0, 1, ..., -1 for noise)
        df_with_labels (pd.DataFrame): DataFrame with UMAP1, UMAP2, label
    """

    # 클러스터링
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    labels = clusterer.fit_predict(embedding)

    # 출력
    print(f"총 클러스터 수 (노이즈 제외): {len(np.unique(labels[labels >= 0]))}")
    print(f"노이즈 비율: {(labels == -1).mean() * 100:.2f}%")

    # 시각화
    plt.figure(figsize=(8, 6))
    plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, s=1, cmap='Spectral', alpha=0.5)
    plt.title("UMAP + HDBSCAN Clustering")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.colorbar(label='Cluster ID')
    plt.tight_layout()
    plt.show()

    # DataFrame 구성
    df_with_labels = pd.DataFrame(embedding, columns=["UMAP1", "UMAP2"])
    df_with_labels["label"] = labels

    # CSV 저장
    if save_csv:
        df_with_labels.to_csv("embedding_with_cluster.csv", index=False)
        print("✅ 저장 완료: embedding_with_cluster.csv")

    return labels, df_with_labels

#사용방법
'''
features = cwt_morlet(df)                 # (n_frames, N)
embedding = umap_2(features)           # (n_frames, 2)
labels = run_hdbscan(embedding)          # (n_frames,)
'''
'''
labels, df = plot_hdbscan(embedding, min_cluster_size=80, min_samples=20)
'''



def umap_3d(features, n_neighbors=50, min_dist=0.05, metric='euclidean', random_state=42, save_path="3data_umap_3d.csv"):
    """
    Perform 3D UMAP embedding on the features and save result to CSV only (no plotting).
    원래는 min_dist=0.05
    Args:
        features (np.ndarray): Input feature matrix (n_samples, n_features)
        save_path (str): Path to save the 3D embedding as CSV.

    Returns:
        np.ndarray: UMAP embedded features of shape (n_samples, 3)
    """
    umap_model = umap.UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state
    )
    embedding = umap_model.fit_transform(features)

    df = pd.DataFrame(embedding, columns=["UMAP-1", "UMAP-2", "UMAP-3"])
    df.to_csv(save_path, index=False)

    return embedding
'''
features = cwt_morlet(df)         # → (n_frames, features)
embedding_3d = umap_3d(features, save_path="new.csv")  # → (n_frames, 3)

'''

import numpy as np
import hdbscan
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

def plot_hdbscan_3d(df, min_cluster_size=300, min_samples=30):
    """
    3D UMAP 임베딩된 데이터를 입력으로 받아 HDBSCAN 클러스터링 후 시각화.

    Args:
        data_3d (np.ndarray): (n_frames, 3) 형태의 3차원 임베딩 데이터
        min_cluster_size (int): HDBSCAN의 최소 클러스터 크기
        min_samples (int): HDBSCAN의 최소 샘플 수

    Returns:
        np.ndarray: 클러스터 라벨 (-1은 노이즈)
    """
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    labels = clusterer.fit_predict(df)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    for label, color in zip(unique_labels, colors):
        idx = labels == label
        ax.scatter(df[idx, 0], df[idx, 1], df[idx, 2],
                   color=color if label != -1 else 'lightgray',
                   label=f'Cluster {label}' if label != -1 else 'Noise',
                   alpha=0.6, s=20)

    ax.set_title("HDBSCAN Clustering on Smoothed 3D UMAP Embedding")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_zlabel("UMAP-3")
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.show()

    return labels


def plot_hdbscan_3d_html(
    data_3d,
    output_path="hdbscan_3d.html",
    min_cluster_size=300,
    min_samples=50,
    cluster_selection_method="leaf",
    cluster_selection_epsilon=0.0,
    metric="euclidean"
):
    """
    HDBSCAN 클러스터링 결과를 3D로 시각화하고 HTML 파일로 저장합니다.
    제목에 노이즈 비율(%)과 개수를 표시합니다.
    """
    # 입력 정리
    if isinstance(data_3d, pd.DataFrame):
        X = data_3d.values
    else:
        X = np.asarray(data_3d)
    # (선택) 메모리 절감
    # X = X.astype(np.float32, copy=False)

    # HDBSCAN 클러스터링
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=cluster_selection_method,
        cluster_selection_epsilon=cluster_selection_epsilon,
        metric=metric
    )
    labels = clusterer.fit_predict(X)

    # 노이즈 통계
    n_total = len(labels)
    n_noise = int(np.sum(labels == -1))
    noise_ratio = (n_noise / n_total) * 100 if n_total > 0 else 0.0

    unique_labels = np.unique(labels)
    colors = px.colors.qualitative.Plotly + px.colors.qualitative.Set3

    # 각 클러스터별 trace 생성
    traces = []
    for i, label in enumerate(unique_labels):
        mask = labels == label
        label_name = f"Cluster {label}" if label != -1 else "Noise"
        traces.append(go.Scatter3d(
            x=X[mask, 0],
            y=X[mask, 1],
            z=X[mask, 2],
            mode='markers',
            marker=dict(
                size=2,
                color=colors[i % len(colors)] if label != -1 else 'lightgray',
                opacity=0.7
            ),
            name=label_name
        ))

    # 제목에 노이즈 비율/개수 추가
    title_txt = (f"3D HDBSCAN Clustering (Interactive) "
                 f"| Noise {noise_ratio:.2f}% ({n_noise}/{n_total})")

    layout = go.Layout(
        title=title_txt,
        scene=dict(
            xaxis_title='UMAP-1',
            yaxis_title='UMAP-2',
            zaxis_title='UMAP-3'
        ),
        legend=dict(x=0.9, y=0.9)
    )

    fig = go.Figure(data=traces, layout=layout)
    fig.write_html(output_path, auto_open=False)

    return labels
'''
labels = plot_hdbscan_3d_html(
    embedding,
    output_path="hdbscan_150_10.html",  # 저장할 파일 이름
    min_cluster_size=150,
    min_samples=10
)
'''



import umap
import numpy as np
import pandas as pd
import plotly.graph_objs as go

def umap_3d_trained(features_to_embed, features_to_project, output_html="umap_3d_projection.html",
                    n_neighbors=10, min_dist=0.05, metric='euclidean', random_state=42):
    """
    학습된 UMAP 모델을 기반으로 새로운 데이터에 임베딩을 적용하고 결과를 HTML로 시각화.

    Args:
        features_to_embed (np.ndarray): UMAP 모델 학습용 입력 (n_samples, n_features)
        features_to_project (np.ndarray): 학습된 UMAP 모델에 투영할 데이터
        output_html (str): 결과를 저장할 HTML 파일 경로
        n_neighbors (int): UMAP 이웃 수
        min_dist (float): UMAP 최소 거리
        metric (str): 거리 측정 방식
        random_state (int): 랜덤 시드

    Returns:
        np.ndarray: 투영된 3D 임베딩 결과 (n_projected_samples, 3)
    """
    # 1. UMAP 모델 학습
    umap_model = umap.UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state
    )
    umap_model.fit(features_to_embed)

    # 2. 새로운 데이터 투영
    projected = umap_model.transform(features_to_project)

    # 3. 시각화용 HTML 생성
    trace = go.Scatter3d(
        x=projected[:, 0],
        y=projected[:, 1],
        z=projected[:, 2],
        mode='markers',
        marker=dict(size=1, color='blue', opacity=0.7),
        name='Projected Points'
    )

    layout = go.Layout(
        title="UMAP 3D Projection (from trained model)",
        scene=dict(
            xaxis_title='UMAP-1',
            yaxis_title='UMAP-2',
            zaxis_title='UMAP-3'
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )

    fig = go.Figure(data=[trace], layout=layout)
    fig.write_html(output_html, auto_open=False)

    return projected
'''
X_train = ...  # 학습용
X_test = ...   # 투영할 대상

projected = umap_3d_trained(X_train, X_test, output_html="projected_umap3d.html")
'''
import umap
import numpy as np
import pandas as pd
import plotly.graph_objs as go
import hdbscan
import plotly.express as px  # 색상 팔레트만 사용

def umap_3d_trained_clustered(features_to_embed,
                               features_to_project,
                               output_html="umap_3d_clustered.html",
                               n_neighbors=100,
                               min_dist=0.05,
                               metric='euclidean',
                               random_state=42,
                               min_cluster_size=300,
                               min_samples=240,
                               marker_size=2):
    """
    학습된 UMAP 모델로 features_to_project를 3D로 임베딩한 후
    HDBSCAN 클러스터링을 적용하고, 각 클러스터를 색상으로 구분하여 HTML 시각화.
    반환: (embedding, labels, noise_ratio)  # noise_ratio = 라벨 -1 비중
    """

    # 1) UMAP 학습/투영
    umap_model = umap.UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state
    )
    umap_model.fit(features_to_embed)
    embedding = umap_model.transform(features_to_project)

    # 2) HDBSCAN
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,
                                min_samples=min_samples)
    labels = clusterer.fit_predict(embedding)

    # 2-1) 노이즈 비율
    noise_ratio = float(np.mean(labels == -1))  # 0.0~1.0
    print(f"Noise ratio: {noise_ratio*100:.2f}%  ({np.sum(labels==-1)}/{len(labels)})")

    # 3) 시각화용 DF
    df_vis = pd.DataFrame(embedding, columns=["UMAP-1", "UMAP-2", "UMAP-3"])
    df_vis["label"] = labels.astype(str)
    df_vis.loc[df_vis["label"] == "-1", "label"] = "Noise"

    # 4) Plotly traces
    unique_labels = df_vis["label"].unique()
    colors = px.colors.qualitative.Plotly + px.colors.qualitative.Set3

    traces = []
    for i, label in enumerate(unique_labels):
        cluster_data = df_vis[df_vis["label"] == label]
        traces.append(go.Scatter3d(
            x=cluster_data["UMAP-1"],
            y=cluster_data["UMAP-2"],
            z=cluster_data["UMAP-3"],
            mode='markers',
            marker=dict(size=marker_size,
                        color=colors[i % len(colors)],
                        opacity=0.7),
            name=f"Cluster {label}"
        ))

    # 5) 레이아웃/저장
    fig = go.Figure(
        data=traces,
        layout=go.Layout(
            title=f"UMAP 3D Projection with HDBSCAN (Noise {noise_ratio*100:.2f}%)",
            scene=dict(xaxis_title='UMAP-1', yaxis_title='UMAP-2', zaxis_title='UMAP-3'),
            margin=dict(l=0, r=0, b=0, t=40)
        )
    )
    fig.write_html(output_html, auto_open=False)

    return embedding, labels, noise_ratio
'''
X_train = ...  # UMAP 학습용
X_target = ... # 투영 대상

emb, lbls, noise_ratio = umap_3d_trained_clustered(X_train, X_test)

'''

import pandas as pd
import numpy as np
import hdbscan
from sklearn.metrics import davies_bouldin_score

def calculate_db_score_no_noise(csv_path,
                                 min_cluster_size=400,
                                 min_samples=200):
    """
    CSV에서 임베딩 데이터를 불러와 HDBSCAN 클러스터링을 수행하고,
    노이즈(-1 라벨)를 제외한 Davies-Bouldin Score를 계산함.

    Args:
        csv_path (str): UMAP 또는 3D 임베딩 결과가 저장된 CSV 파일 경로
        min_cluster_size (int): HDBSCAN의 최소 클러스터 크기
        min_samples (int): HDBSCAN의 최소 샘플 수

    Returns:
        float or None: Davies-Bouldin Score (낮을수록 좋음). 유효 클러스터가 2개 미만이면 None 반환.
    """
    # 1. CSV에서 데이터 로드
    df = pd.read_csv(csv_path)
    data = df.values  # (n_samples, n_features)

    # 2. HDBSCAN 클러스터링
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,
                                min_samples=min_samples)
    labels = clusterer.fit_predict(data)

    # 3. 노이즈 제외
    mask = labels != -1
    filtered_data = data[mask]
    filtered_labels = labels[mask]

    # 4. 유효 클러스터 수 확인
    n_clusters = len(np.unique(filtered_labels))
    if n_clusters < 2:
        print("❌ 유효한 클러스터 수가 2개 미만입니다. DB score 계산 불가.")
        return None

    # 5. Davies-Bouldin Score 계산
    db_score = davies_bouldin_score(filtered_data, filtered_labels)
    print(f"Davies-Bouldin Score (노이즈 제외): {db_score:.4f}")

    return db_score
'''
calculate_db_score_no_noise("umap_embedding_3d.csv", min_cluster_size=300, min_samples=50)

'''

def dbs_df_no_noize(
    df,
    min_cluster_size=300,
    min_samples=50,
    cluster_selection_method="leaf",
    cluster_selection_epsilon=0.0,
    metric="euclidean",
):
    """
    DataFrame에서 임베딩 데이터를 받아 HDBSCAN 클러스터링을 수행하고,
    노이즈(-1 라벨)를 제외한 Davies-Bouldin Score를 계산함.

    Args:
        df (pd.DataFrame or ndarray): UMAP/3D 임베딩 등 (n_samples, n_features)
        min_cluster_size (int): HDBSCAN 최소 클러스터 크기  (HTML 함수와 동일 기본값)
        min_samples (int): HDBSCAN 최소 샘플 수           (HTML 함수와 동일 기본값)
        cluster_selection_method (str): 'leaf' 또는 'eom' (기본 'leaf')
        cluster_selection_epsilon (float): 군집 병합 허용 거리 (기본 0.0)
        metric (str): 거리지표 (기본 'euclidean')

    Returns:
        float or None: Davies-Bouldin Score (낮을수록 좋음).
                       유효 클러스터가 2개 미만이면 None 반환.
    """
    import numpy as np
    import pandas as pd
    import hdbscan
    from sklearn.metrics import davies_bouldin_score

    # 1) 배열화
    X = df.values if isinstance(df, pd.DataFrame) else np.asarray(df)

    # 2) HDBSCAN (HTML 함수와 동일 설정)
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=cluster_selection_method,
        cluster_selection_epsilon=cluster_selection_epsilon,
        metric=metric,
    )
    labels = clusterer.fit_predict(X)

    # 3) 노이즈 제외
    mask = labels != -1
    Xc = X[mask]
    lbl = labels[mask]

    # 4) 유효 클러스터 체크
    if len(np.unique(lbl)) < 2:
        print("❌ 유효한 클러스터 수가 2개 미만입니다. DB score 계산 불가.")
        return None

    # 5) Davies-Bouldin Score
    db_score = davies_bouldin_score(Xc, lbl)
    print(f"Davies-Bouldin Score (노이즈 제외): {db_score:.4f}")
    return db_score
'''
df = pd.read_csv("3data_umap_3d.csv")
score = dbs_df_no_noize(df, min_cluster_size=300, min_samples=150)

'''
# 1) 정규화: Morlet 특징 -> z-score
def normalize_features(
    X,
    method: str = "standard",        # "standard" | "robust" | "minmax"
    minmax_range=(0.0, 1.0),         # method="minmax"일 때만 사용
    return_df: bool = False          # True면 DataFrame으로 반환
):
    """
    X: np.ndarray 또는 pd.DataFrame, shape = (n_samples, n_features)
    method: "standard", "robust", "minmax" 중 선택
    minmax_range: MinMaxScaler의 feature_range
    return_df: True면 입력이 DataFrame일 경우 컬럼명 유지하여 DataFrame 반환

    return: Xz (정규화된 ndarray 또는 DataFrame)
    """

    # --- 입력 처리 ---
    if isinstance(X, pd.DataFrame):
        cols = X.columns
        X_arr = X.values.astype(float)
    else:
        cols = None
        X_arr = np.asarray(X, dtype=float)

    # --- 방법별 정규화 ---
    if method == "standard":
        mean = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0, ddof=0)
        std[std == 0] = 1.0
        Xz = (X_arr - mean) / std

    elif method == "robust":
        median = np.median(X_arr, axis=0)
        q1 = np.percentile(X_arr, 25, axis=0)
        q3 = np.percentile(X_arr, 75, axis=0)
        iqr = q3 - q1
        iqr[iqr == 0] = 1.0
        Xz = (X_arr - median) / iqr

    elif method == "minmax":
        min_val = np.min(X_arr, axis=0)
        max_val = np.max(X_arr, axis=0)
        scale = (max_val - min_val)
        scale[scale == 0] = 1.0
        Xz = (X_arr - min_val) / scale
        low, high = minmax_range
        Xz = Xz * (high - low) + low

    else:
        raise ValueError("method must be one of {'standard','robust','minmax'}")

    # --- 반환 형태 ---
    if return_df and cols is not None:
        return pd.DataFrame(Xz, columns=cols, index=X.index)
    else:
        return Xz
'''
# np.ndarray 입력
arr = np.random.randn(5, 3)
arr_norm = normalize_features(arr, method="standard")
print(arr_norm.shape)   # (5, 3)

# DataFrame 입력
df = pd.DataFrame(arr, columns=["f1", "f2", "f3"])
df_norm = normalize_features(df, method="minmax", return_df=True)
print(df_norm.head())
'''


# 2) PCA 컴포넌트 결정: 누적 설명분산(var_keep) 기준으로 k 선택
def select_pca_components(Xz, var_keep=0.98, svd_solver="full", random_state=42, max_components=None):
    """
    Xz: 정규화된 학습 특징(ndarray)
    var_keep: 누적 설명분산 비율(예: 0.95~0.99)
    return: k(선택된 차원 수, int), cumsum(누적 설명분산 곡선, ndarray), pca_probe(PCA 객체)
    """
    pca_probe = PCA(n_components=None, svd_solver=svd_solver, random_state=random_state).fit(Xz)
    cumsum = np.cumsum(pca_probe.explained_variance_ratio_)
    k = int(np.searchsorted(cumsum, var_keep) + 1)
    if max_components is not None:
        k = min(k, max_components)
    return k, cumsum, pca_probe


# 3) PCA 적용: 선택된 차원수로 학습/추론
def run_pca(Xz, n_components, svd_solver="full", whiten=False, random_state=42, pca=None):
    """
    학습: pca=None이면 fit 후 transform
    추론: 학습시 반환받은 pca를 넣으면 transform만
    return: X_pca (ndarray, [n_samples, n_components]), pca (PCA 객체)
    """
    if pca is None:
        pca = PCA(n_components=n_components, svd_solver=svd_solver,
                  whiten=whiten, random_state=random_state).fit(Xz)
    X_pca = pca.transform(Xz)
    return X_pca, pca

'''
# 1) 정규화
Xz_train, scaler = normalize_features(features_train)

# 2) PCA 차원 수 선택 (예: 98% 설명분산)
k, cumsum, _ = select_pca_components(Xz_train, var_keep=0.98)

# 3) PCA 학습 + 변환
X_train_pca, pca = run_pca(Xz_train, n_components=k)

# ---- 추론(test/val/new) ----
# features_test: shape (T_test, F)
Xz_test, _ = normalize_features(features_test, scaler=scaler)  # 같은 scaler 재사용
X_test_pca, _ = run_pca(Xz_test, n_components=k, pca=pca)      # 같은 PCA 재사용
'''

def select_pca_with_plots(
    X,
    var_cut=0.98,
    use='cut',             # 'cut' | 'elbow' 중 선택하여 최종 k 결정
    max_k=None,            # 최대로 허용할 PC 수 (None이면 제한 없음)
    whiten=False,
    random_state=42,
    labels=None,           # (선택) 산점도 색상용 라벨
    feature_names=None,    # (선택) 로딩스 히트맵 열 라벨
    max_loadings=30,
    figsize=(14,10)
):
    """
    X를 입력받아 (표준화 → 전체 PCA 적합) 후,
    - Scree, Cumulative, PC1-2 Scatter, Loadings Heatmap 을 그려주고
    - 누적 98%(기본) 기준 k_cut, 엘보 기준 k_elbow 를 계산해 표시
    - 최종 선택된 k로 PCA를 다시 학습하여 X_pca, pca 반환

    Returns
    -------
    result : dict
        {
          'k_cut': int,
          'k_elbow': int,
          'k_final': int,
          'pca': PCA (n_components=k_final),
          'X_pca': ndarray (n_samples, k_final),
          'scaler': StandardScaler,
          'fig': matplotlib.figure.Figure,
          'axes': dict  # scree, cumulative, scatter, loadings
        }
    """

    # 0) 2D 보장
    if X.ndim > 2:
        X = X.reshape(X.shape[0], -1)
    elif X.ndim == 1:
        X = X.reshape(-1, 1)
    X = X.astype(np.float32, copy=False)

    # 1) 표준화
    scaler = StandardScaler().fit(X)
    Xz = scaler.transform(X)

    # 2) 전체 PCA 적합 (모든 성분)
    pca_full = PCA(n_components=None, svd_solver='full', random_state=random_state).fit(Xz)
    var = pca_full.explained_variance_ratio_
    cumsum = np.cumsum(var)

    # 3) k_cut (누적분산 기준)
    k_cut = int(np.searchsorted(cumsum, var_cut) + 1)

    # 4) k_elbow (간단한 곡률 근사: 누적곡선의 이차미분 최대 지점)
    #    노이즈 완화를 위해 가벼운 이동평균으로 스무딩
    def smooth(y, w=5):
        if w <= 1: return y
        pad = w//2
        ypad = np.pad(y, (pad,pad), mode='edge')
        kernel = np.ones(w)/w
        return np.convolve(ypad, kernel, mode='valid')

    csm = smooth(cumsum, w=7)
    g1 = np.gradient(csm)
    g2 = np.gradient(g1)  # 이차차분 근사
    k_elbow = int(np.argmax(g2) + 1)  # 1-index로 맞춤

    # 5) max_k 적용
    k_max_possible = min(Xz.shape[0], Xz.shape[1])
    if max_k is not None:
        k_max_possible = min(k_max_possible, int(max_k))
    k_cut = min(k_cut, k_max_possible)
    k_elbow = min(k_elbow, k_max_possible)

    # 최종 선택 (기본 'cut')
    k_final = k_cut if use == 'cut' else k_elbow

    # 6) 진단 플롯 (4-in-1)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.2], width_ratios=[1, 1.2],
                          hspace=0.25, wspace=0.25)

    # (1) Scree
    ax1 = fig.add_subplot(gs[0,0])
    ax1.plot(np.arange(1, len(var)+1), var, marker='o')
    ax1.set_title('Scree Plot: Explained Variance per PC')
    ax1.set_xlabel('PC index')
    ax1.set_ylabel('Explained variance ratio')
    ax1.grid(True, alpha=0.3)

    # (2) Cumulative
    ax2 = fig.add_subplot(gs[0,1])
    ax2.plot(np.arange(1, len(cumsum)+1), cumsum, marker='o')
    ax2.axhline(var_cut, ls='--', alpha=0.6)
    ax2.axvline(k_cut, ls='--', alpha=0.6, label=f'k_cut={k_cut}')
    ax2.axvline(k_elbow, ls=':',  alpha=0.8, label=f'k_elbow={k_elbow}')
    ax2.axvline(k_final, color='r', ls='-', alpha=0.8, label=f'k_final={k_final}')
    ax2.set_title(f'Cumulative Explained Variance (cut={var_cut:.2f})')
    ax2.set_xlabel('Number of PCs')
    ax2.set_ylabel('Cumulative ratio')
    ax2.set_ylim(0, 1.01)
    ax2.legend(frameon=False, fontsize=9)
    ax2.grid(True, alpha=0.3)

    # (3) PC1 vs PC2 scatter (full PCA scores 사용)
    ax3 = fig.add_subplot(gs[1,0])
    X_full = pca_full.transform(Xz)
    if X_full.shape[1] >= 2:
        if labels is None:
            ax3.scatter(X_full[:,0], X_full[:,1], s=6, alpha=0.7)
        else:
            labs = np.asarray(labels)
            for u in np.unique(labs):
                m = labs == u
                ax3.scatter(X_full[m,0], X_full[m,1], s=6, alpha=0.7, label=str(u))
            ax3.legend(loc='best', fontsize=8, frameon=False)
        ax3.set_title('PC1 vs PC2 (full PCA scores)')
        ax3.set_xlabel('PC1 score')
        ax3.set_ylabel('PC2 score')
        ax3.grid(True, alpha=0.3)
    else:
        ax3.axis('off')
        ax3.text(0.5, 0.5, 'Need ≥2 PCs', ha='center', va='center', fontsize=10)

    # (4) Loadings heatmap (상위 기여 feature)
    ax4 = fig.add_subplot(gs[1,1])
    comps = pca_full.components_
    n_show_pc = min(10, comps.shape[0])
    abs_mean_loading = np.mean(np.abs(comps[:n_show_pc, :]), axis=0)
    top_idx = np.argsort(abs_mean_loading)[-max_loadings:]
    loadings = comps[:n_show_pc, :][:, top_idx]
    im = ax4.imshow(loadings, aspect='auto', interpolation='none')
    ax4.set_title(f'Loadings (Top {max_loadings} features)')
    ax4.set_yticks(np.arange(n_show_pc))
    ax4.set_yticklabels([f'PC{i+1}' for i in range(n_show_pc)], fontsize=8)
    ax4.set_xticks(np.arange(len(top_idx)))
    if feature_names is not None:
        sel = [feature_names[i] for i in top_idx]
    else:
        sel = [str(i) for i in top_idx]
    ax4.set_xticklabels(sel, rotation=90, fontsize=7)
    fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)

    axes = {"scree": ax1, "cumulative": ax2, "scatter": ax3, "loadings": ax4}

    # 7) 선택된 k로 최종 PCA 학습/변환
    pca = PCA(n_components=k_final, svd_solver='full', whiten=whiten, random_state=random_state).fit(Xz)
    X_pca = pca.transform(Xz)

    print(f"[select_pca_with_plots] k_cut={k_cut}, k_elbow={k_elbow}, k_final({use})={k_final}")
    return {
        'k_cut': k_cut,
        'k_elbow': k_elbow,
        'k_final': k_final,
        'pca': pca,
        'X_pca': X_pca,
        'scaler': scaler,
        'fig': fig,
        'axes': axes,
    }
'''
X = np.load("features_all.npy")
res = select_pca_with_plots(X, var_cut=0.98, use='cut', whiten=False)

# 결과 활용
k = res['k_final']
X_pca = res['X_pca']
pca = res['pca']
print("최종 k:", k, "→ PCA shape:", X_pca.shape)
'''


import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def plot_pca_screen_100(pca=None, Xz=None,
                       svd_solver="full", random_state=42,
                       max_pcs=100, title="Scree Plot (first 200 PCs)",
                       show=True):
    """
    가벼운 Scree 플롯 전용 함수.
    - 앞 max_pcs(기본 200) 까지의 개별 설명분산만 표시
    - 누적곡선/엘보우 계산 없음

    Args
    ----
    pca : 이미 fit된 PCA 객체 (선택)
    Xz  : PCA를 fit할 (samples, features) 배열. pca가 없을 때 필수
    svd_solver, random_state : PCA 옵션 (pca가 없을 때만 사용)
    max_pcs : 표시할 최대 PC 수 (기본 200)
    title   : 플롯 제목
    show    : plt.show() 할지 여부

    Returns
    -------
    var_200 : 앞 max_pcs개의 explained_variance_ratio_ (ndarray)
    (fig, ax) : matplotlib 객체
    """
    if pca is None and Xz is None:
        raise ValueError("pca 또는 Xz 중 하나는 반드시 제공해야 합니다.")
    if pca is None:
        pca = PCA(n_components=None, svd_solver=svd_solver,
                  random_state=random_state).fit(Xz)

    var = np.asarray(pca.explained_variance_ratio_)
    k = int(min(max_pcs, len(var)))
    xs = np.arange(1, k + 1)
    var_200 = var[:k]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(xs, var_200, marker='o', lw=1)
    ax.set_title(title)
    ax.set_xlabel("PC index")
    ax.set_ylabel("Explained variance ratio")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if show:
        plt.show()

    return var_200, (fig, ax)

'''
k, cumsum, _ = plot_pca_scree(Xz=Xz, explained_cut=0.98)
print("k (kneedle):", k)

'''
def plot_fft_peak_band(
    df, fs=30.0,
    fmin=0.5, fmax=None,           # 분석 주파수 범위(기본: 0.5Hz ~ 나이퀴스트)
    average='mean',                 # 'mean' 또는 'median' (채널 간 결합 방법)
    window='hann',                  # 'hann' | None
    remove_dc=True,                 # 0Hz 성분 제거 여부
    power=True,                     # True: |FFT|**2, False: |FFT|
    smooth_hz=None,                 # 이동평균 스무딩 대역폭(Hz), 예: 0.3
    logy=False,                     # y축 로그 스케일
    show=True
):
    """
    반환: dict {
      'freqs': freqs, 'spectrum': S,                # 전체 스펙트럼
      'peak_hz': f_peak, 'left_valley_hz': f_l, 'right_valley_hz': f_r
    }
    """
    assert isinstance(df, pd.DataFrame)
    X = df.values.astype(float)
    N, C = X.shape
    if fmax is None:
        fmax = fs/2.0

    # --- 창 함수 & detrend ---
    if window == 'hann':
        w = np.hanning(N)
    else:
        w = np.ones(N)
    Xw = (X - X.mean(axis=0, keepdims=True)) * w[:, None]

    # --- rFFT (양의 주파수만) ---
    F = np.fft.rfft(Xw, axis=0)
    freqs = np.fft.rfftfreq(N, d=1.0/fs)

    # --- 스펙트럼 크기/파워 ---
    mag = np.abs(F)
    S_ch = mag**2 if power else mag              # (Nf, C)

    # --- 채널 결합 ---
    if average == 'median':
        S = np.median(S_ch, axis=1)
    else:
        S = np.mean(S_ch, axis=1)                # (Nf,)

    # --- DC 제거/범위 제한 ---
    if remove_dc:
        S[freqs == 0.0] = 0.0
    band = (freqs >= fmin) & (freqs <= fmax)
    fb, Sb = freqs[band], S[band]

    # --- 스무딩(선택, 이동평균) ---
    if smooth_hz is not None and smooth_hz > 0:
        bw = max(1, int(round(smooth_hz / (fb[1] - fb[0]))))
        kernel = np.ones(bw)/bw
        Sb = np.convolve(Sb, kernel, mode='same')

    # --- 피크와 좌/우 골 찾기 ---
    i_peak = int(np.argmax(Sb))
    f_peak = float(fb[i_peak])

    # 좌측 valley
    i = i_peak
    min_val, min_idx = Sb[i], i
    while i > 0:
        i -= 1
        if Sb[i] <= min_val:
            min_val, min_idx = Sb[i], i
        else:
            # 내려가다 다시 오르면 골 통과로 간주
            break
    f_left = float(fb[min_idx])

    # 우측 valley
    i = i_peak
    min_val, min_idx = Sb[i], i
    while i < len(Sb) - 1:
        i += 1
        if Sb[i] <= min_val:
            min_val, min_idx = Sb[i], i
        else:
            break
    f_right = float(fb[min_idx])

    # --- 플롯 ---
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot(freqs, S, lw=1, alpha=0.6, label='spectrum (avg)')
    ax.plot(fb, Sb, lw=2, label='band + smooth' if smooth_hz else 'band')
    ax.axvline(f_peak, color='r', ls='-',  alpha=0.9, label=f'peak = {f_peak:.2f} Hz')
    ax.axvline(f_left, color='gray', ls='--', alpha=0.8, label=f'left valley ≈ {f_left:.2f} Hz')
    ax.axvline(f_right, color='gray', ls='--', alpha=0.8, label=f'right valley ≈ {f_right:.2f} Hz')

    ax.set_xlim(0, fmax*1.05)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Power' if power else 'Amplitude')
    if logy:
        ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title('FFT spectrum with peak & valleys')
    fig.tight_layout()
    if show:
        plt.show()

    return {
        'freqs': freqs, 'spectrum': S,
        'peak_hz': f_peak, 'left_valley_hz': f_left, 'right_valley_hz': f_right
    }

def morlet_hitmap(
    df,
    fs=30.0,
    num=24,
    fmin=0.0,               # 0 허용(내부 fmin_eff로 보정)
    fmax_cap=15.0,          # 15 Hz 상한
    low_frac=0.75,
    fsplit=5.0,
    use_log1p=True,
    agg_time="mean",        # 'mean' | 'median'
    normalize=None,         # None | 'row' | 'col'
    cmap="magma",
    figsize=(10, 5),
    group_xyz=False,
    axes_reduce="mean",     # 'mean' | 'sum' | 'l2'
    group_regex=r"(.+?)(?:[_-]?(?:x|y|z))$",
    xtick_step=None,
    show=True,
    return_data=False,
    # ===== y축 균등(선형) 표시 옵션 =====
    linear_y=True,          # True면 선형 주파수 그리드로 보간하여 균등 표시
    y_num=None,             # 선형 그리드 행 수 (None이면 원래 F)
    fmin_plot=1.0,          # 표시용 하한
    fmax_plot=15.0,         # 표시용 상한
    # ===== 색상(컬러맵) 스케일 옵션 =====
    color_log=False,        # True면 로그 색상 스케일(LogNorm) 적용
    log_eps=1e-6,           # 로그 스케일용 최소값(0 방지)
    color_vmin=None,        # (선택) 색상 하한 고정
    color_vmax=None         # (선택) 색상 상한 고정
):
    """
    Morlet CWT 히트맵 (주파수×채널/관절).
    - fmin=0.0이면 데이터 길이/샘플링으로 가능한 최저 주파수 fmin_eff로 자동 보정.
    - linear_y=True이면 fmin_plot~fmax_plot 사이 선형 주파수 격자로 보간해 y축을 균등 표시.
    - color_log=True이면 LogNorm으로 색상(에너지) 값을 로그 스케일로 표시.
    """
    assert isinstance(df, pd.DataFrame)
    sampling_period = 1.0 / fs
    duration = len(df) * sampling_period
    fmax = min(float(fmax_cap), fs / 2.0)

    # --- 0 Hz 방지: 레코딩 길이에 기반한 최저 주파수
    fmin_floor = max(1.0 / max(duration, 1e-9), 1e-3)
    fmin_eff = max(float(fmin), fmin_floor)
    if fmax <= fmin_eff:
        raise ValueError(f"fmax({fmax:.2f}) must be greater than fmin_eff({fmin_eff:.4f}).")

    # --- 저주파 촘촘(로그 분할)
    n_low  = max(2, int(round(num * low_frac)))
    n_high = max(1, num - n_low)
    fsplit = min(max(fsplit, fmin_eff + 1e-9), fmax - 1e-9)
    f_low  = np.logspace(np.log10(fmin_eff), np.log10(fsplit), num=n_low,  endpoint=False)
    f_high = np.logspace(np.log10(fsplit),   np.log10(fmax),   num=n_high, endpoint=True)
    freqs  = np.unique(np.concatenate([f_low, f_high]))  # (F,)

    # Morlet 스케일
    fc = pywt.central_frequency('morl')
    scales = fc / (freqs * sampling_period)

    # --- 각 채널 CWT → 시간축 집계
    H_cols = []
    for col in df.columns:
        sig = df[col].to_numpy(dtype=float)
        sig[~np.isfinite(sig)] = np.nan
        if np.isnan(sig).any():
            sig = pd.Series(sig).interpolate(limit_direction="both").to_numpy()

        coef, _ = pywt.cwt(sig, scales, 'morl', sampling_period=sampling_period)  # (F,T)
        amps = np.abs(coef)
        if use_log1p:
            amps = np.log1p(amps)
        v = np.nanmedian(amps, axis=1) if agg_time == "median" else np.nanmean(amps, axis=1)
        H_cols.append(v)

    H = np.column_stack(H_cols)  # (F, C)
    xlabels = list(df.columns)

    # --- 관절 단위 묶기
    if group_xyz:
        bases = []
        for c in xlabels:
            m = re.match(group_regex, str(c), flags=re.I)
            base = m.group(1) if m else str(c)
            bases.append(base)

        base_to_idx = {}
        for i, b in enumerate(bases):
            base_to_idx.setdefault(b, []).append(i)

        def sort_key(name):
            m = re.search(r"(\d+)", name)
            return (int(m.group(1)) if m else np.inf, name)

        joint_names = sorted(base_to_idx.keys(), key=sort_key)
        H_grouped = []
        for b in joint_names:
            block = H[:, base_to_idx[b]]
            if axes_reduce == "sum":
                merged = block.sum(axis=1)
            elif axes_reduce == "l2":
                merged = np.sqrt((block**2).sum(axis=1))
            else:
                merged = block.mean(axis=1)
            H_grouped.append(merged)
        H = np.column_stack(H_grouped)
        xlabels = joint_names

    # --- y축 선형 보간(시각화용)
    freqs_used = freqs
    if linear_y:
        lo = max(fmin_plot, freqs.min())
        hi = min(fmax_plot, freqs.max())
        if hi > lo:
            tgt_rows = y_num or len(freqs)
            lin_freqs = np.linspace(lo, hi, num=tgt_rows)
            H_lin = np.empty((tgt_rows, H.shape[1]), dtype=H.dtype)
            for j in range(H.shape[1]):
                H_lin[:, j] = np.interp(lin_freqs, freqs, H[:, j])
            H = H_lin
            freqs_used = lin_freqs

    # --- 최종 정규화
    if normalize == "row":
        H = H / (H.sum(axis=1, keepdims=True) + 1e-12)
    elif normalize == "col":
        H = H / (H.sum(axis=0, keepdims=True) + 1e-12)

    # --- Plot (로그 색상 스케일 옵션)
    fig, ax = plt.subplots(figsize=figsize)
    if color_log:
        H_plot = np.where(H > 0, H, log_eps)
        vmin = color_vmin if color_vmin is not None else max(np.nanmin(H_plot), log_eps)
        vmax = color_vmax if color_vmax is not None else np.nanmax(H_plot)
        im = ax.imshow(H_plot, aspect="auto", origin="lower", cmap=cmap,
                       norm=LogNorm(vmin=vmin, vmax=vmax))
    else:
        im = ax.imshow(H, aspect="auto", origin="lower", cmap=cmap)

    # y ticks
    F = len(freqs_used)
    yticks_idx = np.linspace(0, F-1, num=min(F, 8), dtype=int)
    ax.set_yticks(yticks_idx)
    ax.set_yticklabels([f"{freqs_used[i]:.2g}" for i in yticks_idx])
    ax.set_ylabel("Frequency (Hz)")

    # x ticks
    if xtick_step is None:
        xtick_step = max(1, len(xlabels)//20)
    xticks_idx = np.arange(0, len(xlabels), xtick_step)
    ax.set_xticks(xticks_idx)
    ax.set_xticklabels([xlabels[i] for i in xticks_idx], rotation=90, fontsize=7)
    ax.set_xlabel("Joint" if group_xyz else "Channel (df columns)")

    title_norm = "" if normalize is None else f" | norm={normalize}"
    title_grp  = " (grouped xyz)" if group_xyz else ""
    title_lin  = f" | linear y {fmin_plot:g}–{fmax_plot:g} Hz" if linear_y else ""
    title_log  = " | color=log" if color_log else ""
    ax.set_title(f"Morlet heatmap (calc {freqs.min():.2g}–{freqs.max():.2g} Hz){title_grp}{title_norm}{title_lin}{title_log}")

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(("Energy (log1p)" if use_log1p else "Energy") + (" / Log color" if color_log else ""))
    plt.tight_layout()
    if show:
        plt.show()

    return (H, freqs_used, xlabels, ax) if return_data else None
'''
morlet_hitmap(df, fs=30.0, num=24,
              group_xyz=True, axes_reduce="l2", normalize="row",
              linear_y=True, fmin_plot=1.0, fmax_plot=15.0,
              color_log=True, log_eps=1e-6)

'''
import numpy as np
import pandas as pd
import hdbscan

def hdbscan_only_label(
    emb,                                  # UMAP 임베딩 (pd.DataFrame 권장)
    output_csv="hdbscan_labels.csv",      # 저장할 CSV 파일명
    min_cluster_size=500,                 # ← 기존과 동일 기본값
    min_samples=150,                      # ← 기존과 동일 기본값
    cluster_selection_method="leaf",      # 'leaf' | 'eom'
    cluster_selection_epsilon=0.0,
    metric="euclidean",
    add_frame_col=True,                   # True면 frame 컬럼도 함께 저장
    include_prob=False                    # True면 HDBSCAN membership strength(prob) 저장
):
    """
    UMAP 임베딩 데이터에 HDBSCAN을 수행하고, 라벨만 CSV로 저장하는 함수.

    Args
    - emb : (n, d) 임베딩 (pd.DataFrame 또는 np.ndarray)
    - output_csv : 저장할 CSV 경로/파일명
    - min_cluster_size, min_samples, cluster_selection_method,
      cluster_selection_epsilon, metric : HDBSCAN 파라미터 (기본값은 당신 세팅과 동일)
    - add_frame_col : True면 원본 인덱스를 'frame'으로 저장(배열 입력이면 0..n-1)
    - include_prob : True면 clusterer.probabilities_를 'prob' 컬럼으로 함께 저장

    Returns
    - labels : np.ndarray (길이 n), -1은 노이즈
    - output_csv : 저장된 CSV 경로(문자열)
    """
    # --- 입력 통일
    if isinstance(emb, pd.DataFrame):
        X = emb.values
        frames = emb.index.to_numpy()
    else:
        X = np.asarray(emb)
        frames = np.arange(len(X))

    # --- HDBSCAN
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=cluster_selection_method,
        cluster_selection_epsilon=cluster_selection_epsilon,
        metric=metric
    )
    labels = clusterer.fit_predict(X)

    # --- 저장 DataFrame 구성 (라벨만 필수)
    out = pd.DataFrame({"label": labels})
    if add_frame_col:
        out.insert(0, "frame", frames)  # 원본 프레임 번호 보존
    if include_prob and hasattr(clusterer, "probabilities_"):
        out["prob"] = clusterer.probabilities_

    out.to_csv(output_csv, index=False)
    return labels, output_csv
'''
emb_df = pd.read_csv("150pca_umap_embed.csv")

labels, path = hdbscan_only_label(
    emb_df,
    output_csv="labels_pause_umap.csv",
    min_cluster_size=500,
    min_samples=150,
    cluster_selection_method="leaf",
    cluster_selection_epsilon=0.0,
    metric="euclidean",
    add_frame_col=True,
    include_prob=True   # 원하면 멤버십 강도까지 저장
)
'''
def evaluate_hdbscan(
    emb,
    min_cluster_size: int = 300,
    min_samples: int = 50,
    cluster_selection_method: str = "leaf",   # 'leaf' or 'eom'
    cluster_selection_epsilon: float = 0.0,
    metric: str = "euclidean",
    verbose: bool = True,
    return_labels: bool = True,
):
    """
    UMAP 임베딩된 데이터에서 HDBSCAN을 수행하고, 
    클러스터 개수(노이즈 제외)와 노이즈 퍼센트를 반환.

    Parameters
    ----------
    emb : np.ndarray | pd.DataFrame
        (n_samples, 2 or 3) 형태의 UMAP 임베딩.
    min_cluster_size : int
    min_samples : int
    cluster_selection_method : str
        'leaf' 또는 'eom'
    cluster_selection_epsilon : float
    metric : str
        예: 'euclidean', 'manhattan', 'cosine' 등
    verbose : bool
        True면 결과를 프린트.
    return_labels : bool
        True면 라벨 배열도 함께 반환.

    Returns
    -------
    result : dict
        {
          'n_clusters': int,              # 노이즈 제외한 클러스터 개수
          'noise_ratio': float,           # 노이즈 비율 (0~1)
          'noise_percent': float,         # 노이즈 퍼센트 (0~100)
          'labels': np.ndarray | None,    # 라벨(-1은 노이즈)
          'clusterer': hdbscan.HDBSCAN    # 학습된 객체
        }
    """
    # 입력을 ndarray로 정리
    if isinstance(emb, pd.DataFrame):
        X = emb.values
    else:
        X = np.asarray(emb)

    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("emb는 (n_samples, n_dims) 2차원 배열이어야 합니다.")

    # HDBSCAN 학습
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=cluster_selection_method,
        cluster_selection_epsilon=cluster_selection_epsilon,
        metric=metric,
    )
    labels = clusterer.fit_predict(X)

    # 통계
    unique = set(labels.tolist())
    n_clusters = len([u for u in unique if u != -1])
    noise_ratio = float(np.mean(labels == -1))
    noise_percent = noise_ratio * 100.0

    if verbose:
        print(f"✅ HDBSCAN 결과")
        print(f"- 클러스터 개수(노이즈 제외): {n_clusters}")
        print(f"- 노이즈 비율: {noise_ratio:.3f} ({noise_percent:.1f}%)")
        print(f"- min_cluster_size={min_cluster_size}, min_samples={min_samples}, "
              f"method={cluster_selection_method}, eps={cluster_selection_epsilon}, metric={metric}")

    return {
        "n_clusters": n_clusters,
        "noise_ratio": noise_ratio,
        "noise_percent": noise_percent,
        "labels": labels if return_labels else None,
        "clusterer": clusterer,
    }
'''
res = evaluate_hdbscan(
    umap_emb,
    min_cluster_size=300,
    min_samples=150,
    cluster_selection_method="leaf",
    cluster_selection_epsilon=0.0,
    metric="euclidean",
)
'''
def plot_frequency_energy(
    input_data,                     # str(CSV 경로) 또는 pd.DataFrame
    fs: float = 30.0,               # cwt_morlet 파라미터
    num: int = 25,                  # cwt_morlet 파라미터 (주파수 밴드 수)
    save_plot: str = "frequency_energy.png",
    save_features_npy: str | None = None,
    save_freqs_npy: str | None = None,
    title: str = "Average Energy per Frequency Band",
    ylabel: str = "Mean Amplitude",
    xscale_log: bool = True
):
    """
    CSV/DataFrame -> cwt_morlet -> 주파수별 평균 에너지 곡선 저장 (+원하면 features/freqs도 npy 저장)

    input_data: CSV 경로(str) 또는 DataFrame(각 컬럼=한 시그널)
    fs, num: cwt_morlet에 그대로 전달
    save_plot: 플롯 저장 경로(.png 등)
    save_features_npy: features를 npy로 저장할 경로(None이면 저장 안 함)
    save_freqs_npy: freqs를 npy로 저장할 경로(None이면 저장 안 함)
    """

    # 1) 입력 로드
    if isinstance(input_data, str):
        df = pd.read_csv(input_data)
    elif isinstance(input_data, pd.DataFrame):
        df = input_data
    else:
        raise TypeError("input_data는 CSV 경로(str) 또는 pandas.DataFrame 이어야 합니다.")

    # 2) CWT (기존 함수 호출)
    out = cwt_morlet(df, fs=fs, num=num)
    # cwt_morlet이 (features, freqs)를 반환하면 아래처럼 받기
    if isinstance(out, tuple) and len(out) == 2:
        features, freqs = out
    else:
        # 구버전: features만 반환하는 경우 → freqs를 재구성(로그스페이스)
        features = out
        freqs = np.logspace(np.log10(1), np.log10(fs/2), num=num)

    features = np.asarray(features)
    freqs = np.asarray(freqs)
    F = len(freqs)
    if features.shape[1] % F != 0:
        raise ValueError(f"features.shape[1]({features.shape[1]})가 주파수 개수 F({F})로 나누어떨어지지 않습니다.")

    S = features.shape[1] // F  # 시그널 수
    reshaped = features.reshape(features.shape[0], S, F)  # (T, S, F)

    # 3) 주파수별 평균 에너지
    power_per_freq = reshaped.mean(axis=(0, 1))  # (F,)

    # 5) 플롯
    plt.figure(figsize=(10, 4))
    plt.plot(freqs, power_per_freq)
    if xscale_log:
        plt.xscale("log")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_plot, dpi=150)
    plt.close()

    # 요약 리턴
    return {
        "features_shape": features.shape,  # (T, S*F)
        "n_signals": S,
        "n_freqs": F,
        "fs": fs,
        "saved_plot": save_plot,
        "saved_features": save_features_npy,
        "saved_freqs": save_freqs_npy,
    }

'''
report = plot_frequency_energy(
    input_data="normalized_mouse_data.csv",
    fs=30.0,
    num=25,
    save_plot="freq_energy_30Hz_25bands.png",
    save_features_npy="cwt_features_30Hz_25bands.npy",
    save_freqs_npy="cwt_freqs_30Hz_25bands.npy",
)
'''
def plot_global_wavelet_spectrum(
    input_data,                     # CSV 경로(str) 또는 DataFrame
    fs: float = 30.0,                # 샘플링 주파수
    num: int = 25,                   # 주파수 밴드 수
    save_plot: str = "global_wavelet_spectrum.png",
    save_features_npy: str | None = None,
    save_freqs_npy: str | None = None,
    title: str = "Global Wavelet Spectrum",
    ylabel: str = "Mean Wavelet Power",
    xscale_log: bool = False
):
    """
    CSV/DataFrame -> cwt_morlet -> Global Wavelet Spectrum(주파수별 평균 파워) 플롯 저장
    npy 저장은 옵션으로 처리(None이면 저장 안 함)
    """

    # 1) 입력 로드
    if isinstance(input_data, str):
        df = pd.read_csv(input_data)
    elif isinstance(input_data, pd.DataFrame):
        df = input_data
    else:
        raise TypeError("input_data는 CSV 경로(str) 또는 pandas.DataFrame 이어야 합니다.")

    # 2) CWT 계산 (기존 cwt_morlet 함수 사용)
    out = cwt_morlet(df, fs=fs, num=num)
    if isinstance(out, tuple) and len(out) == 2:
        features, freqs = out
    else:
        features = out
        freqs = np.logspace(np.log10(1), np.log10(fs/2), num=num)

    features = np.asarray(features)
    freqs = np.asarray(freqs)
    F = len(freqs)
    if features.shape[1] % F != 0:
        raise ValueError(f"features.shape[1]({features.shape[1]})가 주파수 개수 F({F})로 나누어떨어지지 않습니다.")

    S = features.shape[1] // F  # 시그널 개수
    reshaped = features.reshape(features.shape[0], S, F)  # (T, S, F)

    # 3) Global Wavelet Spectrum: 시간, 시그널 평균
    global_spectrum = reshaped.mean(axis=(0, 1))  # (F,)

    # 4) npy 저장 (옵션)
    if save_features_npy is not None:
        np.save(save_features_npy, features)
    if save_freqs_npy is not None:
        np.save(save_freqs_npy, freqs)

    # 5) 플롯
    plt.figure(figsize=(8, 4))
    plt.plot(freqs, global_spectrum, linewidth=1.5)
    if xscale_log:
        plt.xscale("log")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_plot, dpi=150)
    plt.close()

    return {
        "features_shape": features.shape,  # (T, S*F)
        "n_signals": S,
        "n_freqs": F,
        "fs": fs,
        "saved_plot": save_plot,
        "saved_features": save_features_npy,
        "saved_freqs": save_freqs_npy,
    }
'''
report = plot_global_wavelet_spectrum(
    input_data="normalized_mouse_data.csv",
    fs=30.0,
    num=25,
    save_plot="gws_30Hz_25bands.png",
    save_features_npy=None,   # 저장 안 함
    save_freqs_npy=None       # 저장 안 함
)
'''
def plot_pca_diagnostics(
    X,
    *,
    n_components=None,          # PCA 컴포넌트 수 (None이면 전체)
    explained_cut=0.98,         # 누적 분산 설명율 컷 (0~1)
    standardize=False,          # PCA 전 z-정규화 여부
    feature_names=None,         # (선택) 피처 이름 배열/리스트
    figsize=(14, 4),
    random_state=42,
    return_model=False,         # True면 (pca, k, cumvar) 반환
):
    """
    스크리 플롯과 누적 분산 설명율 플롯을 그려 PCA 진단을 돕는 함수.

    Parameters
    ----------
    X : array-like (n_samples, n_features) 또는 DataFrame
    n_components : int or None
    explained_cut : float in (0,1)
    standardize : bool
        True면 각 피처를 (x-mean)/std 로 표준화 후 PCA.
    feature_names : list-like or None
        DataFrame이 아닌 경우, 내부 확인용. (플롯엔 필수 아님)
    figsize : tuple
    random_state : int
    return_model : bool
        True → (pca, k, cumvar) 반환

    Returns
    -------
    (선택) pca : sklearn.decomposition.PCA
    (선택) k   : explained_cut을 넘기는 최소 PC 수
    (선택) cum : 누적 분산 설명율 벡터 (shape: n_components_)
    """
    # --- 입력 처리 ---
    if isinstance(X, pd.DataFrame):
        X_arr = X.values.astype(float)
        if feature_names is None:
            feature_names = X.columns
    else:
        X_arr = np.asarray(X, dtype=float)

    # --- 표준화(선택) ---
    if standardize:
        mu = X_arr.mean(axis=0)
        sd = X_arr.std(axis=0, ddof=0)
        sd[sd == 0] = 1.0
        X_arr = (X_arr - mu) / sd

    # --- PCA ---
    pca = PCA(n_components=n_components, random_state=random_state)
    pca.fit(X_arr)
    evr = pca.explained_variance_ratio_            # per-PC
    cum = np.cumsum(evr)                           # cumulative

    # 컷을 넘기는 최소 k
    k = int(np.searchsorted(cum, explained_cut) + 1)
    k = min(k, len(evr))

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # 1) Scree plot (per-PC explained variance ratio)
    ax = axes[0]
    ax.plot(np.arange(1, len(evr)+1), evr, marker='o', lw=1.0)
    ax.set_title("Scree Plot: Explained Variance per PC")
    ax.set_xlabel("PC index")
    ax.set_ylabel("Explained variance ratio")
    ax.grid(True, alpha=0.3)

    # 2) Cumulative explained variance + cut line + k line
    ax = axes[1]
    ax.plot(np.arange(1, len(cum)+1), cum, marker='o', lw=1.0)
    ax.axhline(explained_cut, color='tab:blue', ls='--', alpha=0.7)
    ax.axvline(k, color='tab:blue', ls='--', alpha=0.7)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(1, len(cum))
    ax.set_title(f"Cumulative Explained Variance (cut={explained_cut:.2f}, k={k})")
    ax.set_xlabel("Number of PCs")
    ax.set_ylabel("Cumulative ratio")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    if return_model:
        return pca, k, cum
    
'''
# 1) 기본 사용
plot_pca_diagnostics(X, explained_cut=0.98)

# 2) 표준화 후, 700개 PC까지만 계산하고 k와 모델을 받기
pca, k, cum = plot_pca_diagnostics(
    X,
    n_components=700,
    explained_cut=0.98,
    standardize=True,
    return_model=True
)
print("k =", k)           # 컷을 넘기기 위한 최소 PC 개수
print("final cumulative =", cum[-1])
'''
def plot_time_power_spectogram(
    df,
    fs=30.0,
    channel=0,
    resolution_bands=None,
    space="lin",
    out="abs",                 # amplitude 보기
    wavelet="cmor",
    cmor_bandwidth=1.5,
    cmor_center=1.0,
    lowfreq_correction=True,
    v0=5.0,
    flim=(1, 50),              # Hz
    tlim=None,                 # sec
    input_standardize=True,
    value_scale="log1p",       # ★ 그림처럼 log(1+value) 기본
    clip_percentiles=(1, 99.5),
    cmap="viridis",            # ★ 그림 느낌의 색상
    interpolation="bilinear",
    show=True
):
    # 1) 입력/정규화
    X = df.values if hasattr(df, "values") else np.asarray(df)
    N, C = X.shape
    if not (0 <= channel < C):
        raise ValueError("channel out of range")
    Xp = X.copy()
    if input_standardize:
        mu = Xp.mean(axis=0, keepdims=True)
        sd = Xp.std(axis=0, keepdims=True) + 1e-12
        Xp = (Xp - mu) / sd

    # 2) CWT
    feats, freqs = morlet_opt(
        Xp, fs=fs,
        resolution_bands=resolution_bands,
        space=space, out=out,
        wavelet=wavelet,
        cmor_bandwidth=cmor_bandwidth, cmor_center=cmor_center,
        lowfreq_correction=lowfreq_correction, v0=v0,
        return_freqs=True
    )  # feats: (N, C*K)

    S = feats[:, channel::C].T     # (K, N)
    t = np.arange(N) / fs

    # 3) 범위 제한
    fmask = (freqs >= flim[0]) & (freqs <= flim[1]) if flim else np.ones_like(freqs, bool)
    tmask = (t >= tlim[0]) & (t <= tlim[1]) if tlim else np.ones_like(t, bool)
    S = S[fmask][:, tmask]
    fplot = freqs[fmask]
    tplot = t[tmask]

    # 4) 스케일 + 클리핑
    eps = 1e-12
    if value_scale == "db":
        S_disp = 10.0*np.log10(S + eps); cbar_label = "Power (dB)"
    elif value_scale == "log1p":
        S_disp = np.log1p(S);           cbar_label = "log(1+value)"
    else:
        S_disp = S;                      cbar_label = r"amplitude (s$^{1/2}$)" if out=="abs" else "Power"

    if clip_percentiles is not None:
        lo, hi = np.percentile(S_disp, clip_percentiles)
        if lo == hi: hi = lo + 1e-9
        S_disp = np.clip(S_disp, lo, hi)

    # 5) 플롯 — ★ 크기 (12, 5) 로 통일
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(
        S_disp, origin="lower", aspect="auto", cmap=cmap, interpolation=interpolation,
        extent=[tplot[0], tplot[-1], fplot[0], fplot[-1]]
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    title = f"{wavelet.upper()} CWT · ch={channel}"
    if lowfreq_correction: title += " · LF-corr"
    ax.set_title(title)

    cb = fig.colorbar(im, ax=ax)
    cb.set_label(cbar_label)

    fig.tight_layout()
    if show: plt.show()
    return fig, ax, {"t": tplot, "freqs": fplot, "S": S, "S_disp": S_disp}

'''
plot_time_power_spectogram(
    df, fs=30, channel=0,
    resolution_bands=[(0.5, 15, 240)],  # 0.5–15 Hz 촘촘히
    wavelet="cmor", lowfreq_correction=True,
    flim=(0.5, 15), tlim=None,          # 전체 시간
    out="abs",
    value_scale="log1p",                # ★ log(1+value)
    clip_percentiles=(1, 99.5),         # 약한 클리핑으로 대비 확보
    cmap="viridis",                     # ★ 그림과 같은 컬러
    interpolation="bilinear"
)
'''
def plot_power_spectrogram_linear(
    df,
    fs=30.0,
    channel=0,
    resolution_bands=None,      # 예: [(0.5, 50, 220)]
    space="lin",
    wavelet="cmor",
    cmor_bandwidth=1.5,
    cmor_center=1.0,
    lowfreq_correction=False,
    flim=(0.0, 50.0),           # (fmin, fmax) in Hz or None
    tlim=None,                  # (t0, t1) in sec or None
    input_standardize=True,

    # ▼ 새 옵션들
    value_scale="linear",       # 'linear' | 'db'
    per_freq_norm=False,        # True면 행(주파수)별 z-score
    clip_percentiles=(0.5, 99.5),
    vmin=None,                  # None이면 자동
    vmax=None,
    cmap=None,                  # None이면 모드에 맞춰 자동 선택
    title="Wavelet Spectrogram",
):
    """
    CWT 스펙트로그램을 그립니다.
      - value_scale='db'  → dB 스케일(약한 성분 강조)
      - per_freq_norm=True → 주파수별(row) z-score (시간 변동만 강조)
      - 두 옵션을 함께 쓰면 dB 변환 후 z-score를 적용합니다.
    반환: fig, ax, {'t','freqs','S','S_proc','vmin','vmax'}
    """
    # --- 입력 배열/채널 수 ---
    X = df.values if hasattr(df, "values") else np.asarray(df, dtype=float)
    N, C = X.shape
    if not (0 <= channel < C):
        raise ValueError("channel out of range: 0 <= channel < %d" % C)

    # --- 입력 표준화(선택) ---
    if input_standardize:
        mu = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True) + 1e-12
        X = (X - mu) / sd

    # --- 해상도 기본값 ---
    if resolution_bands is None:
        resolution_bands = [(0.5, min(50.0, fs/2.0), 220)]

    # --- CWT 계산 (선형 파워) ---
    feats, freqs = morlet_opt(
        X, fs=fs,
        resolution_bands=resolution_bands,
        space=space, out="power",
        wavelet=wavelet,
        cmor_bandwidth=cmor_bandwidth,
        cmor_center=cmor_center,
        lowfreq_correction=lowfreq_correction,
        return_freqs=True
    )  # feats: (N, C*K), freqs: (K,)

    # 선택 채널 스펙트럼 (K, N)
    S = feats[:, channel::C].T
    t = np.arange(N, dtype=float) / fs

    # --- 표시 범위 자르기 ---
    if flim is None:
        fmin, fmax = float(freqs.min()), float(freqs.max())
    else:
        fmin, fmax = flim
        fmin = max(fmin, float(freqs.min()))
        fmax = min(fmax,  float(freqs.max()))
    fmask = (freqs >= fmin) & (freqs <= fmax)

    if tlim is None:
        t0, t1 = float(t[0]), float(t[-1])
    else:
        t0, t1 = tlim
        t0 = max(t0, float(t[0])); t1 = min(t1, float(t[-1]))
    tmask = (t >= t0) & (t <= t1)

    S = S[fmask][:, tmask]
    fplot = freqs[fmask]
    tplot = t[tmask]

    # --- 스케일/정규화 적용 ---
    S_proc = S.copy()
    if value_scale.lower() == "db":
        S_proc = 10.0*np.log10(S_proc + 1e-12)  # dB 변환
        default_cmap = "magma"
        cbar_label = "Power (dB)"
    else:
        default_cmap = "plasma"
        cbar_label = "Power"

    if per_freq_norm:
        mu = S_proc.mean(axis=1, keepdims=True)
        sd = S_proc.std(axis=1, keepdims=True) + 1e-12
        S_proc = (S_proc - mu) / sd
        # z-score는 양/음 모두 보이도록 diverging 컬러 추천
        if cmap is None:
            default_cmap = "coolwarm"
        cbar_label += " (per-freq z)"

    # --- 클리핑/컬러범위 ---
    if clip_percentiles is not None:
        lo, hi = np.percentile(S_proc, clip_percentiles)
        if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
            lo, hi = S_proc.min(), S_proc.max()
        if vmin is None: vmin = lo
        if vmax is None: vmax = hi

    if cmap is None:
        cmap = default_cmap

    # --- 플롯 ---
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(
        S_proc, origin="lower", aspect="auto",
        cmap=cmap, interpolation="bilinear",
        extent=[tplot[0], tplot[-1], fplot[0], fplot[-1]],
        vmin=vmin, vmax=vmax
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax); cb.set_label(cbar_label)
    fig.tight_layout(); plt.show()

    return fig, ax, {"t": tplot, "freqs": fplot, "S": S, "S_proc": S_proc, "vmin": vmin, "vmax": vmax}
'''
fig, ax, out = plot_power_spectrogram_linear(
    df, fs=30.0, channel=0,
    resolution_bands=[(0.5, 15, 260)],
    flim=(0.5, 15), tlim=(0, 600),
    value_scale="db",                 # dB 변환 후
    per_freq_norm=True,               # 행별 z-score
    clip_percentiles=(-2, 2),         # z-score 범위 지정
    title="Wavelet Spectrogram (dB + per-freq z)"
)
'''
def plot_hist_with_gaussian(data, bins=50, label="Amplitude", title="Histogram with Gaussian Fit"):
    """
    데이터의 히스토그램과 가우시안 피팅 곡선을 x축=데이터 값, y축=PDF 형태로 표시.
    """
    data = np.asarray(data).ravel()

    # 평균과 표준편차 추정
    mu, std = norm.fit(data)

    # 히스토그램 (밀도 정규화)
    plt.figure(figsize=(7, 4))
    n, bin_edges, _ = plt.hist(
        data, bins=bins, density=True, alpha=0.4, color="skyblue", label="Histogram"
    )

    # 가우시안 PDF 곡선
    x = np.linspace(min(data), max(data), 500)
    p = norm.pdf(x, mu, std)
    plt.plot(x, p, "r", linewidth=2, label=f"N(μ={mu:.3f}, σ={std:.3f})")

    # 라벨, 제목, 범례
    plt.xlabel(label)
    plt.ylabel("PDF")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(min(data), max(data))   # x축을 데이터 범위에 맞춤
    plt.ylim(0, max(max(p), max(n)) * 1.1)  # y축도 PDF와 히스토그램을 포함하도록 조정
    plt.show()

    return mu, std
'''
plot_hist_with_gaussian(data, bins=40, label="Amplitude",
                        title="Feature 0 - Histogram with Gaussian Fit")
'''