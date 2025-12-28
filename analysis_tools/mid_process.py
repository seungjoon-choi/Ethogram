import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator

from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import hdbscan

def extract_pause(emb,
                  fs=30.0,
                  eps=1e-10,
                  speed_smooth_win=None,   # 예: 3~7 프레임 권장
                  smooth_method="median",  # "median" | "mean"
                  proba_thr=0.5,           # move 성분 사후확률 임계값(기본 0.5)
                  output_path="pause_frames.csv",
                  add_frame_col=True):
    """
    UMAP 임베딩(2D/3D) 시퀀스에서 속도 기반 GMM으로 pause 프레임만 추출해 CSV 저장.

    Args
    - emb: (T,2) 또는 (T,3) ndarray / DataFrame
    - fs : 프레임레이트(Hz)
    - speed_smooth_win: 속도 롤링 창(프레임). 0/None이면 스무딩 안 함.
    - smooth_method: "median"(권장) 또는 "mean"
    - proba_thr: GMM에서 'move' 성분 사후확률 임계값. (move_proba < thr → pause)
    - output_path: 저장할 CSV 경로
    - add_frame_col: True면 원본 프레임 인덱스('frame') 컬럼을 추가

    Returns
    - pause_csv_path: 저장된 CSV 경로(str)
    - pause_mask: 길이 T의 bool 배열 (True=Pause)
    - thr_speed: 표시용 threshold 속도(사후확률 0.5 근사치)
    """
    # --- 입력 통일
    if isinstance(emb, pd.DataFrame):
        Z = emb.values
        cols = list(emb.columns)
        idx = emb.index.to_numpy()
    else:
        Z = np.asarray(emb)
        cols = [f"UMAP-{i+1}" for i in range(Z.shape[1])]
        idx = np.arange(len(Z))
    assert Z.ndim == 2 and Z.shape[1] in (2, 3), "emb must be (T,2) or (T,3)"

    dt = 1.0 / fs

    # --- 속도 계산
    v = np.linalg.norm(np.diff(Z, axis=0), axis=1) / dt
    v = np.r_[0.0, v]  # 길이 T로 맞춤

    # --- 롤링 스무딩(옵션)
    if speed_smooth_win and speed_smooth_win > 1:
        win = int(speed_smooth_win)
        if win % 2 == 0:  # 중앙 정렬 특성상 홀수 권장
            win += 1
        s = pd.Series(v)
        if smooth_method == "mean":
            v_s = s.rolling(win, center=True, min_periods=1).mean().to_numpy()
        else:
            v_s = s.rolling(win, center=True, min_periods=1).median().to_numpy()
    else:
        v_s = v

    # --- GMM으로 pause/move 분리 (log10(speed))
    x = np.log10(v_s + eps)[:, None]
    gm = GaussianMixture(n_components=2, covariance_type="full", random_state=42).fit(x)
    means = gm.means_.ravel()
    move_comp = np.argmax(means)            # 평균 큰 쪽 = 'move'
    proba_move = gm.predict_proba(x)[:, move_comp]

    # pause 마스크
    pause_mask = proba_move < float(proba_thr)

    # (표시용) posterior=0.5 근사 임계 속도
    grid = np.linspace(x.min(), x.max(), 2000).reshape(-1, 1)
    pgrid = gm.predict_proba(grid)[:, move_comp]
    thr_log = float(grid[np.argmin(np.abs(pgrid - 0.5))])
    thr_speed = 10 ** thr_log

    # --- pause 프레임만 추출하여 저장
    pause_df = pd.DataFrame(Z[pause_mask], columns=cols)
    if add_frame_col:
        pause_df.insert(0, "frame", idx[pause_mask])
    pause_df.to_csv(output_path, index=False)

    return output_path, pause_mask, thr_speed
'''
csv_path, pause_mask, v_thr = extract_pause(
    emb_df,
    fs=30,
    speed_smooth_win=5,      # 3–7 권장
    smooth_method="median",
    proba_thr=0.5,
    output_path="pause_only.csv",
    add_frame_col=True
)
'''


def make_density_map(
    emb,
    sigma_world=1.5,         # 논문 기준: 임베딩 좌표 단위의 σ (t-SNE/UMAP 좌표 단위)
    grid_n=300,              # 그리드 해상도(2D는 정사각, 3D는 각 축 grid_n)
    pad_frac=0.03,           # 좌표 범위 패딩 비율
    normalize=True,          # True면 합=1로 정규화
    return_interpolator=True # 좌표→밀도 샘플러 함수 반환
):
    """
    UMAP/t-SNE 임베딩(2D 또는 3D)을 입력받아, 가우시안 스무딩된 밀도맵 b(z)를 생성.
    - 2D: histogram2d → gaussian_filter → (D, x_lin, y_lin)
    - 3D: histogramdd → gaussian_filter → (D, x_lin, y_lin, z_lin)

    Args
    - emb: (T,2) or (T,3) ndarray/DataFrame (열이 ['UMAP-1','UMAP-2',('UMAP-3')] 등이어도 무관)
    - sigma_world: 임베딩 “좌표 단위” σ. 내부에서 격자 셀 크기에 맞춰 σgrid로 변환
    - grid_n: 각 축 그리드 크기
    - pad_frac: 데이터 min/max에 곱해 좌우 여백
    - normalize: True면 D를 합=1로 정규화
    - return_interpolator: True면 RegularGridInterpolator 반환

    Returns
    - out: dict
        {
          'D': 2D/3D numpy array (밀도),
          'axes': (x_lin, y_lin[, z_lin]),
          'sampler': callable or None   # 좌표 → 밀도 (보간)
        }
    """
    Z = emb.values if isinstance(emb, pd.DataFrame) else np.asarray(emb)
    assert Z.ndim == 2 and Z.shape[1] in (2, 3), "emb must be (T,2) or (T,3)"
    dim = Z.shape[1]

    # 좌표 범위 + 패딩
    mins = Z.min(axis=0); maxs = Z.max(axis=0)
    spans = maxs - mins
    lo = mins - pad_frac * spans
    hi = maxs + pad_frac * spans

    # 축 그리드
    axes = [np.linspace(lo[d], hi[d], grid_n) for d in range(dim)]

    # 히스토그램 (카운트 그리드)
    if dim == 2:
        H, x_edges, y_edges = np.histogram2d(Z[:,0], Z[:,1], bins=grid_n, range=[[lo[0], hi[0]], [lo[1], hi[1]]])
        # 셀 크기 (world 단위 → grid 단위 변환에 사용)
        cell = np.array([(x_edges[1]-x_edges[0]), (y_edges[1]-y_edges[0])])
        sigma_grid = np.asarray(sigma_world) / cell
        D = gaussian_filter(H, sigma=sigma_grid, mode='constant')
        x_lin = (x_edges[:-1] + x_edges[1:]) * 0.5
        y_lin = (y_edges[:-1] + y_edges[1:]) * 0.5
        axes = (x_lin, y_lin)
    else:
        H, edges = np.histogramdd(Z, bins=grid_n, range=[[lo[0],hi[0]],[lo[1],hi[1]],[lo[2],hi[2]]])
        cell = np.array([(edges[0][1]-edges[0][0]),
                         (edges[1][1]-edges[1][0]),
                         (edges[2][1]-edges[2][0])])
        sigma_grid = np.asarray(sigma_world) / cell
        D = gaussian_filter(H, sigma=sigma_grid, mode='constant')
        axes = tuple((e[:-1]+e[1:])*0.5 for e in edges)

    if normalize:
        S = D.sum()
        if S > 0:
            D = D / S

    sampler = None
    if return_interpolator:
        sampler = RegularGridInterpolator(
            axes, D, method='linear', bounds_error=False, fill_value=0.0
        )

    return {'D': D, 'axes': axes, 'sampler': sampler}

def evaluate_clusters_vs_density(
    emb, labels, density_map,
    topq=0.95,                # 상위 q 분위수 밀도 기준
    peak_size=3,              # peak 추출용 max filter 크기(그리드 픽셀)
    use_centroid='median',    # 클러스터 중심: 'median' | 'mean'
    return_table=True,
    plot_2d=False             # 2D일 때만 등고선+센터 산점도 시각화
):
    """
    HDBSCAN 결과(라벨)와 밀도맵의 정합을 정량 평가.
    - 각 클러스터 중심에서의 밀도 b(center)
    - 클러스터 점들의 평균 밀도 mean_b
    - 클러스터 점 중 상위 topq 분위수 밀도 영역 비율 frac_top
    - (2D/3D) 밀도 피크(로컬 맥시마)까지의 거리 dist_to_peak

    Args
    - emb: (T,2) or (T,3) ndarray/DataFrame
    - labels: 길이 T 정수 라벨(-1은 노이즈)
    - density_map: make_density_map(...) 반환 dict
    - topq: 0~1, 높은 밀도 비중 평가
    - peak_size: 최대값 필터 커널(이웃) 크기
    - use_centroid: 'median' or 'mean'
    - return_table: True면 pandas.DataFrame 반환
    - plot_2d: 2D에서 등고선 + 클러스터 중심 시각화

    Returns
    - result_df (또는 dict 리스트), (선택) fig
    """
    Z = emb.values if isinstance(emb, pd.DataFrame) else np.asarray(emb)
    assert Z.ndim == 2 and Z.shape[1] in (2,3), "emb must be (T,2) or (T,3)"
    dim = Z.shape[1]
    D = density_map['D']
    axes = density_map['axes']
    sampler = density_map['sampler']

    # 각 프레임의 밀도 샘플
    b = sampler(Z)  # (T,)

    # 상위 분위수 임계
    thr = np.quantile(b, topq)

    # 피크 위치(그리드에서 로컬 맥시마)
    if dim == 2:
        # 로컬 maxima mask
        neigh = maximum_filter(D, size=peak_size, mode='nearest')
        peak_mask = (D == neigh) & (D > 0)
        peak_idx = np.column_stack(np.nonzero(peak_mask))  # (n_peaks, 2)
        if len(peak_idx) == 0:
            peak_pts = np.empty((0,2))
        else:
            x_lin, y_lin = axes
            peak_pts = np.column_stack([x_lin[peak_idx[:,0]], y_lin[peak_idx[:,1]]])  # (n_peaks,2)
    else:
        neigh = maximum_filter(D, size=peak_size, mode='nearest')
        peak_mask = (D == neigh) & (D > 0)
        peak_idx = np.column_stack(np.nonzero(peak_mask))  # (n_peaks, 3)
        if len(peak_idx) == 0:
            peak_pts = np.empty((0,3))
        else:
            ax_lin = axes
            peak_pts = np.column_stack([ax_lin[d][peak_idx[:,d]] for d in range(3)])

    # 최근접 피크 거리 계산을 위한 KDTree
    tree = cKDTree(peak_pts) if len(peak_pts) > 0 else None

    # 클러스터별 지표 계산
    res = []
    uniq = sorted([u for u in np.unique(labels) if u != -1])
    for u in uniq:
        m = (labels == u)
        Zu = Z[m]
        bu = b[m]
        if Zu.size == 0:
            continue

        if use_centroid == 'mean':
            center = Zu.mean(axis=0)
        else:
            center = np.median(Zu, axis=0)

        b_center = float(sampler(center))
        mean_b = float(bu.mean())
        frac_top = float((bu >= thr).mean())

        if tree is not None and len(peak_pts) > 0:
            dist_to_peak, _ = tree.query(center, k=1)
            dist_to_peak = float(dist_to_peak)
        else:
            dist_to_peak = np.nan

        res.append({
            'cluster': int(u),
            'n_points': int(m.sum()),
            'b_center': b_center,
            'mean_b': mean_b,
            'frac_top{:02d}'.format(int(topq*100)): frac_top,
            'dist_to_peak': dist_to_peak,
            'center_x': float(center[0]),
            'center_y': float(center[1]),
            **({'center_z': float(center[2])} if dim == 3 else {})
        })

    # 2D 시각화(옵션)
    fig = None
    if plot_2d and dim == 2:
        import matplotlib.pyplot as plt
        x_lin, y_lin = axes
        XX, YY = np.meshgrid(y_lin, x_lin)  # imshow와 축 일치 주의
        fig, ax = plt.subplots(figsize=(6,5))
        im = ax.imshow(D, origin='lower',
                       extent=[x_lin.min(), x_lin.max(), y_lin.min(), y_lin.max()],
                       aspect='auto', cmap='magma')
        # 등고선
        cs = ax.contour(x_lin, y_lin, D.T, levels=7, colors='w', linewidths=0.7)
        # 클러스터 중심
        for row in res:
            ax.plot(row['center_x'], row['center_y'], 'o', ms=6, mfc='none', mec='cyan')
            ax.text(row['center_x'], row['center_y'], str(row['cluster']),
                    color='cyan', fontsize=8, ha='left', va='bottom')
        ax.set_title('Density map + cluster centroids')
        ax.set_xlabel('UMAP-1'); ax.set_ylabel('UMAP-2')
        fig.colorbar(im, ax=ax, label='b(z)')
        plt.tight_layout()

    return (pd.DataFrame(res) if return_table else res), fig

'''
emb_df = pd.read_csv("umap_embed.csv")  # cols: UMAP-1, UMAP-2 (또는 UMAP-3)

# 2) 밀도맵 생성 (논문 σ≈1.5)
dens = make_density_map(emb_df, sigma_world=1.5, grid_n=300, pad_frac=0.03)

# 3) HDBSCAN 라벨 (pause만이든 전체든 자유)
labels = pd.read_csv("labels_all.csv")['label'].to_numpy()   # 예시

# 4) 정합 평가 (2D면 plot_2d=True로 등고선+센터 표시)
table, fig = evaluate_clusters_vs_density(
    emb_df, labels, dens,
    topq=0.95, peak_size=5,
    use_centroid='median',
    plot_2d=True
)
print(table.sort_values('b_center', ascending=False).head())
'''

'''
해석 포인트

b_center 가 높을수록 해당 클러스터 중심이 밀도 피크 근방에 있다는 뜻입니다.

frac_top95(예) 가 높을수록 클러스터 점들이 상위 밀도 영역에 많이 분포합니다.

dist_to_peak 가 작을수록 클러스터 중심이 가장 가까운 로컬 피크와 더 가까움을 의미합니다.
'''

def plot_density_map(
    emb,
    *,
    sigma_world=1.5,
    grid_n=300,
    pad_frac=0.03,
    normalize=True,
    overlay_points=True,
    point_size=1.0,
    point_alpha=0.15,
    contour=False,
    contour_levels=10,
    cmap='viridis',
    title=None,
    projection='max',       # 3D일 때 투영 방식: 'max' 또는 'sum'
    return_map=False,       # True면 make_density_map 결과도 함께 반환
    **kwargs_for_make        # make_density_map에 추가로 넘길 인자
):
    """
    UMAP/t-SNE 임베딩(2D 또는 3D)을 가우시안 스무딩한 밀도맵으로 시각화.

    Parameters
    ----------
    emb : (T,2) or (T,3) array-like / DataFrame
        임베딩 좌표.
    sigma_world, grid_n, pad_frac, normalize : make_density_map와 동일
    overlay_points : bool
        2D일 때 원 포인트를 위에 오버레이할지.
    point_size, point_alpha : float
        포인트 크기/투명도.
    contour : bool
        2D일 때 등고선 추가 그리기.
    contour_levels : int
        등고선 레벨 개수.
    cmap : str
        히트맵 컬러맵.
    title : str or None
        플롯 제목.
    projection : {'max','sum'}
        3D일 때 축방향 투영 방식.
    return_map : bool
        True면 {'D','axes','sampler'} 딕셔너리도 함께 반환.
    **kwargs_for_make :
        make_density_map에 그대로 전달(예: return_interpolator=False 등).

    Returns
    -------
    fig : matplotlib.figure.Figure
    (opt) dens : dict
        return_map=True일 때 make_density_map의 반환 딕셔너리.
    """
    dens = make_density_map(
        emb,
        sigma_world=sigma_world,
        grid_n=grid_n,
        pad_frac=pad_frac,
        normalize=normalize,
        **kwargs_for_make
    )
    D = dens['D']
    axes = dens['axes']

    # ---- 2D ----
    if D.ndim == 2:
        x_lin, y_lin = axes
        fig, ax = plt.subplots(1, 1, figsize=(6.5, 5.5))
        # np.histogram2d의 출력은 [x_bin, y_bin] => imshow(y,x) 필요하므로 .T
        im = ax.imshow(
            D.T,
            extent=(x_lin.min(), x_lin.max(), y_lin.min(), y_lin.max()),
            origin='lower',
            aspect='auto',
            cmap=cmap
        )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='density')

        if contour:
            X, Y = np.meshgrid(x_lin, y_lin, indexing='xy')
            ax.contour(X, Y, D.T, levels=contour_levels, colors='k', alpha=0.35, linewidths=0.6)

        if overlay_points:
            Zp = emb.values if hasattr(emb, 'values') else np.asarray(emb)
            ax.scatter(Zp[:,0], Zp[:,1], s=point_size, c='k', alpha=point_alpha, linewidths=0)

        ax.set_xlabel('Embedding 1')
        ax.set_ylabel('Embedding 2')
        if title:
            ax.set_title(title)
        plt.tight_layout()

    # ---- 3D: 세 축 방향 투영 ----
    elif D.ndim == 3:
        x_lin, y_lin, z_lin = axes
        if projection == 'sum':
            XY = D.sum(axis=2)
            XZ = D.sum(axis=1)
            YZ = D.sum(axis=0)
        else:  # 'max'
            XY = D.max(axis=2)
            XZ = D.max(axis=1)
            YZ = D.max(axis=0)

        fig, axs = plt.subplots(1, 3, figsize=(14, 4.8))

        # XY (Z로 투영)
        im0 = axs[0].imshow(
            XY.T,
            extent=(x_lin.min(), x_lin.max(), y_lin.min(), y_lin.max()),
            origin='lower',
            aspect='auto',
            cmap=cmap
        )
        axs[0].set_xlabel('Embedding 1'); axs[0].set_ylabel('Embedding 2')
        axs[0].set_title('XY projection')

        # XZ (Y로 투영)
        im1 = axs[1].imshow(
            XZ.T,
            extent=(x_lin.min(), x_lin.max(), z_lin.min(), z_lin.max()),
            origin='lower',
            aspect='auto',
            cmap=cmap
        )
        axs[1].set_xlabel('Embedding 1'); axs[1].set_ylabel('Embedding 3')
        axs[1].set_title('XZ projection')

        # YZ (X로 투영)
        im2 = axs[2].imshow(
            YZ.T,
            extent=(y_lin.min(), y_lin.max(), z_lin.min(), z_lin.max()),
            origin='lower',
            aspect='auto',
            cmap=cmap
        )
        axs[2].set_xlabel('Embedding 2'); axs[2].set_ylabel('Embedding 3')
        axs[2].set_title('YZ projection')

        for ax, im in zip(axs, [im0, im1, im2]):
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='proj density')

        if title:
            fig.suptitle(title, y=1.02, fontsize=12)
        plt.tight_layout()

    else:
        raise ValueError("D must be 2D or 3D.")

    if return_map:
        return fig, dens
    return fig
'''
fig, dens = plot_density_map(
    emb,                     # (T,2)
    sigma_world=1.5,
    grid_n=300,
    pad_frac=0.03,
    overlay_points=True,
    contour=True,
    contour_levels=12,
    title="Embedding density (2D)",
    return_map=True
)

# 3D 임베딩
fig, dens3d = plot_density_map(
    emb3,                    # (T,3)
    sigma_world=1.5,
    grid_n=220,
    pad_frac=0.04,
    projection='max',        # 또는 'sum'
    title="Embedding density (3D projections)",
    return_map=True
)
'''
def plot_density_map_with_hdbscan(
    emb,
    clusterer,
    *,
    sigma_world=1.5,
    grid_n=300,
    pad_frac=0.03,
    normalize=True,
    cmap='viridis',
    title=None,
    projection='max',           # 3D일 때 density 투영: 'max' 또는 'sum'
    lw=1.2,                     # 경계선 두께
    show_noise=True,            # 노이즈(-1) 경계도 그릴지
    overlay_points=False,       # 2D일 때 원 포인트 오버레이
    point_size=1.0,
    point_alpha=0.15,
):
    """
    make_density_map로 만든 배경 density 위에 HDBSCAN 경계선을 얹어 그립니다.
    - 2D: density + 경계
    - 3D: XY/XZ/YZ 투영 3장 + 각 평면의 경계(중앙 평면에서 approximate_predict)

    clusterer는 반드시 HDBSCAN(..., prediction_data=True)로 학습되어 있어야 합니다.
    """
    Z = emb.values if hasattr(emb, 'values') else np.asarray(emb, float)
    assert Z.ndim == 2 and Z.shape[1] in (2, 3), "emb must be (N,2) or (N,3)."
    if not getattr(clusterer, 'prediction_data_', None):
        raise ValueError("clusterer는 HDBSCAN(..., prediction_data=True)로 학습해야 합니다.")

    dens = make_density_map(
        emb,
        sigma_world=sigma_world,
        grid_n=grid_n,
        pad_frac=pad_frac,
        normalize=normalize,
        return_interpolator=False
    )
    D, axes = dens['D'], dens['axes']

    # ---------------- 2D ----------------
    if D.ndim == 2:
        x_lin, y_lin = axes
        X, Y = np.meshgrid(x_lin, y_lin, indexing='xy')
        grid_points = np.c_[X.ravel(), Y.ravel()]
        grid_labels, _ = hdbscan.approximate_predict(clusterer, grid_points)
        L = grid_labels.reshape(grid_n, grid_n)   # (y,x)

        fig, ax = plt.subplots(1, 1, figsize=(6.6, 5.6))
        im = ax.imshow(
            D.T, origin='lower',
            extent=(x_lin.min(), x_lin.max(), y_lin.min(), y_lin.max()),
            aspect='auto', cmap=cmap
        )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='density')

        # 클러스터 경계
        cluster_ids = sorted([c for c in np.unique(grid_labels) if c != -1])
        for cid in cluster_ids:
            M = (L == cid).astype(float)
            ax.contour(X, Y, M, levels=[0.5], colors='k', linewidths=lw)

        if show_noise and (-1 in grid_labels):
            M = (L == -1).astype(float)
            ax.contour(X, Y, M, levels=[0.5], colors='k', linewidths=lw, linestyles='--')

        if overlay_points:
            ax.scatter(Z[:,0], Z[:,1], s=point_size, c='k', alpha=point_alpha, linewidths=0)

        ax.set_xlabel('Embedding 1'); ax.set_ylabel('Embedding 2')
        if title:
            ax.set_title(title)
        plt.tight_layout()
        return fig

    # ---------------- 3D (투영 3장) ----------------
    else:
        x_lin, y_lin, z_lin = axes
        # density 투영
        if projection == 'sum':
            XY, XZ, YZ = D.sum(axis=2), D.sum(axis=1), D.sum(axis=0)
        else:  # 'max'
            XY, XZ, YZ = D.max(axis=2), D.max(axis=1), D.max(axis=0)

        fig, axs = plt.subplots(1, 3, figsize=(14, 4.8))
        # 각 평면의 grid & 중앙 평면에서 라벨 예측
        # XY: z를 중앙값으로 고정
        z0 = np.median(Z[:,2])
        Xxy, Yxy = np.meshgrid(x_lin, y_lin, indexing='xy')
        Pxy = np.c_[Xxy.ravel(), Yxy.ravel(), np.full(Xxy.size, z0)]
        Lxy, _ = hdbscan.approximate_predict(clusterer, Pxy)
        Lxy = Lxy.reshape(len(y_lin), len(x_lin))

        im0 = axs[0].imshow(XY.T, origin='lower',
                            extent=(x_lin.min(), x_lin.max(), y_lin.min(), y_lin.max()),
                            aspect='auto', cmap=cmap)
        plt.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04, label='proj density')
        axs[0].set_title('XY projection')
        axs[0].set_xlabel('Embedding 1'); axs[0].set_ylabel('Embedding 2')
        # 경계
        for cid in sorted([c for c in np.unique(Lxy) if c != -1]):
            axs[0].contour(Xxy, Yxy, (Lxy==cid).astype(float), levels=[0.5], colors='k', linewidths=lw)
        if show_noise and (-1 in Lxy):
            axs[0].contour(Xxy, Yxy, (Lxy==-1).astype(float), levels=[0.5], colors='k', linewidths=lw, linestyles='--')

        # XZ: y 중앙값으로 고정
        y0 = np.median(Z[:,1])
        Xxx, Zxx = np.meshgrid(x_lin, z_lin, indexing='xy')
        Pxz = np.c_[Xxx.ravel(), np.full(Xxx.size, y0), Zxx.ravel()]
        Lxz, _ = hdbscan.approximate_predict(clusterer, Pxz)
        Lxz = Lxz.reshape(len(z_lin), len(x_lin))

        im1 = axs[1].imshow(XZ.T, origin='lower',
                            extent=(x_lin.min(), x_lin.max(), z_lin.min(), z_lin.max()),
                            aspect='auto', cmap=cmap)
        plt.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04, label='proj density')
        axs[1].set_title('XZ projection')
        axs[1].set_xlabel('Embedding 1'); axs[1].set_ylabel('Embedding 3')
        for cid in sorted([c for c in np.unique(Lxz) if c != -1]):
            axs[1].contour(Xxx, Zxx, (Lxz==cid).astype(float), levels=[0.5], colors='k', linewidths=lw)
        if show_noise and (-1 in Lxz):
            axs[1].contour(Xxx, Zxx, (Lxz==-1).astype(float), levels=[0.5], colors='k', linewidths=lw, linestyles='--')

        # YZ: x 중앙값으로 고정
        x0 = np.median(Z[:,0])
        Yyy, Zyy = np.meshgrid(y_lin, z_lin, indexing='xy')
        Pyz = np.c_[np.full(Yyy.size, x0), Yyy.ravel(), Zyy.ravel()]
        Lyz, _ = hdbscan.approximate_predict(clusterer, Pyz)
        Lyz = Lyz.reshape(len(z_lin), len(y_lin))

        im2 = axs[2].imshow(YZ.T, origin='lower',
                            extent=(y_lin.min(), y_lin.max(), z_lin.min(), z_lin.max()),
                            aspect='auto', cmap=cmap)
        plt.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04, label='proj density')
        axs[2].set_title('YZ projection')
        axs[2].set_xlabel('Embedding 2'); axs[2].set_ylabel('Embedding 3')
        for cid in sorted([c for c in np.unique(Lyz) if c != -1]):
            axs[2].contour(Yyy, Zyy, (Lyz==cid).astype(float), levels=[0.5], colors='k', linewidths=lw)
        if show_noise and (-1 in Lyz):
            axs[2].contour(Yyy, Zyy, (Lyz==-1).astype(float), levels=[0.5], colors='k', linewidths=lw, linestyles='--')

        if title:
            fig.suptitle(title, y=1.02, fontsize=12)
        plt.tight_layout()
        return fig
    '''
    clusterer = hdbscan.HDBSCAN(
    min_cluster_size=800, min_samples=400,
    metric='euclidean', cluster_selection_method='leaf',
    approx_min_span_tree=True, core_dist_n_jobs=-1,
    prediction_data=True
).fit(emb2d)  # emb2d: (N,2) 또는 emb3d: (N,3)

# 2D
plot_density_map_with_hdbscan(
    emb2d, clusterer, sigma_world=1.5, grid_n=500, pad_frac=0.03,
    title="Pause map: density + HDBSCAN boundaries"
)

# 3D 투영
plot_density_map_with_hdbscan(
    emb3d, clusterer3d, sigma_world=1.5, grid_n=300, pad_frac=0.03,
    projection='max',
    title="Embedding density (3D) + HDBSCAN boundaries"
)
    
    '''