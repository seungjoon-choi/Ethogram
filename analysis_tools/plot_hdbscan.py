import numpy as np
import pandas as pd
import plotly.graph_objs as go
import plotly.express as px
import hdbscan
from hdbscan import approximate_predict
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path


def hdbscan_fit_plot(
    emb3d,
    output_html: str = "hdbscan_half_fit_predict.html",
    min_cluster_size: int = 300,
    min_samples: int = 150,
    cluster_selection_method: str = "leaf",   # 'leaf' 또는 'eom'
    cluster_selection_epsilon: float = 0.0,
    metric: str = "euclidean",
    marker_size: int = 2,
):
    """
    이미 UMAP으로 임베딩된 3D 데이터에서:
      - 앞 절반으로 HDBSCAN 학습(fit)
      - 뒤 절반에 approximate_predict로 라벨 전파
      - 3D HTML 시각화(hover: UMAP1/2/3 + label)

    Args
    ----
    emb3d : (N,3) ndarray or DataFrame
        UMAP 임베딩 결과(3차원)
    output_html : str
        저장할 HTML 파일 경로
    min_cluster_size : int
    min_samples : int
    cluster_selection_method : str
    cluster_selection_epsilon : float
    metric : str
    marker_size : int

    Returns
    -------
    labels : (N,) ndarray of int
        전체 라벨(-1은 노이즈)
    """
    # 0) 입력 정리
    if isinstance(emb3d, pd.DataFrame):
        X = emb3d.values
    else:
        X = np.asarray(emb3d)
    # 안전하게 float32 권장
    X = X.astype(np.float32, copy=False)

    n = X.shape[0]
    if X.ndim != 2 or X.shape[1] != 3 or n < 2:
        raise ValueError("emb3d는 (N,3) 형태의 UMAP 3D 임베딩이어야 합니다.")

    split = n // 2
    X_fit, X_rest = X[:split], X[split:]

    # 1) 앞 절반으로 HDBSCAN 학습
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=cluster_selection_method,
        cluster_selection_epsilon=cluster_selection_epsilon,
        metric=metric,
        prediction_data=True,       # approximate_predict를 위해 필요
        approx_min_span_tree=True,  # 메모리/속도 최적화
        core_dist_n_jobs=1          # 메모리 피크 방지(필요 시 조절)
    )
    labels_fit = clusterer.fit_predict(X_fit)

    # 2) 뒤 절반 라벨 전파
    labels_rest, strengths = approximate_predict(clusterer, X_rest)

    # 3) 전체 라벨 결합
    labels = np.concatenate([labels_fit, labels_rest], axis=0)

    # 4) 시각화 (단일 trace + 카테고리 색, 노이즈는 연회색)
    palette = px.colors.qualitative.Plotly + px.colors.qualitative.Set3 + px.colors.qualitative.Dark24
    uniq = np.unique(labels)
    # 노이즈(-1)는 따로 색 지정
    label_to_color = {-1: "lightgray"}
    k = 0
    for u in uniq:
        if u == -1: 
            continue
        label_to_color[int(u)] = palette[k % len(palette)]
        k += 1
    colors = np.vectorize(lambda v: label_to_color[int(v)])(labels)

    custom = labels.astype(np.int32).reshape(-1, 1)  # hover용
    trace = go.Scatter3d(
        x=X[:, 0], y=X[:, 1], z=X[:, 2],
        mode="markers",
        marker=dict(size=marker_size, opacity=0.85, color=colors),
        customdata=custom,
        hovertemplate="UMAP1=%{x:.6f}<br>UMAP2=%{y:.6f}<br>UMAP3=%{z:.6f}<br>label=%{customdata[0]}<extra></extra>",
        name="HDBSCAN"
    )
    fig = go.Figure(
        data=[trace],
        layout=go.Layout(
            title=f"HDBSCAN on UMAP (half-fit → half-predict) | noise={np.mean(labels==-1)*100:.1f}%",
            scene=dict(xaxis_title="UMAP1", yaxis_title="UMAP2", zaxis_title="UMAP3", aspectmode="data"),
            margin=dict(l=0, r=0, b=0, t=48)
        )
    )
    fig.write_html(output_html, auto_open=False)

    return labels
'''
X = pd.read_csv("emb.csv").values  # (N,3) UMAP 임베딩
labels = hdbscan_fit_plot(
    X,
    output_html="hdbscan_half_umap.html",
    min_cluster_size=300,
    min_samples=150,
    cluster_selection_method="leaf",
    cluster_selection_epsilon=0.0,
    metric="euclidean",
    marker_size=2
)
'''
import plotly.graph_objs as go
import numpy as np
import pandas as pd

def scatter_3d_html(data_3d, output_path="scatter_3d.html", point_size=0.2, point_color="blue", opacity=0.7):
    """
    3D 데이터에 대해 HDBSCAN 없이 단순 산점도를 HTML로 저장하는 함수.

    Args:
        data_3d (np.ndarray or pd.DataFrame): (n_samples, 3) 형태의 3D 좌표 데이터
        output_path (str): 저장할 HTML 파일 경로
        point_size (int): 점의 크기
        point_color (str): 색상 (문자열 또는 색상 코드)
        opacity (float): 점의 투명도

    Returns:
        str: 저장된 HTML 경로
    """
    if isinstance(data_3d, pd.DataFrame):
        X = data_3d.values
    else:
        X = data_3d

    trace = go.Scatter3d(
        x=X[:, 0],
        y=X[:, 1],
        z=X[:, 2],
        mode='markers',
        marker=dict(
            size=point_size,
            color=point_color,
            opacity=opacity
        ),
        name='Data Points'
    )

    layout = go.Layout(
        title="3D Scatter Plot",
        scene=dict(
            xaxis_title='UMAP-1',
            yaxis_title='UMAP-2',
            zaxis_title='UMAP-3'
        ),
        margin=dict(l=0, r=0, b=0, t=30)
    )


    fig = go.Figure(data=[trace], layout=layout)
    fig.write_html(output_path, auto_open=False)

    return output_path
'''
html_file = scatter_3d_html(smoothed, output_path="my_scatter.html")
'''

def hdbscan_fit_plot_legend(
    emb3d,
    output_html: str = "umap3d_hdbscan_legend.html",
    min_cluster_size: int = 300,
    min_samples: int = 150,
    cluster_selection_method: str = "leaf",   # 'leaf' | 'eom'
    cluster_selection_epsilon: float = 0.0,
    metric: str = "euclidean",
    marker_size: int = 2,
    opacity: float = 0.85,
    max_legend_clusters: int | None = None,   # 너무 많으면 범례 상위 N개만 노출
):
    """
    이미 UMAP으로 임베딩된 3D 데이터에서:
      - 앞 절반으로 HDBSCAN 학습(fit)
      - 뒤 절반에 approximate_predict로 라벨 전파
      - 클러스터별 개별 trace + 범례 형태로 3D HTML 시각화

    Returns
    -------
    labels : (N,) ndarray of int  (-1은 노이즈)
    """
    # 0) 입력 정리
    if isinstance(emb3d, pd.DataFrame):
        X = emb3d.values
    else:
        X = np.asarray(emb3d)
    X = X.astype(np.float32, copy=False)

    if X.ndim != 2 or X.shape[1] != 3 or X.shape[0] < 2:
        raise ValueError("emb3d는 (N,3) 형태의 UMAP 3D 임베딩이어야 합니다.")

    n = X.shape[0]
    split = n // 2
    X_fit, X_rest = X[:split], X[split:]

    # 1) 절반으로 HDBSCAN 학습
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=cluster_selection_method,
        cluster_selection_epsilon=cluster_selection_epsilon,
        metric=metric,
        prediction_data=True,
        approx_min_span_tree=True,
        core_dist_n_jobs=1,
    )
    labels_fit = clusterer.fit_predict(X_fit)

    # 2) 나머지 절반 라벨 전파
    labels_rest, strengths = approximate_predict(clusterer, X_rest)

    # 3) 전체 라벨 결합
    labels = np.concatenate([labels_fit, labels_rest], axis=0)

    # 4) 클러스터별 개별 trace + 범례
    palette = (
        px.colors.qualitative.Plotly
        + px.colors.qualitative.Set3
        + px.colors.qualitative.Dark24
        + px.colors.qualitative.Bold
        + px.colors.qualitative.Safe
    )

    uniq = np.unique(labels)
    uniq_sorted = [-1] + [u for u in uniq if u != -1]   # Noise 먼저

    # 범례 표시 제한(필요 시)
    show_legend_for = set(uniq_sorted if max_legend_clusters is None
                          else uniq_sorted[:max_legend_clusters])

    traces = []
    color_id = 0
    for u in uniq_sorted:
        mask = labels == u
        if not mask.any():
            continue

        if u == -1:
            name = "Noise"
            color = "lightgray"
        else:
            name = f"Cluster {int(u)}"
            color = palette[color_id % len(palette)]
            color_id += 1

        traces.append(
            go.Scatter3d(
                x=X[mask, 0], y=X[mask, 1], z=X[mask, 2],
                mode="markers",
                marker=dict(size=marker_size, opacity=opacity, color=color),
                name=name,
                showlegend=(u in show_legend_for),
                hovertemplate=("UMAP-1=%{x:.6f}<br>UMAP-2=%{y:.6f}<br>"
                               "UMAP-3=%{z:.6f}<br>"+f"label={name}"+
                               "<extra></extra>")
            )
        )

    fig = go.Figure(
        data=traces,
        layout=go.Layout(
            title=f"UMAP 3D with HDBSCAN (half-fit → half-predict) "
                  f"| noise={(labels==-1).mean()*100:.1f}%",
            scene=dict(
                xaxis_title="UMAP-1", yaxis_title="UMAP-2", zaxis_title="UMAP-3",
                aspectmode="data"
            ),
            margin=dict(l=0, r=0, b=0, t=48),
            legend=dict(itemsizing="trace")
        )
    )
    fig.write_html(output_html, auto_open=False)
    return labels

'''
X = pd.read_csv("emb.csv")[["UMAP-1","UMAP-2","UMAP-3"]].to_numpy()

labels = hdbscan_fit_plot_legend(
    X,
    output_html="umap3d_hdbscan_legend.html",
    min_cluster_size=600,
    min_samples=300,
    cluster_selection_method="leaf",
    cluster_selection_epsilon=0.0,
    metric="euclidean",
    marker_size=2,
    opacity=0.85,
    max_legend_clusters=None  # 너무 많으면 30처럼 제한 가능
)
'''
def hdbscan_fit_plot_singletrace(
    emb3d,
    output_html: str = "umap3d_hdbscan_singletrace.html",
    # --- HDBSCAN ---
    min_cluster_size: int = 300,
    min_samples: int = 150,
    cluster_selection_method: str = "leaf",
    cluster_selection_epsilon: float = 0.0,
    metric: str = "euclidean",
    # --- 학습 표본 선택 ---
    fit_ratio: float = 0.5,            # 전체 중 학습에 쓸 비율(0~1]. fit_count가 우선
    fit_count: int | None = None,      # 학습에 쓸 개수(명시 시 우선). None이면 fit_ratio 사용
    fit_mode: str = "random",          # "random" | "head" | "tail"
    random_state: int = 42,
    # --- 시각화 ---
    marker_size: int = 2,
    opacity: float = 0.85,
    plot_max: int | None = 120_000,    # 렌더링용 최대 점수
    colorscale: str = "Turbo",
    show_scale: bool = False
):
    """
    UMAP 3D 임베딩을 받아:
      1) 일부 표본으로 HDBSCAN fit (random/head/tail)
      2) 나머지 포인트 approximate_predict
      3) 단일 trace 색으로 라벨 표시해 HTML 저장

    Returns
    -------
    labels : (N,) int ndarray  # -1은 노이즈
    """
    # --- 입력 정리 ---
    X = emb3d.values if isinstance(emb3d, pd.DataFrame) else np.asarray(emb3d)
    X = X.astype(np.float32, copy=False)
    if X.ndim != 2 or X.shape[1] != 3 or X.shape[0] < 2:
        raise ValueError("emb3d는 (N,3) 형태여야 합니다.")

    n = X.shape[0]

    # --- 학습 표본 선택 ---
    if fit_count is None:
        if not (0 < fit_ratio <= 1.0):
            raise ValueError("fit_ratio는 (0,1] 범위여야 합니다.")
        k = max(1, int(np.ceil(n * fit_ratio)))
    else:
        if fit_count <= 0 or fit_count > n:
            raise ValueError("fit_count는 1..N 범위여야 합니다.")
        k = int(fit_count)

    if fit_mode not in {"random", "head", "tail"}:
        raise ValueError('fit_mode는 "random" | "head" | "tail" 중 하나여야 합니다.')

    if fit_mode == "random":
        rng = np.random.default_rng(random_state)
        fit_idx = rng.choice(n, size=k, replace=False)
        rest_mask = np.ones(n, dtype=bool)
        rest_mask[fit_idx] = False
        rest_idx = np.nonzero(rest_mask)[0]
    elif fit_mode == "head":
        fit_idx = np.arange(k)
        rest_idx = np.arange(k, n)
    else:  # tail
        fit_idx = np.arange(n - k, n)
        rest_idx = np.arange(0, n - k)

    X_fit = X[fit_idx]
    X_rest = X[rest_idx]

    # --- HDBSCAN 학습 & 예측 ---
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=cluster_selection_method,
        cluster_selection_epsilon=cluster_selection_epsilon,
        metric=metric,
        prediction_data=True,         # approximate_predict 필요
        approx_min_span_tree=True,
        core_dist_n_jobs=1,
    )
    labels_fit = clusterer.fit_predict(X_fit)
    labels_rest, _ = approximate_predict(clusterer, X_rest)

    # 전체 라벨 재조립 (원래 순서 유지)
    labels = np.empty(n, dtype=int)
    labels[fit_idx] = labels_fit
    labels[rest_idx] = labels_rest

    # --- 단일 trace 시각화(성능 모드) ---
    # -1을 포함한 정수라벨을 색 값으로 직접 사용 (colorbar 미사용 시도 깔끔)
    # 필요 시 샘플링
    if plot_max is not None and n > plot_max:
        rng = np.random.default_rng(123)
        vidx = rng.choice(n, size=plot_max, replace=False)
        Xv, Lv = X[vidx], labels[vidx]
    else:
        Xv, Lv = X, labels

    trace = go.Scatter3d(
        x=Xv[:, 0], y=Xv[:, 1], z=Xv[:, 2],
        mode="markers",
        marker=dict(
            size=marker_size,
            opacity=opacity,
            color=Lv.astype(float),
            colorscale=colorscale,
            showscale=show_scale,
            colorbar=dict(title="label (-1=noise)") if show_scale else None
        ),
        hovertemplate=("UMAP-1=%{x:.6f}<br>"
                       "UMAP-2=%{y:.6f}<br>"
                       "UMAP-3=%{z:.6f}<br>"
                       "label=%{marker.color:.0f}<extra></extra>"),
        name="points"
    )

    noise_pct = (labels == -1).mean() * 100.0
    fig = go.Figure(
        data=[trace],
        layout=go.Layout(
            title=f"HDBSCAN on UMAP "
                  f"(fit: {fit_mode} k={k}/{n}) | noise={noise_pct:.1f}%",
            scene=dict(xaxis_title="UMAP-1", yaxis_title="UMAP-2", zaxis_title="UMAP-3", aspectmode="data"),
            margin=dict(l=0, r=0, b=0, t=48)
        )
    )
    fig.write_html(output_html, auto_open=False)
    return labels
'''
X = pd.read_csv("emb.csv")[["UMAP-1","UMAP-2","UMAP-3"]].to_numpy()

labels = hdbscan_fit_plot_singletrace(
    X,                                # (N,3) numpy 배열 or DataFrame
    output_html="umap3d_hdbscan_rand200k.html",
    min_cluster_size=800,
    min_samples=200,
    fit_count=200_000,                # 개수 우선
    fit_mode="random",
    random_state=42,
    plot_max=60_000,                  # 렌더링 샘플링
    show_scale=False
)
)
'''
def emb_3D_time(embedding, colormap='rainbow', point_size=1):
    """
    3D 임베딩 결과를 시간 흐름에 따라 색으로 시각화하는 함수

    Parameters:
    - embedding: (N, 3) numpy array, 3D UMAP or t-SNE 결과
    - colormap: matplotlib colormap 이름 (기본: 'rainbow')
    - point_size: scatter plot 점 크기 (기본: 1)
    """
    n_points = embedding.shape[0]
    colors = np.linspace(0, 1, n_points)  # 시간 흐름

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    sc = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        embedding[:, 2],
        c=colors,
        cmap=colormap,
        s=point_size,
        alpha=0.8
    )

    ax.set_title("3D Embedding with Temporal Coloring")
    fig.colorbar(sc, ax=ax, label='Time Progression (0=start, 1=end)')
    plt.tight_layout()
    plt.show()


def cluster_3D (embedding, cluster_labels): 
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1], embedding[:, 2],
                        c=cluster_labels, cmap='tab20', s=1, alpha=0.6)

    ax.set_title("3D UMAP Embedding with HDBSCAN Clusters")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_zlabel("UMAP-3")
    plt.colorbar(scatter, label='Cluster Label')
    plt.tight_layout()
    plt.show()


def simple_big_cluster(
    emb_path: str,
    labels_path: str,
    output_html: str = "umap3d_simple_big_cluster.html",
    marker_size: int = 2,
    opacity: float = 0.85,
    legend_cap: int | None = None,     # 범례에 노출할 최대 클러스터 수 (None이면 모두)
    plot_max: int | None = 150_000,    # 시각화 최대 점수(너무 크면 브라우저가 힘들어해요)
):
    """
    임베딩(emb.npy 또는 emb.csv)과 labels.npy를 받아
    노이즈(회색) + 클러스터(다양한 색)로 3D 산점도를 HTML로 저장.

    Args
    ----
    emb_path : str
        "emb.npy" 또는 "emb.csv" (CSV면 앞의 3개 컬럼 또는 'UMAP-1','UMAP-2','UMAP-3' 사용)
    labels_path : str
        "labels.npy" (HDBSCAN 라벨; -1은 노이즈)
    output_html : str
        저장할 HTML 파일명
    marker_size : int
        점 크기
    opacity : float
        점 투명도
    legend_cap : int | None
        너무 많은 클러스터일 때 범례에 노출할 개수 제한
    plot_max : int | None
        시각화에 사용할 최대 점수 (None이면 전체 표시)

    Returns
    -------
    str : 생성된 HTML 파일 경로
    """
    emb_path = Path(emb_path)
    labels_path = Path(labels_path)

    # --- 1) 임베딩 로드 ---
    if emb_path.suffix.lower() == ".npy":
        X = np.load(emb_path)
    elif emb_path.suffix.lower() == ".csv":
        df = pd.read_csv(emb_path)
        cols = list(df.columns)
        # 컬럼명이 명확하면 그걸 사용, 아니면 앞의 3개 컬럼
        if {"UMAP-1","UMAP-2","UMAP-3"}.issubset(cols):
            X = df[["UMAP-1","UMAP-2","UMAP-3"]].to_numpy()
        else:
            X = df.iloc[:, :3].to_numpy()
    else:
        raise ValueError("emb_path는 .npy 또는 .csv 여야 합니다.")

    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError(f"임베딩은 (N,3) 형태여야 합니다. 현재 shape={X.shape}")

    # 유한값만 사용
    finite_mask = np.isfinite(X).all(axis=1)
    X = X[finite_mask]

    # --- 2) 라벨 로드 + 정합 체크 ---
    labels = np.load(labels_path)
    labels = np.asarray(labels)[finite_mask]  # 임베딩과 동일한 행만 유지
    if len(labels) != len(X):
        raise ValueError("임베딩과 라벨의 길이가 맞지 않습니다.")

    # --- 3) 시각화 샘플링(옵션) ---
    N = len(X)
    if plot_max is not None and N > plot_max:
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=plot_max, replace=False)
        Xv = X[idx]
        Lv = labels[idx]
    else:
        Xv, Lv = X, labels

    # --- 4) per-cluster trace + 범례 (노이즈 먼저 회색) ---
    palette = (
        px.colors.qualitative.Plotly
        + px.colors.qualitative.Set3
        + px.colors.qualitative.Dark24
        + px.colors.qualitative.Bold
        + px.colors.qualitative.Safe
    )
    uniq = np.unique(Lv)
    uniq_sorted = [-1] + [u for u in uniq if u != -1]  # 노이즈 먼저

    # 범례 길이 제한
    show_legend_for = set(uniq_sorted if legend_cap is None else uniq_sorted[:legend_cap])

    traces = []
    color_id = 0
    for u in uniq_sorted:
        m = (Lv == u)
        if not m.any():
            continue
        if u == -1:
            name = "Noise"
            color = "lightgray"
        else:
            name = f"Cluster {int(u)}"
            color = palette[color_id % len(palette)]
            color_id += 1

        traces.append(
            go.Scatter3d(
                x=Xv[m, 0], y=Xv[m, 1], z=Xv[m, 2],
                mode="markers",
                marker=dict(size=marker_size, opacity=opacity, color=color),
                name=name,
                showlegend=(u in show_legend_for),
                hovertemplate=("UMAP-1=%{x:.6f}<br>"
                               "UMAP-2=%{y:.6f}<br>"
                               "UMAP-3=%{z:.6f}<br>"
                               f"label={name}<extra></extra>"),
            )
        )

    noise_pct = (labels == -1).mean() * 100.0
    fig = go.Figure(
        data=traces,
        layout=go.Layout(
            title=f"UMAP 3D with HDBSCAN clusters | noise={noise_pct:.1f}%",
            scene=dict(
                xaxis_title="UMAP-1", yaxis_title="UMAP-2", zaxis_title="UMAP-3",
                aspectmode="data"
            ),
            margin=dict(l=0, r=0, b=0, t=48),
            legend=dict(itemsizing="trace")
        )
    )
    fig.write_html(output_html, auto_open=False)
    return output_html
'''
html_path = simple_big_cluster(
    emb_path="emb.npy",          # 또는 "emb.csv"
    labels_path="labels.npy",
    output_html="simple_big_cluster.html",
    marker_size=2,
    opacity=0.85,
    legend_cap=None,             # 범례 모두 노출 (많으면 예: 30 으로 제한)
    plot_max=150_000             # 너무 크면 60_000 정도로 낮추세요
)
'''
def emb_hdbscan_fit_plot(
    emb_train_npy: str,              # 학습용 임베딩 .npy (N,3)
    new_points_npy: str,             # 예측 대상 임베딩 .npy (M,3)
    output_html: str = "emb_hdbscan_fit_predict_singletrace.html",
    # HDBSCAN 파라미터
    min_cluster_size: int = 300,
    min_samples: int = 150,
    cluster_selection_method: str = "leaf",
    cluster_selection_epsilon: float = 0.0,
    metric: str = "euclidean",
    # 시각화/성능 옵션
    fit_fraction: float = 1.0,          # emb_train 중 앞 비율만 학습
    bg_plot_max: int | None = 150_000,  # 배경(학습 데이터) 최대 표시 개수
    new_plot_max: int | None = None,    # 새 포인트 최대 표시 개수(None=전부)
    marker_size_bg: int = 2,
    marker_size_new: int = 2,
    opacity_bg: float = 0.25,
    opacity_new: float = 0.9,
    colorscale: str = "Turbo",          # 단일 trace 색상표
    show_scale: bool = True             # 색상바 표시
):
    """
    emb_train_npy로 HDBSCAN을 학습하고, new_points_npy를 approximate_predict로 라벨링.
    새 포인트는 **단일 trace**에 color=new_labels 로 매핑해 HTML로 저장.
    반환: 새 포인트 라벨 (M,)
    """
    # --- 1) 로드 & 검증 ---
    X_train_full = np.load(emb_train_npy).astype(np.float32, copy=False)
    X_new = np.load(new_points_npy).astype(np.float32, copy=False)
    if X_train_full.ndim != 2 or X_train_full.shape[1] != 3:
        raise ValueError(f"emb_train shape must be (N,3); got {X_train_full.shape}")
    if X_new.ndim != 2 or X_new.shape[1] != 3:
        raise ValueError(f"new_points shape must be (M,3); got {X_new.shape}")

    X_train_full = X_train_full[np.isfinite(X_train_full).all(axis=1)]
    X_new = X_new[np.isfinite(X_new).all(axis=1)]

    # --- 2) 학습 서브셋 선택 ---
    if not (0 < fit_fraction <= 1.0):
        raise ValueError("fit_fraction must be in (0,1].")
    split = max(1, int(len(X_train_full) * fit_fraction))
    X_fit = X_train_full[:split]

    # --- 3) HDBSCAN 학습 ---
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=cluster_selection_method,
        cluster_selection_epsilon=cluster_selection_epsilon,
        metric=metric,
        prediction_data=True,
        approx_min_span_tree=True,
        core_dist_n_jobs=1,
    )
    _ = clusterer.fit_predict(X_fit)  # 학습만

    # --- 4) 새 포인트 라벨 예측 ---
    new_labels, strengths = approximate_predict(clusterer, X_new)

    # --- 5) 샘플링(성능) ---
    # 배경
    if bg_plot_max is not None and len(X_train_full) > bg_plot_max:
        rng = np.random.default_rng(42)
        idx_bg = rng.choice(len(X_train_full), size=bg_plot_max, replace=False)
        X_bg = X_train_full[idx_bg]
    else:
        X_bg = X_train_full
    # 새 포인트
    if new_plot_max is not None and len(X_new) > new_plot_max:
        rng = np.random.default_rng(43)
        idx_new = rng.choice(len(X_new), size=new_plot_max, replace=False)
        Xn = X_new[idx_new]
        Ln = new_labels[idx_new]
    else:
        Xn, Ln = X_new, new_labels

    # --- 6) Plotly: 배경(회색 1 trace) + 새 포인트(단일 trace) ---
    traces = []

    # 배경 (회색)
    traces.append(
        go.Scatter3d(
            x=X_bg[:, 0], y=X_bg[:, 1], z=X_bg[:, 2],
            mode="markers",
            marker=dict(size=marker_size_bg, opacity=opacity_bg, color="lightgray"),
            name="Background (train)",
            showlegend=True,
            hovertemplate="UMAP-1=%{x:.6f}<br>UMAP-2=%{y:.6f}<br>UMAP-3=%{z:.6f}<extra></extra>",
        )
    )

    # 새 포인트 단일 trace (라벨을 색으로 직접 매핑)
    # 색 범위를 깔끔히 하려고 cmin/cmax를 정수 경계로 맞춤
    cmin = int(Ln.min())
    cmax = int(Ln.max())
    traces.append(
        go.Scatter3d(
            x=Xn[:, 0], y=Xn[:, 1], z=Xn[:, 2],
            mode="markers",
            marker=dict(
                size=marker_size_new,
                opacity=opacity_new,
                color=Ln.astype(float),   # 숫자 라벨을 바로 색으로
                colorscale=colorscale,
                showscale=show_scale,
                colorbar=dict(title="Cluster label<br>(-1=noise)")
            ),
            name="New points (single trace)",
            hovertemplate=("UMAP-1=%{x:.6f}<br>"
                           "UMAP-2=%{y:.6f}<br>"
                           "UMAP-3=%{z:.6f}<br>"
                           "label=%{marker.color:.0f}<extra></extra>"),
        )
    )

    noise_pct = (new_labels == -1).mean() * 100.0
    fig = go.Figure(
        data=traces,
        layout=go.Layout(
            title=f"HDBSCAN fit on emb.npy → predict new (single-trace) | noise(new)={noise_pct:.1f}%",
            scene=dict(xaxis_title="UMAP-1", yaxis_title="UMAP-2", zaxis_title="UMAP-3", aspectmode="data"),
            margin=dict(l=0, r=0, b=0, t=48),
            legend=dict(itemsizing="trace"),
        )
    )
    fig.write_html(output_html, auto_open=False)
    return new_labels
'''
new_labels = emb_hdbscan_fit_plot(
    emb_train_npy="emb.npy",          # 학습용 (N,3)
    new_points_npy="new_points.npy",  # 예측 대상 (M,3)
    output_html="fit_predict_singletrace.html",
    min_cluster_size=600,
    min_samples=300,
    cluster_selection_method="leaf",
    fit_fraction=1.0,                 # 0.5로 줄이면 앞 절반만 학습
    bg_plot_max=120_000,              # 배경 샘플 수 제한
    new_plot_max=None,                # 새 포인트는 전부 표시 (필요하면 수치 지정)
    marker_size_new=2,
    colorscale="Turbo",
    show_scale=True
)
'''