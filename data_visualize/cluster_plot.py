import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from plotly.subplots import make_subplots
from collections import Counter

def plot_random_poses_by_cluster(
    data_3d,                 # (N,J,3) or (N,3J) or DataFrame with kp_* columns
    labels,                  # shape: (N,)
    connections,             # list[(j1,j2)]
    n_per_cluster=5,
    seed=None,
    title="3D Random Poses by Cluster",
    skip_noise=True,
    save_html=None,
    target_clusters=None     # None이면 전체, int 또는 리스트면 해당 클러스터만
):
    """
    선택된 클러스터에서 랜덤 포즈를 뽑아 3D skeleton으로 플로팅.
    각 샘플(포즈)은 서로 다른 색으로 표시.
    """

    # ---------- data_3d를 (N,J,3)로 변환 ----------
    if isinstance(data_3d, pd.DataFrame):
        kp_cols = [c for c in data_3d.columns if c.startswith("kp_")]
        if len(kp_cols) == 0:
            raise ValueError("DataFrame에 'kp_*' 형식의 관절 좌표 컬럼이 없습니다.")
        def sort_key(c):
            _, j, axis = c.split("_")
            axis_order = {"x": 0, "y": 1, "z": 2}
            return (int(j), axis_order[axis])
        kp_cols = sorted(kp_cols, key=sort_key)
        arr = data_3d[kp_cols].to_numpy()
        N, D = arr.shape
        if D % 3 != 0:
            raise ValueError(f"kp_ 컬럼 개수 {D}가 3의 배수가 아닙니다.")
        J = D // 3
        data_3d = arr.reshape(N, J, 3)
    else:
        arr = np.asarray(data_3d)
        if arr.ndim == 3 and arr.shape[2] == 3:
            data_3d = arr
        elif arr.ndim == 2:
            N, D = arr.shape
            if D % 3 != 0:
                raise ValueError(
                    f"2D data_3d의 feature 수 {D}가 3의 배수가 아닙니다. "
                    "frame/id 컬럼이 섞여 있다면 미리 제거하세요."
                )
            J = D // 3
            data_3d = arr.reshape(N, J, 3)
        else:
            raise ValueError(
                "data_3d는 (N,J,3) 또는 (N,3J) 배열이거나, kp_* 컬럼을 가진 DataFrame이어야 합니다."
            )

    # ---------- labels 체크 ----------
    labels = np.asarray(labels)
    assert labels.ndim == 1, "labels must be 1D"
    assert labels.shape[0] == data_3d.shape[0], \
        f"labels 길이({labels.shape[0]})와 data_3d N({data_3d.shape[0]})가 다릅니다."

    rng = np.random.default_rng(seed)

    # 축 범위
    x_min, x_max = float(data_3d[..., 0].min()), float(data_3d[..., 0].max())
    y_min, y_max = float(data_3d[..., 1].min()), float(data_3d[..., 1].max())
    z_min, z_max = float(data_3d[..., 2].min()), float(data_3d[..., 2].max())

    # 사용할 클러스터 목록
    unique_lbls = np.unique(labels)
    if skip_noise:
        unique_lbls = unique_lbls[unique_lbls != -1]

    if target_clusters is not None:
        if np.isscalar(target_clusters):
            target_clusters = [int(target_clusters)]
        else:
            target_clusters = list(map(int, target_clusters))
        unique_lbls = [lbl for lbl in unique_lbls if lbl in target_clusters]

    if len(unique_lbls) == 0:
        raise ValueError("선택된 조건에 맞는 클러스터가 없습니다.")

    unique_lbls = sorted(unique_lbls)

    # 샘플별 색상 팔레트 (충분히 길게)
    sample_palette = (
        px.colors.qualitative.Plotly +
        px.colors.qualitative.Set3 +
        px.colors.qualitative.Dark24 +
        px.colors.qualitative.Light24
    )

    fig = go.Figure()

    # ---------- 클러스터별 랜덤 포즈 플로팅 ----------
    for lbl in unique_lbls:
        idxs = np.where(labels == lbl)[0]
        if idxs.size == 0:
            continue

        if idxs.size > n_per_cluster:
            chosen = rng.choice(idxs, size=n_per_cluster, replace=False)
        else:
            chosen = idxs

        name_prefix = "Noise" if lbl == -1 else f"Cluster {lbl}"

        for k, i in enumerate(chosen):
            coords = data_3d[i]          # (J,3)
            xs, ys, zs = coords[:, 0], coords[:, 1], coords[:, 2]

            x_line, y_line, z_line = [], [], []
            for j1, j2 in connections:
                x_line += [xs[j1], xs[j2], None]
                y_line += [ys[j1], ys[j2], None]
                z_line += [zs[j1], zs[j2], None]

            color = sample_palette[k % len(sample_palette)]

            fig.add_trace(go.Scatter3d(
                x=x_line,
                y=y_line,
                z=z_line,
                mode="lines+markers",
                line=dict(width=2, color=color),
                marker=dict(size=4, color=color),
                name=f"{name_prefix} #{k+1}"
            ))

    # ---------- layout ----------
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(range=[x_min, x_max], title="X"),
            yaxis=dict(range=[y_min, y_max], title="Y"),
            zaxis=dict(range=[z_min, z_max], title="Z"),
            aspectmode="data",
        ),
        legend=dict(
            title="Each pose = different color",
            itemclick="toggleothers",
            itemdoubleclick="toggle"
        ),
        margin=dict(l=0, r=0, t=50, b=0),
    )

    if save_html is not None:
        fig.write_html(save_html, include_plotlyjs="cdn")

    return fig


'''

fig = plot_random_poses_by_cluster(
    data_3d=yawrot_3d,
    labels=labels_hdbscan,
    connections=connections,
    n_per_cluster=5,
    seed=42,
    target_clusters=3,
    title="Cluster 3 — Sampled Poses"
)
fig.show()
아니면
fig = plot_random_poses_by_cluster(
    data_3d=yawrot_3d,
    labels=labels_hdbscan,
    connections=[(9,10),(8,9),(7,3),(8,3),(3,6),(3,5),(3,4),(3,0),(0,1),(0,2)],
    n_per_cluster=5,
    seed=0,
    target_clusters=[2, 5, 7],
    title="Clusters 2,5,7 — Sampled Poses"
)
fig.show()

'''
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

def plot_embedding(
    embedding,
    labels,
    start=0,
    end=None,
    sample_rate=1.0,
    title="Partial UMAP Embedding",
    save_html=None
):
    """
    임베딩(UMAP 등) 일부만 3D로 시각화하는 함수.

    Parameters
    ----------
    embedding : np.ndarray (N, 2 or 3)
        UMAP, PHATE, PCA 등의 임베딩 결과.
    labels : np.ndarray (N,)
        클러스터 라벨 (-1은 noise).
    start : int
        시각화 시작 인덱스.
    end : int or None
        시각화 종료 인덱스 (None이면 전체).
    sample_rate : float
        0~1 사이. 데이터가 너무 많을 때 일부 샘플링 (예: 0.2 → 20%만 표시)
    title : str
        그래프 제목.
    save_html : str or None
        지정 시 해당 경로로 html 저장.

    Returns
    -------
    fig : plotly.graph_objects.Figure
        3D 시각화 객체.
    """

    # numpy 배열 변환
    embedding = np.asarray(embedding)
    labels = np.asarray(labels)

    if end is None:
        end = embedding.shape[0]
    emb = embedding[start:end]
    lbl = labels[start:end]

    # 샘플링 (랜덤 선택)
    if 0 < sample_rate < 1.0:
        N = len(emb)
        n_sample = int(N * sample_rate)
        idx = np.random.choice(N, n_sample, replace=False)
        emb = emb[idx]
        lbl = lbl[idx]

    # 차원 확인 (2D면 z=0 추가)
    if emb.shape[1] == 2:
        emb = np.column_stack([emb, np.zeros(len(emb))])

    # 색상 맵핑
    palette = (
        px.colors.qualitative.Plotly +
        px.colors.qualitative.Set3 +
        px.colors.qualitative.Light24 +
        px.colors.qualitative.Dark24
    )
    unique_lbls = sorted(np.unique(lbl))
    color_map = {l: palette[i % len(palette)] for i, l in enumerate(unique_lbls)}
    if -1 in unique_lbls:
        color_map[-1] = "lightgray"

    # 클러스터별로 점 찍기
    fig = go.Figure()
    for l in unique_lbls:
        mask = lbl == l
        name = "Noise" if l == -1 else f"Cluster {l}"
        fig.add_trace(go.Scatter3d(
            x=emb[mask, 0],
            y=emb[mask, 1],
            z=emb[mask, 2],
            mode="markers",
            marker=dict(size=2, color=color_map[l], opacity=0.7),
            name=name
        ))

    fig.update_layout(
        title=f"{title}  |  frames {start}–{end}  (sample={sample_rate*100:.0f}%)",
        scene=dict(
            xaxis_title="UMAP-1",
            yaxis_title="UMAP-2",
            zaxis_title="UMAP-3",
            aspectmode="data",
        ),
        legend=dict(
            title="Clusters",
            itemclick="toggleothers",
            itemdoubleclick="toggle"
        ),
        margin=dict(l=0, r=0, t=40, b=0)
    )

    if save_html is not None:
        fig.write_html(save_html, include_plotlyjs="cdn")
        print(f"✅ Saved to {save_html}")

    return fig
'''
embedding = np.load("umap_600_output_nowhiten_pca100.npy")
labels = np.load("labels_nowhiten_pca100.npy")


fig = plot_embedding(
    embedding,
    labels,
    start=0,
    end=53900,
    sample_rate=1.0,
    title="UMAP Partial"
)
fig.show()
'''

def plot_embedding_physical(
    rotated_data,
    embedding,
    labels,
    metric="k3_0_dist",   # "k3_0_dist", "k4_speed", "k9_10_dist"
    start=0,
    end=None,
    sample_rate=1.0,
    title=None,
    save_html=None
):
    """
    UMAP embedding 상에서 특정 물리량의 크기를 색으로 표현하여 시각화.

    Parameters
    ----------
    rotated_data : np.ndarray or pd.DataFrame
        - (N, J, 3) 또는 (N, 3J) 또는 kp_* 컬럼이 있는 DataFrame
        - rotate_fix된 3D skeleton 데이터
    embedding : np.ndarray (N, d)
        - UMAP / PCA / 기타 임베딩 결과
    labels : np.ndarray (N,)
        - 클러스터 라벨 (hover 정보로 사용)
    metric : str
        - "k3_0_dist" : keypoint 3과 0 사이의 거리
        - "k4_speed"  : keypoint 4의 속도 (프레임 간 변화량)
        - "k9_10_dist": keypoint 9와 10 사이의 거리
    start, end : int
        - 시각화할 frame 구간 인덱스 (Python 슬라이싱 규칙, end는 포함 X)
    sample_rate : float (0 < sample_rate <= 1.0)
        - 구간이 너무 클 때 랜덤 서브샘플링 비율
    title : str or None
        - Plot 제목. None이면 metric에 따라 자동 생성.
    save_html : str or None
        - 지정 시 해당 경로로 interactive HTML 저장

    Returns
    -------
    fig : plotly.graph_objects.Figure
    """

    # -------- 0) 배열 정리 --------
    emb = np.asarray(embedding)
    lbl = np.asarray(labels)

    # rotated_data를 (N, J, 3)로 통일
    if isinstance(rotated_data, pd.DataFrame):
        kp_cols = [c for c in rotated_data.columns if c.startswith("kp_")]
        if len(kp_cols) == 0:
            raise ValueError("DataFrame에 'kp_*' 관절 좌표 컬럼이 없습니다.")
        def sort_key(c):
            _, j, axis = c.split("_")
            axis_order = {"x": 0, "y": 1, "z": 2}
            return (int(j), axis_order[axis])
        kp_cols = sorted(kp_cols, key=sort_key)
        arr = rotated_data[kp_cols].to_numpy()
        N, D = arr.shape
        if D % 3 != 0:
            raise ValueError("kp_ 컬럼 개수가 3의 배수가 아닙니다.")
        J = D // 3
        data3d = arr.reshape(N, J, 3)
    else:
        arr = np.asarray(rotated_data)
        if arr.ndim == 3 and arr.shape[2] == 3:
            data3d = arr
        elif arr.ndim == 2:
            N, D = arr.shape
            if D % 3 != 0:
                raise ValueError(
                    f"2D rotated_data feature 수 {D}가 3의 배수가 아닙니다. "
                    "frame/id 컬럼이 섞여 있다면 미리 제거하세요."
                )
            J = D // 3
            data3d = arr.reshape(N, J, 3)
        else:
            raise ValueError(
                "rotated_data는 (N,J,3) 또는 (N,3J) 또는 kp_* DataFrame이어야 합니다."
            )

    N = data3d.shape[0]
    assert emb.shape[0] == N, "embedding과 rotated_data의 N이 다릅니다."
    assert lbl.shape[0] == N, "labels와 rotated_data의 N이 다릅니다."

    # -------- 1) physical metric 계산 --------
    # kp index: 0,3,4,9,10 이 있다고 가정 (이미 쓰던 인덱스 기준)
    k0 = data3d[:, 0, :]   # (N,3)
    k3 = data3d[:, 3, :]
    k4 = data3d[:, 4, :]
    k9 = data3d[:, 9, :]
    k10 = data3d[:,10, :]

    # 1) keypoint3 - 0 거리
    k3_0_dist = np.linalg.norm(k3 - k0, axis=1)

    # 2) keypoint4 속도 (프레임 간 차이)
    k4_diff = np.linalg.norm(np.diff(k4, axis=0), axis=1)
    k4_speed = np.concatenate([[k4_diff[0]], k4_diff])  # 길이 N 맞추기

    # 3) keypoint9 - 10 거리
    k9_10_dist = np.linalg.norm(k9 - k10, axis=1)

    metric_map = {
        "k3_0_dist": k3_0_dist,
        "k4_speed": k4_speed,
        "k9_10_dist": k9_10_dist,
    }
    if metric not in metric_map:
        raise ValueError(f"metric은 'k3_0_dist', 'k4_speed', 'k9_10_dist' 중 하나여야 합니다. (입력: {metric})")

    values = metric_map[metric]

    # -------- 2) 구간 자르기 --------
    if end is None or end > N:
        end = N
    if start < 0:
        start = 0
    if start >= end:
        raise ValueError("start/end 인덱스 범위를 확인하세요.")

    emb_seg = emb[start:end]
    lbl_seg = lbl[start:end]
    val_seg = values[start:end]

    # -------- 3) 샘플링 --------
    if 0 < sample_rate < 1.0:
        M = emb_seg.shape[0]
        n_sample = max(1, int(M * sample_rate))
        idx = np.random.choice(M, size=n_sample, replace=False)
        emb_seg = emb_seg[idx]
        lbl_seg = lbl_seg[idx]
        val_seg = val_seg[idx]

    # -------- 4) 임베딩 차원 2D인 경우 z=0 추가 --------
    if emb_seg.shape[1] == 2:
        emb_seg = np.column_stack([emb_seg, np.zeros(emb_seg.shape[0])])

    # -------- 5) 색상 스케일 설정 (연속값) --------
    # 값이 너무 치우쳐 있으면 시각화를 위해 정규화하거나 percentile clip 가능
    v_min = float(np.percentile(val_seg, 2))
    v_max = float(np.percentile(val_seg, 98))
    if v_min == v_max:
        v_min, v_max = float(val_seg.min()), float(val_seg.max())

    # -------- 6) Plotly 3D scatter --------
    if title is None:
        title = f"Embedding colored by {metric}  (frames {start}–{end})"

    hover_text = [
        f"idx={start+i}, label={int(l)}, value={v:.4f}"
        for i, (l, v) in enumerate(zip(lbl_seg, val_seg))
    ]

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=emb_seg[:, 0],
                y=emb_seg[:, 1],
                z=emb_seg[:, 2],
                mode="markers",
                marker=dict(
                    size=2,
                    color=val_seg,
                    colorscale="Viridis",
                    cmin=v_min,
                    cmax=v_max,
                    showscale=True,
                    colorbar=dict(title=metric),
                    opacity=0.8,
                ),
                text=hover_text,
                hovertemplate=(
                    "x:%{x:.3f}, y:%{y:.3f}, z:%{z:.3f}<br>" +
                    "%{text}<extra></extra>"
                ),
                name=metric,
            )
        ]
    )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="UMAP-1",
            yaxis_title="UMAP-2",
            zaxis_title="UMAP-3",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, t=40, b=0),
    )

    if save_html is not None:
        fig.write_html(save_html, include_plotlyjs="cdn")
        print(f"✅ Saved to {save_html}")

    return fig
'''
rot = np.load("rotated_data_merged_fix.npy")          # (N,J,3)
emb = np.load("umap_600_output_nowhiten_pca100.npy")  # (N,d)
lab = np.load("labels_nowhiten_pca100.npy")           # (N,)

fig = plot_embedding_physical(
    rotated_data=rot,
    embedding=emb,
    labels=lab,
    metric="k3_0_dist",
    start=0,
    end=50000,
    sample_rate=0.3,
    title="K3-0 distance on embedding"
)
fig.show()
'''

import numpy as np
import pandas as pd
import colorsys
import plotly.graph_objects as go
import plotly.express as px

def plot_embedding_label_physical(
    rotated_data,
    embedding,
    labels,
    metric="k4_speed",
    start=0,
    end=None,
    sample_rate=1.0,
    title=None,
    save_html=None
):
    """
    label 색상을 유지하면서 physical data 크기를 밝기로 표현한 3D scatter plot.

    - 각 클러스터는 고유 색상
    - 같은 클러스터 내에서는 physical 값이 클수록 더 밝게 표시
    """

    # --- data 준비 ---
    emb = np.asarray(embedding)
    lbl = np.asarray(labels)

    # rotated_data -> (N, J, 3)
    if isinstance(rotated_data, pd.DataFrame):
        kp_cols = sorted(
            [c for c in rotated_data.columns if c.startswith("kp_")],
            key=lambda c: (int(c.split("_")[1]), {"x":0,"y":1,"z":2}[c.split("_")[2]])
        )
        arr = rotated_data[kp_cols].to_numpy()
        N, D = arr.shape
        J = D // 3
        data3d = arr.reshape(N, J, 3)
    else:
        arr = np.asarray(rotated_data)
        if arr.ndim == 2: arr = arr.reshape(arr.shape[0], -1, 3)
        data3d = arr

    N = data3d.shape[0]
    if end is None: end = N
    emb = emb[start:end]
    lbl = lbl[start:end]
    data3d = data3d[start:end]

    # --- metric 계산 ---
    k0, k3, k4, k9, k10 = data3d[:,0], data3d[:,3], data3d[:,4], data3d[:,9], data3d[:,10]
    k3_0 = np.linalg.norm(k3 - k0, axis=1)
    k4_v = np.linalg.norm(np.diff(k4, axis=0), axis=1)
    k4_v = np.concatenate([[k4_v[0]], k4_v])
    k9_10 = np.linalg.norm(k9 - k10, axis=1)
    metric_map = {"k3_0_dist": k3_0, "k4_speed": k4_v, "k9_10_dist": k9_10}
    values = metric_map[metric]

    # --- 샘플링 ---
    if 0 < sample_rate < 1.0:
        idx = np.random.choice(len(emb), int(len(emb)*sample_rate), replace=False)
        emb, lbl, values = emb[idx], lbl[idx], values[idx]

    # --- 색상 생성 ---
    base_colors = px.colors.qualitative.Plotly
    unique_lbls = sorted(np.unique(lbl))
    color_map = {l: base_colors[i % len(base_colors)] for i, l in enumerate(unique_lbls)}

    # label별 physical 값 정규화 후 밝기 조정
    rgb_colors = []
    for i, l in enumerate(lbl):
        base_rgb = tuple(int(color_map[l].lstrip("#")[j:j+2], 16)/255 for j in (0,2,4))
        h, s, v = colorsys.rgb_to_hsv(*base_rgb)
        vals = values[lbl == l]
        v_norm = (values[i] - vals.min()) / (vals.ptp() + 1e-8)
        v_new = 0.4 + 0.6*v_norm
        r,g,b = colorsys.hsv_to_rgb(h, s, v_new)
        rgb_colors.append(f"rgb({int(r*255)}, {int(g*255)}, {int(b*255)})")

    # --- 3D plot ---
    if emb.shape[1] == 2:
        emb = np.column_stack([emb, np.zeros(len(emb))])

    fig = go.Figure(go.Scatter3d(
        x=emb[:,0], y=emb[:,1], z=emb[:,2],
        mode="markers",
        marker=dict(size=3, color=rgb_colors, opacity=0.9),
        text=[f"label={l}, val={v:.4f}" for l,v in zip(lbl,values)],
        hovertemplate="%{text}<extra></extra>"
    ))

    fig.update_layout(
        title=title or f"Embedding colored by {metric} (label hue + intensity)",
        scene=dict(aspectmode="data"),
        margin=dict(l=0,r=0,t=40,b=0)
    )

    if save_html:
        fig.write_html(save_html, include_plotlyjs="cdn")

    return fig
'''
rot = np.load("rotated_data_merged_fix.npy")
emb = np.load("umap_600_output_nowhiten_pca100.npy")
lab = np.load("labels_nowhiten_pca100.npy")

fig = plot_embedding_label_physical(
    rotated_data=rot,
    embedding=emb,
    labels=lab,
    metric="k4_speed",      # 또는 "k3_0_dist", "k9_10_dist"
    start=0,
    end=40000,
    sample_rate=0.3,
    title="Cluster hue + physical intensity"
)
fig.show()
'''
def both_plot_evaluate(
    rotated_data,
    embedding,
    labels,
    metric="k4_speed",     # "k3_0_dist", "k4_speed", "k9_10_dist"
    start=0,
    end=None,
    top_pct=10.0,          # 상위 몇 %를 highlight 할지 (기본 10%)
    sample_rate=1.0,
    title=None,
    save_html=None,
    verbose=True
):
    """
    두 개의 3D subplot 생성 + 상위 top_pct% metric이 어느 클러스터에 많이 있는지 통계.

    왼쪽:
        - start:end 구간 embedding을 클러스터(label) 색으로 표시
    오른쪽:
        - 같은 구간 embedding을 회색 점으로 표시
        - 전체 프레임 기준 metric 상위 top_pct%에 속하는 점만 색칠 (Viridis) + colorbar

    추가:
        - highlight된 점들의 클러스터 분포를 계산하여 출력 및 반환.

    Returns
    -------
    fig : plotly.graph_objects.Figure
    stats : dict
        {
          "threshold": float,
          "total_high": int,
          "cluster_counts": {cluster: count},
          "cluster_ratios": {cluster: ratio},
        }
    """

    # ---------- 0) 입력 정리 ----------
    emb_all = np.asarray(embedding)
    lbl_all = np.asarray(labels)

    # rotated_data → (N,J,3)
    if isinstance(rotated_data, pd.DataFrame):
        kp_cols = [c for c in rotated_data.columns if c.startswith("kp_")]
        if not kp_cols:
            raise ValueError("DataFrame에 'kp_*' 관절 좌표 컬럼이 없습니다.")
        def sort_key(c):
            _, j, axis = c.split("_")
            axis_order = {"x": 0, "y": 1, "z": 2}
            return (int(j), axis_order[axis])
        kp_cols = sorted(kp_cols, key=sort_key)
        arr = rotated_data[kp_cols].to_numpy()
        N, D = arr.shape
        if D % 3 != 0:
            raise ValueError("kp_ 컬럼 개수가 3의 배수가 아닙니다.")
        J = D // 3
        data3d_all = arr.reshape(N, J, 3)
    else:
        arr = np.asarray(rotated_data)
        if arr.ndim == 3 and arr.shape[2] == 3:
            data3d_all = arr
        elif arr.ndim == 2:
            N, D = arr.shape
            if D % 3 != 0:
                raise ValueError("2D rotated_data feature 수가 3의 배수가 아닙니다.")
            J = D // 3
            data3d_all = arr.reshape(N, J, 3)
        else:
            raise ValueError("rotated_data는 (N,J,3), (N,3J) 또는 kp_* DataFrame이어야 합니다.")

    N = data3d_all.shape[0]
    assert emb_all.shape[0] == N and lbl_all.shape[0] == N, "N 길이가 서로 다릅니다."

    # ---------- 1) metric 전체 계산 (global percentile 용) ----------
    k0  = data3d_all[:, 0, :]
    k3  = data3d_all[:, 3, :]
    k4  = data3d_all[:, 4, :]
    k9  = data3d_all[:, 9, :]
    k10 = data3d_all[:,10, :]

    k3_0_dist_all  = np.linalg.norm(k3 - k0, axis=1)
    k4_diff_all    = np.linalg.norm(np.diff(k4, axis=0), axis=1)
    k4_speed_all   = np.concatenate([[k4_diff_all[0]], k4_diff_all])
    k9_10_dist_all = np.linalg.norm(k9 - k10, axis=1)

    metric_map_all = {
        "k3_0_dist":  k3_0_dist_all,
        "k4_speed":   k4_speed_all,
        "k9_10_dist": k9_10_dist_all,
    }
    if metric not in metric_map_all:
        raise ValueError("metric은 'k3_0_dist', 'k4_speed', 'k9_10_dist' 중 하나여야 합니다.")
    vals_all = metric_map_all[metric]

    # 전체에서 상위 top_pct% threshold
    thr = float(np.percentile(vals_all, 100.0 - top_pct))

    # ---------- 2) start:end 구간 잘라서 사용 ----------
    if end is None or end > N:
        end = N
    start = max(0, start)
    if start >= end:
        raise ValueError("start/end 범위를 확인하세요.")

    idx_range = np.arange(start, end)

    # 구간 내 샘플링
    if 0 < sample_rate < 1.0:
        n_sample = max(1, int(len(idx_range) * sample_rate))
        idx_range = np.random.choice(idx_range, size=n_sample, replace=False)
        idx_range.sort()

    emb = emb_all[idx_range]
    lbl = lbl_all[idx_range]
    vals = vals_all[idx_range]

    # emb 차원 맞추기
    if emb.shape[1] == 2:
        emb = np.column_stack([emb, np.zeros(emb.shape[0])])
    elif emb.shape[1] > 3:
        emb = emb[:, :3]

    # highlight 마스크 (global threshold 기준)
    is_high = vals >= thr

    # ---------- 3) 왼쪽: label-colored embedding ----------
    base_palette = (
        px.colors.qualitative.Plotly +
        px.colors.qualitative.Set3 +
        px.colors.qualitative.Dark24 +
        px.colors.qualitative.Light24
    )
    unique_lbls = sorted(np.unique(lbl))
    color_map = {l: base_palette[i % len(base_palette)] for i, l in enumerate(unique_lbls)}
    if -1 in color_map:
        color_map[-1] = "lightgray"

    # ---------- 4) 오른쪽: grey + high metric colored ----------
    grey_color = "rgba(180,180,180,0.3)"

    # high 값 범위를 colorbar용으로
    if np.any(is_high):
        vmin = float(np.percentile(vals[is_high], 2))
        vmax = float(np.percentile(vals[is_high], 98))
        if vmin == vmax:
            vmin, vmax = float(vals[is_high].min()), float(vals[is_high].max())
    else:
        vmin, vmax = float(vals.min()), float(vals.max())

    # ---------- 5) subplot 생성 ----------
    if title is None:
        title = f"UMAP Partial  |  frames {start}–{end}  (sample={sample_rate*100:.0f}%)"

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            "Cluster-colored embedding",
            f"Top {top_pct:.0f}% " + metric + " highlighted"
        )
    )

    # 왼쪽: 클러스터 색
    for l in unique_lbls:
        mask = (lbl == l)
        name = "Noise" if l == -1 else f"Cluster {int(l)}"
        fig.add_trace(
            go.Scatter3d(
                x=emb[mask, 0],
                y=emb[mask, 1],
                z=emb[mask, 2],
                mode="markers",
                marker=dict(size=2, color=color_map[l], opacity=0.8),
                name=name,
                showlegend=bool(l != -1),
            ),
            row=1, col=1
        )

    # 오른쪽: 회색 배경 점
    fig.add_trace(
        go.Scatter3d(
            x=emb[:, 0],
            y=emb[:, 1],
            z=emb[:, 2],
            mode="markers",
            marker=dict(size=2, color=grey_color),
            name="All (grey)",
            showlegend=False
        ),
        row=1, col=2
    )

    # 오른쪽: high만 색칠
    if np.any(is_high):
        fig.add_trace(
            go.Scatter3d(
                x=emb[is_high, 0],
                y=emb[is_high, 1],
                z=emb[is_high, 2],
                mode="markers",
                marker=dict(
                    size=3,
                    color=vals[is_high],
                    colorscale="Viridis",
                    cmin=vmin,
                    cmax=vmax,
                    showscale=True,
                    colorbar=dict(
                        title=metric,
                        len=0.8,
                        x=1.02
                    ),
                    opacity=0.95,
                ),
                name=f"Top {top_pct:.0f}% {metric}",
                showlegend=False,
                hovertemplate=metric + ": %{marker.color:.4f}<extra></extra>",
            ),
            row=1, col=2
        )

    # ---------- 6) layout ----------
    for scene_name in ["scene", "scene2"]:
        fig.update_layout(**{
            scene_name: dict(
                xaxis_title="UMAP-1",
                yaxis_title="UMAP-2",
                zaxis_title="UMAP-3",
                aspectmode="data",
            )
        })

    fig.update_layout(
        title=title,
        margin=dict(l=0, r=0, t=40, b=0),
    )

    if save_html is not None:
        fig.write_html(save_html, include_plotlyjs="cdn")
        if verbose:
            print(f"Saved to {save_html}")

    # ---------- 7) 상위 구간의 클러스터 분포 계산 ----------
    high_labels = lbl[is_high]
    cluster_counts = Counter(high_labels)
    total_high = int(high_labels.size)
    if total_high > 0:
        cluster_ratios = {int(c): cluster_counts[c] / total_high for c in cluster_counts}
    else:
        cluster_ratios = {}

    # 보기 좋게 정렬
    cluster_counts_sorted = dict(sorted(cluster_counts.items(), key=lambda x: -x[1]))
    cluster_ratios_sorted = {int(c): cluster_counts_sorted[c] / total_high
                             for c in cluster_counts_sorted} if total_high > 0 else {}

    if verbose:
        print(f"\n[ both_plot_evaluate ] metric = {metric}")
        print(f"Global top {top_pct:.1f}% threshold = {thr:.4f}")
        print(f"Highlighted points in this window: {total_high}")
        if total_high > 0:
            print("Cluster distribution among highlighted points:")
            for c, cnt in cluster_counts_sorted.items():
                name = "Noise" if c == -1 else f"Cluster {int(c)}"
                ratio = cnt / total_high
                print(f"  {name}: {cnt} ({ratio*100:.2f}%)")

    stats = {
        "threshold": thr,
        "total_high": total_high,
        "cluster_counts": dict(cluster_counts_sorted),
        "cluster_ratios": cluster_ratios_sorted,
    }

    return fig, stats
'''
rot = np.load("rotated_data_merged_fix.npy")
emb = np.load("umap_600_output_nowhiten_pca100.npy")
lab = np.load("labels_nowhiten_pca100.npy")

fig, stats = both_plot_evaluate(
    rotated_data=rot,
    embedding=emb,
    labels=lab,
    metric="k4_speed",     'k3_0_dist', 'k4_speed', 'k9_10_dist'
    start=53900,
    end=107800,
    top_pct=10.0,
    sample_rate=1.0,
    verbose=True
)
fig.show()
'''