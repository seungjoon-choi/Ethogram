#실루엣 계수로 판단해야함
import os
import numpy as np
import matplotlib
#matplotlib.use("Agg")
#matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import pandas as pd
import umap
import hdbscan
from sklearn.metrics import silhouette_samples, silhouette_score

import pywt
from matplotlib.cm import get_cmap
from mpl_toolkits.mplot3d import Axes3D
from analysis_tools import analysis


def evaluate_hdbscan_silhouette(embedding_path="umap_embedding.csv", min_cluster_size=100, min_samples=20):
    """
    Load embedding from CSV, perform HDBSCAN clustering, and evaluate silhouette score.

    Args:
        embedding_path (str): Path to UMAP embedding CSV file
        min_cluster_size (int): HDBSCAN minimum cluster size
        min_samples (int): HDBSCAN minimum samples

    Returns:
        tuple: (labels, silhouette_score or None)
    """
    # 1. 임베딩 로드
    df = pd.read_csv(embedding_path)
    embedding = df.values  # shape: (n_samples, n_dims)

    # 2. 클러스터링
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    labels = clusterer.fit_predict(embedding)

    # 3. 실루엣 점수 계산 (노이즈 제외)
    mask = labels != -1
    if len(np.unique(labels[mask])) < 2:
        print("❌ 유효한 클러스터 수가 2개 미만이므로 실루엣 점수를 계산할 수 없습니다.")
        score = None
    else:
        score = silhouette_score(embedding[mask], labels[mask])
        print(f"✅ 실루엣 점수 (노이즈 제외): {score:.4f}")

    return labels, score

'''
labels, sil_score = evaluate_hdbscan_silhouette("umap_embedding.csv")
'''

def show_silhouette(embedding_path="umap_embedding.csv", min_cluster_size=300, min_samples=200):
    """
    HDBSCAN을 직접 사용해 클러스터링한 뒤, 실루엣 계수를 시각화합니다.
    """
    # 1. UMAP 임베딩 로드
    df = pd.read_csv(embedding_path)
    embedding = df.values

    # 2. HDBSCAN 클러스터링 수행
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    labels = clusterer.fit_predict(embedding)

    # 3. 노이즈 제외
    mask = labels != -1
    if len(np.unique(labels[mask])) < 2:
        print("❌ 유효한 클러스터 수가 2개 미만이라 실루엣 시각화를 할 수 없습니다.")
        return

    X = embedding[mask]
    lbl = labels[mask]

    # 4. 실루엣 계산
    sil_samples = silhouette_samples(X, lbl)
    avg_score = silhouette_score(X, lbl)
    print(f"✅ 평균 실루엣 점수: {avg_score:.4f}")

    # 5. 시각화
    unique_labels = np.unique(lbl)
    n_clusters = len(unique_labels)

    fig, ax = plt.subplots(figsize=(6, 6))
    y_lower = 0
    yticks = []

    for i, cluster in enumerate(unique_labels):
        cluster_sil = sil_samples[lbl == cluster]
        cluster_sil.sort()
        size = len(cluster_sil)
        y_upper = y_lower + size

        color = plt.cm.nipy_spectral(float(i) / n_clusters)
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_sil,
                         facecolor=color, edgecolor=color, alpha=0.7)
        yticks.append((y_lower + y_upper) / 2)
        y_lower = y_upper

    ax.axvline(x=avg_score, color="red", linestyle="--", label="Avg silhouette")
    ax.set_xlabel("The silhouette coefficient values")
    ax.set_ylabel("Cluster label")
    ax.set_yticks(yticks)
    ax.set_yticklabels(unique_labels)
    ax.set_xlim([-0.1, 1.0])
    ax.set_title(f"Number of Cluster : {n_clusters}\nSilhouette Score : {avg_score:.3f}")
    plt.tight_layout()
    plt.show()


'''
show_silhouette(
    "3data_umap_3d.csv",
    min_cluster_size=150,
    min_samples=20)

'''

def silhouette_graph(
    df,
    min_cluster_size=300,
    min_samples=50,                       # plot_hdbscan_3d_html와 동일
    cluster_selection_method="leaf",      # 동일
    cluster_selection_epsilon=0.0,        # 동일
    metric="euclidean",                   # 동일
    figsize=(6, 6),
    show=True,
):
    """
    HDBSCAN(leaf/euclidean 등) 설정을 plot_hdbscan_3d_html과 동일하게 맞춘
    실루엣 시각화 함수.

    Args:
        df : (n_samples, d) 임베딩 DataFrame 또는 ndarray
        min_cluster_size, min_samples, cluster_selection_method,
        cluster_selection_epsilon, metric : HDBSCAN 파라미터(3D HTML 버전과 동일)
        figsize : 플롯 크기
        show : True면 즉시 표시

    Returns:
        labels : np.ndarray, HDBSCAN 라벨 (-1은 노이즈)
        avg_score : float 또는 None (유효 클러스터<2이면 None)
    """
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import hdbscan
    from sklearn.metrics import silhouette_samples, silhouette_score

    # 1) 입력 배열화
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

    # 3) 노이즈 제외 후 유효성 확인
    mask = labels != -1
    uniq = np.unique(labels[mask])
    if len(uniq) < 2:
        print("❌ 유효한 클러스터 수가 2개 미만이라 실루엣 시각화를 할 수 없습니다.")
        return labels, None

    Xc = X[mask]
    lbl = labels[mask]

    # 4) 실루엣 계산 (metric 맞춰서)
    sil_samples = silhouette_samples(Xc, lbl, metric=metric)
    avg_score = silhouette_score(Xc, lbl, metric=metric)
    print(f"✅ 평균 실루엣 점수: {avg_score:.4f}  |  클러스터 수: {len(uniq)}")

    # 5) 플롯
    fig, ax = plt.subplots(figsize=figsize)
    y_lower = 0
    yticks = []

    for i, cl in enumerate(uniq):
        vals = np.sort(sil_samples[lbl == cl])
        size = len(vals)
        y_upper = y_lower + size
        color = plt.cm.nipy_spectral(float(i) / len(uniq))
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                         facecolor=color, edgecolor=color, alpha=0.7)
        yticks.append((y_lower + y_upper) / 2)
        y_lower = y_upper

    ax.axvline(x=avg_score, color="red", linestyle="--", label="Avg silhouette")
    ax.set_xlabel("Silhouette coefficient")
    ax.set_ylabel("Cluster label")
    ax.set_yticks(yticks)
    ax.set_yticklabels(uniq)
    ax.set_xlim([-0.1, 1.0])
    ax.set_title(f"Number of clusters: {len(uniq)}  |  Silhouette: {avg_score:.3f}")
    ax.legend(frameon=False)
    plt.tight_layout()
    if show:
        plt.show()

    return labels, avg_score
'''
df = pd.read_csv("umap_embedding.csv")
silhouette_graph(df, min_cluster_size=300, min_samples=200)

'''


