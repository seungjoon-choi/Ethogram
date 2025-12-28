import numpy as np
import pandas as pd
import umap
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min

def umap_small_fit(
    data,
    sample_method="random",      # 'random' | 'kmeans_centroid' | 'kmeans_medoid'
    sample_size=100_000,         # sample_method='random'일 때 사용
    kmeans_k=5_000,              # kmeans 방식일 때 대표점 개수
    n_neighbors=100,
    min_dist=0.05,
    metric="euclidean",
    random_state=42,
    to_float32=True,
    verbose=True,
):
    """
    큰 데이터에서 소표본(랜덤 또는 K-means 기반 대표점)으로 UMAP을 학습(fit)하는 함수.
    PCA는 사용하지 않음.

    Args:
        data: np.ndarray 또는 pd.DataFrame (n_samples, n_features)
        sample_method: 'random' | 'kmeans_centroid' | 'kmeans_medoid'
        sample_size: 랜덤 샘플 개수
        kmeans_k: K-means 대표점 개수
        n_neighbors, min_dist, metric, random_state: UMAP 하이퍼파라미터
        to_float32: 메모리 절약용 dtype 변환
        verbose: 진행 로그 출력 여부

    Returns:
        dict:
          - 'umap': 학습된 UMAP 객체
          - 'X_train': UMAP이 학습된 표본
          - 'train_indices': 원본 인덱스 (random/medoid일 때만 의미 있음; centroid는 None)
          - 'config': 사용된 설정
    """
    # --- 데이터 준비 ---
    if isinstance(data, pd.DataFrame):
        X = data.values
    else:
        X = np.asarray(data)
    if to_float32 and X.dtype != np.float32:
        X = X.astype(np.float32, copy=False)

    N, D = X.shape
    if verbose:
        print(f"[umap_small_fit] Input: {N:,}×{D}, dtype={X.dtype}")

    # --- 표본 선택 ---
    train_indices = None
    if sample_method == "random":
        m = min(sample_size, N)
        rng = np.random.default_rng(random_state)
        train_indices = rng.choice(N, size=m, replace=False)
        X_train = X[train_indices]
        if verbose: print(f"[umap_small_fit] Random sample: {X_train.shape}")

    elif sample_method in ("kmeans_centroid", "kmeans_medoid"):
        if verbose: print(f"[umap_small_fit] K-means ({sample_method}) with k={kmeans_k}")
        km = KMeans(n_clusters=kmeans_k, n_init="auto", random_state=random_state)
        km.fit(X)
        if sample_method == "kmeans_centroid":
            X_train = km.cluster_centers_
            train_indices = None
        else:  # kmeans_medoid: 실제 데이터 중 중심에 가장 가까운 점 사용
            closest_idx, _ = pairwise_distances_argmin_min(km.cluster_centers_, X)
            X_train = X[closest_idx]
            train_indices = closest_idx
        if verbose: print(f"[umap_small_fit] Prototypes: {X_train.shape}")

    else:
        raise ValueError("sample_method must be 'random', 'kmeans_centroid', or 'kmeans_medoid'.")

    # --- UMAP 학습 ---
    if verbose: print("[umap_small_fit] Fitting UMAP...")
    umap_model = umap.UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
        low_memory=True,
        verbose=verbose,
    )
    umap_model.fit(X_train)

    return {
        "umap": umap_model,
        "X_train": X_train,
        "train_indices": train_indices,
        "config": dict(
            sample_method=sample_method,
            sample_size=sample_size,
            kmeans_k=kmeans_k,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            random_state=random_state,
        ),
    }

def umap_transform(fit_obj, data, to_float32=True):
    """umap_small_fit 결과로 새/전체 데이터를 transform (PCA 없이)"""
    if isinstance(data, pd.DataFrame):
        X = data.values
    else:
        X = np.asarray(data)
        
    if to_float32 and X.dtype != np.float32:
        X = X.astype(np.float32, copy=False)
        
    return fit_obj["umap"].transform(X)


'''
df = pd.read_csv("4_oriented.csv")

# 1) 소표본으로 UMAP 학습 (랜덤 샘플 100k)
fit_obj = umap_small_fit(
    data=df,                  # DataFrame 그대로 전달하면 열 필터링 없이 모두 사용
    sample_method="random",   # 'random' | 'kmeans_centroid' | 'kmeans_medoid'
    sample_size=100_000,      # random일 때만 사용 (데이터가 작으면 자동으로 전량 사용)
    kmeans_k=5_000,           # kmeans_* 일 때 대표점 개수
    n_neighbors=100,
    min_dist=0.05,
    metric="euclidean",
    random_state=42,
)

# 2) 전체 데이터 임베딩
embedding = umap_transform(fit_obj, df)
pd.DataFrame(embedding, columns=["UMAP-1","UMAP-2","UMAP-3"]).to_csv("umap_full.csv", index=False)
'''