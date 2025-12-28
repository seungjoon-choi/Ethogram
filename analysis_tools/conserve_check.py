import numpy as np

def bone_length_cluster(df_clustered, df_raw, kp1='kp_0', kp2='kp_1'):
    """
    클러스터별로 두 키포인트(kp1, kp2)의 유클리드 거리 평균 및 표준편차를 출력합니다.

    Parameters:
    - df_clustered: DataFrame with 'label' column (UMAP + HDBSCAN 결과)
    - df_raw: 원본 3D 좌표 데이터 (kp_0_x, kp_0_y, ... 형태)
    - kp1, kp2: 비교할 두 키포인트 이름 (기본: 'kp_0', 'kp_1')

    Returns:
    - cluster_stats: dictionary {label: {'mean': ..., 'std': ...}}
    """

    assert len(df_clustered) == len(df_raw), "두 DataFrame의 길이가 같아야 합니다."

    labels = df_clustered['label'].values
    cluster_stats = {}

    for label in np.unique(labels):
        if label == -1:
            continue  # 노이즈는 제외

        indices = np.where(labels == label)[0]
        distances = []

        for idx in indices:
            row = df_raw.iloc[idx]
            vec = np.array([
                row[f'{kp1}_x'] - row[f'{kp2}_x'],
                row[f'{kp1}_y'] - row[f'{kp2}_y'],
                row[f'{kp1}_z'] - row[f'{kp2}_z'],
            ])
            distance = np.linalg.norm(vec)
            distances.append(distance)

        mean_d = np.mean(distances)
        std_d = np.std(distances)
        cluster_stats[label] = {'mean': mean_d, 'std': std_d}

        print(f"🧩 클러스터 {label}: 평균 거리 = {mean_d:.4f}, 표준편차 = {std_d:.4f}")

    return cluster_stats

'''
# df_clustered: embedding_with_cluster.csv 로부터 로드한 DataFrame
# df_raw: 3D 좌표 원본 데이터

stats = bone_length_cluster(df_clustered, df_raw)
'''