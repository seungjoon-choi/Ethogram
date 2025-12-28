import numpy as np
from collections import Counter

def detect_pmp_pattern(
    labels,
    embedding,
    min_seg_len=5,            # segment 최소 길이 (너무 짧은 건 버림)
    pause_seg_len=20,         # "충분히 긴" pause 판단용 (설명용, 실제 P/M은 속도로 결정)
    cluster_split_pct=50,     # 클러스터 평균 속도 기준 P/M 나누는 퍼센타일 (기본: median)
    verbose=True,
    top_k=20
):
    """
    Pause-Move-Pause(P-M-P) 패턴을 자동으로 탐지하는 함수.

    입력:
        labels    : (N,) int, HDBSCAN 등 클러스터 라벨 (-1 = noise)
        embedding : (N,d) float, UMAP/PCA 등 임베딩

    내부에서 수행하는 일:
        1) noise 보정 → clean_labels 생성
        2) 연속 라벨 segment 추출
        3) (N-1)차 임베딩 속도 계산
        4) 클러스터별 평균 속도 → 느린 클러스터 = P, 빠른 클러스터 = M
        5) segment 라벨 시퀀스에서
           - bigram (A->B), trigram (A->B->C) 카운트
           - 그 중 P-M-P 패턴만 골라 빈도 계산

    반환:
        result: dict
            - 'clean_labels'       : noise 보정 라벨 (N,)
            - 'segments'           : [(s,e,lbl), ...] (min_seg_len 필터 적용된 것)
            - 'seg_labels'         : segment 라벨 시퀀스
            - 'speed'              : (N,) embedding 기반 속도
            - 'cluster_mean_speed' : {cluster: mean_speed}
            - 'cluster_type'       : {cluster: 'P' or 'M'}
            - 'bigrams'            : Counter({(a,b): count})
            - 'trigrams'           : Counter({(a,b,c): count})
            - 'pmp_patterns'       : Counter({(a,b,c): count})  # P-M-P만
            - 'pmp_top'            : [((a,b,c), count), ...]    # 상위 top_k
    """
    labels = np.asarray(labels)
    E = np.asarray(embedding)
    N = labels.shape[0]

    assert E.shape[0] == N, "labels와 embedding 길이가 다릅니다."

    # ---------- 1) noise (-1) 보정: 직전 유효 라벨로 메우기 ----------
    clean_labels = labels.copy()
    valid = labels != -1

    for i in range(1, N):
        if clean_labels[i] == -1 and valid[i-1]:
            clean_labels[i] = clean_labels[i-1]

    # 처음이 -1로 시작하는 경우 뒤에서부터 메꾸거나 그냥 둠 (어차피 짧으면 필터링됨)
    if clean_labels[0] == -1:
        for i in range(1, N):
            if clean_labels[i] != -1:
                clean_labels[0:i] = clean_labels[i]
                break

    # ---------- 2) 연속 구간(segment) 만들기 ----------
    segments = []
    start = 0
    curr_lbl = clean_labels[0]

    for i in range(1, N):
        if clean_labels[i] != curr_lbl:
            segments.append((start, i-1, curr_lbl))
            start = i
            curr_lbl = clean_labels[i]
    segments.append((start, N-1, curr_lbl))

    # 최소 길이 및 유효 라벨 필터
    segments = [
        (s, e, lbl)
        for (s, e, lbl) in segments
        if (e - s + 1) >= min_seg_len and lbl != -1
    ]

    if len(segments) < 3:
        raise ValueError("유효 segment가 너무 적습니다. 파라미터(min_seg_len 등)를 확인하세요.")

    # segment 라벨 시퀀스
    seg_labels = [lbl for (_, _, lbl) in segments]

    # ---------- 3) embedding 기반 속도 계산 ----------
    diff = np.linalg.norm(np.diff(E, axis=0), axis=1)  # (N-1,)
    speed = np.concatenate([[diff[0]], diff])          # (N,)

    # ---------- 4) 클러스터별 평균 속도 → P/M 분류 ----------
    cluster_ids = np.unique(seg_labels)
    cluster_mean_speed = {}
    for c in cluster_ids:
        idx = (clean_labels == c)
        if np.any(idx):
            cluster_mean_speed[c] = float(speed[idx].mean())

    # 분포 기반 threshold (예: median)
    vals = np.array(list(cluster_mean_speed.values()))
    thr = np.percentile(vals, cluster_split_pct)

    cluster_type = {}
    for c, m in cluster_mean_speed.items():
        cluster_type[c] = "P" if m < thr else "M"

    # ---------- 5) bigrams / trigrams ----------
    bigrams = Counter(zip(seg_labels, seg_labels[1:]))
    trigrams = Counter(zip(seg_labels, seg_labels[1:], seg_labels[2:]))

    # ---------- 6) P-M-P 패턴만 카운트 ----------
    pmp_patterns = Counter()
    for (a, b, c), cnt in trigrams.items():
        ta = cluster_type.get(a)
        tb = cluster_type.get(b)
        tc = cluster_type.get(c)
        if ta == "P" and tb == "M" and tc == "P":
            pmp_patterns[(a, b, c)] += cnt

    pmp_top = pmp_patterns.most_common(top_k)

    if verbose:
        print("=== Cluster mean speeds ===")
        for c in sorted(cluster_mean_speed.keys()):
            print(f"Cluster {c}: {cluster_mean_speed[c]:.4f} -> {cluster_type[c]}")
        print("\n=== Top P-M-P patterns ===")
        for (a, b, c), cnt in pmp_top:
            print(f"{a} (P) -> {b} (M) -> {c} (P): {cnt}")

    return {
        "clean_labels": clean_labels,
        "segments": segments,
        "seg_labels": seg_labels,
        "speed": speed,
        "cluster_mean_speed": cluster_mean_speed,
        "cluster_type": cluster_type,
        "bigrams": bigrams,
        "trigrams": trigrams,
        "pmp_patterns": pmp_patterns,
        "pmp_top": pmp_top,
    }
'''
labels = np.load("labels_nowhiten_pca100.npy")
embedding = np.load("umap_600_output_nowhiten_pca100.npy")

res = detect_pmp_pattern(
    labels,
    embedding,
    min_seg_len=5,          # segment 최소 길이
    pause_seg_len=20,       # (설명용, 실제 분류는 mean speed 기반)
    cluster_split_pct=50,   # median 기준으로 P/M 나눔. 30~40 정도로 낮추면 더 strict한 P.
    top_k=30,
    verbose=True
)

# 상위 P-M-P 패턴 확인
pmp_top = res["pmp_top"]
'''
import numpy as np

def detect_physical_cluster(
    rotated_data,
    embedding,
    labels,
    metric="k4_speed",     # "k3_0_dist", "k4_speed", "k9_10_dist", "k8_0_dist"
    top_pct=10.0,
    min_cluster_size=50,
    top_k=10,
    verbose=True
):
    """
    지정한 metric(top_pct%)이 어느 클러스터에 얼마나 몰려 있는지 비율을 계산.
    가장 큰 클러스터 top_k개에 대해 (size, high 비율)을 출력.

    metric 옵션:
        - "k3_0_dist"  : kp3 - kp0 거리
        - "k4_speed"   : kp4 속도
        - "k9_10_dist" : kp9 - kp10 거리
        - "k8_0_dist"  : kp8 - kp0 거리  <-- 추가됨!
    """

    emb_all = np.asarray(embedding)
    lbl_all = np.asarray(labels)
    arr = np.asarray(rotated_data)

    # ---------- 0) rotated_data → (N,J,3) ----------
    if arr.ndim == 3 and arr.shape[2] == 3:
        data3d_all = arr
        N = arr.shape[0]
    elif arr.ndim == 2:
        N, D = arr.shape
        if D % 3 != 0:
            raise ValueError("rotated_data의 feature 수가 3의 배수가 아닙니다.")
        J = D // 3
        data3d_all = arr.reshape(N, J, 3)
    else:
        raise ValueError("rotated_data는 (N,J,3) 또는 (N,3J) 형태여야 합니다.")

    if emb_all.shape[0] != N or lbl_all.shape[0] != N:
        raise ValueError("rotated_data / embedding / labels 길이가 다름")

    # ---------- 1) metric 계산 ----------
    k0  = data3d_all[:, 0, :]
    k3  = data3d_all[:, 3, :]
    k4  = data3d_all[:, 4, :]
    k8  = data3d_all[:, 8, :]
    k9  = data3d_all[:, 9, :]
    k10 = data3d_all[:,10, :]

    # k3 - k0 거리
    k3_0_dist_all  = np.linalg.norm(k3 - k0, axis=1)

    # k4 속도
    k4_diff_all    = np.linalg.norm(np.diff(k4, axis=0), axis=1)
    k4_speed_all   = np.concatenate([[k4_diff_all[0]], k4_diff_all])

    # k9 - k10 거리
    k9_10_dist_all = np.linalg.norm(k9 - k10, axis=1)

    # ★ 추가된 metric: k8 - k0 거리
    k8_0_dist_all  = np.linalg.norm(k8 - k0, axis=1)

    metric_map_all = {
        "k3_0_dist":  k3_0_dist_all,
        "k4_speed":   k4_speed_all,
        "k9_10_dist": k9_10_dist_all,
        "k8_0_dist":  k8_0_dist_all,   # ★ 추가됨
    }

    if metric not in metric_map_all:
        raise ValueError("metric은 'k3_0_dist', 'k4_speed', 'k9_10_dist', 'k8_0_dist' 중 하나여야 합니다.")

    vals_all = metric_map_all[metric]

    # ---------- 2) global top_pct% ----------
    thr = float(np.percentile(vals_all, 100.0 - top_pct))
    is_high = vals_all >= thr
    total_high = int(is_high.sum())

    if total_high == 0:
        if verbose:
            print("[detect_physical_cluster] High 포인트 없음.")
        return {}

    # ---------- 3) 클러스터별 계산 ----------
    unique_lbls = sorted(np.unique(lbl_all))
    cluster_stats = {}

    for c in unique_lbls:
        if c == -1:
            continue

        mask_c = (lbl_all == c)
        size_c = int(mask_c.sum())
        if size_c < min_cluster_size:
            continue

        high_c = int(np.logical_and(mask_c, is_high).sum())
        ratio_c = high_c / total_high

        cluster_stats[int(c)] = {
            "size": size_c,
            "high_count": high_c,
            "high_ratio": ratio_c,
        }

    # ---------- 4) size 기준 top_k ----------
    sorted_clusters = sorted(cluster_stats.items(),
                             key=lambda x: -x[1]["size"])

    if verbose:
        print(f"\n[ detect_physical_cluster ] metric = {metric}")
        print(f"Global top {top_pct:.1f}% threshold = {thr:.4f}")
        print(f"Total high points = {total_high}\n")

        print(f"Top {top_k} largest clusters + high 비율:")
        for i, (c, info) in enumerate(sorted_clusters[:top_k], start=1):
            print(
                f"  {i:2d}) Cluster {c:3d} | "
                f"size={info['size']:6d}, "
                f"high={info['high_count']:6d}, "
                f"ratio={info['high_ratio']*100:6.2f}%"
            )

    return {
        "metric": metric,
        "threshold": thr,
        "total_high": total_high,
        "cluster_stats": cluster_stats,
    }

'''
rot = np.load("rotated_data_merged_fix.npy")                  # (N,J,3)
emb = np.load("umap_euc_output_nowhiten_pca130.npy")          # (N,3)
lab = np.load("labels_nowhiten_pca130_euc_knnfixed.npy")      # (N,)

res = detect_physical_cluster(
    rotated_data=rot,
    embedding=emb,
    labels=lab,
    metric="k4_speed",   # 또는 "k3_0_dist", "k9_10_dist", k8_0_dist
    top_pct=10.0,
    min_cluster_size=100,
    top_k=10,
    verbose=True
)
'''