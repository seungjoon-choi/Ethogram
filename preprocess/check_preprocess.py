import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import pywt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import mplcursors

def save_3d_keypoints_dual_animation_html(
    df_before, df_after, filename='compare_animation.html', point_size=3
):
    """
    원본 vs 회전본 3D 관절 애니메이션을 HTML로 저장.
    
    Parameters
    ----------
    df_before : pd.DataFrame
        원본 3D 키포인트 데이터 (열 이름: kp_i_x, kp_i_y, kp_i_z)
    df_after : pd.DataFrame
        회전본 3D 키포인트 데이터
    filename : str
        저장할 HTML 파일 이름
    point_size : int or float
        관절 점 크기 (기본값 3)
    """

    num_kp = len([col for col in df_before.columns if col.endswith('_x')])
    num_frames = min(len(df_before), len(df_after))

    # 🐭 쥐 스켈레톤 구조
    skeleton_edges = [
        (2, 0), (1, 0), (0, 3), (3, 8), (8, 9), (9, 10),
        (3, 4), (3, 5), (3, 6), (3, 7)
    ]

    def get_xyz(df, frame_idx):
        x = [df.loc[frame_idx, f'kp_{i}_x'] for i in range(num_kp)]
        y = [df.loc[frame_idx, f'kp_{i}_y'] for i in range(num_kp)]
        z = [df.loc[frame_idx, f'kp_{i}_z'] for i in range(num_kp)]
        return x, y, z

    def get_skeleton_trace(x, y, z, color):
        xs, ys, zs = [], [], []
        for i, j in skeleton_edges:
            xs += [x[i], x[j], None]
            ys += [y[i], y[j], None]
            zs += [z[i], z[j], None]
        return go.Scatter3d(x=xs, y=ys, z=zs, mode='lines',
                            line=dict(color=color, width=3), showlegend=False)

    x_b0, y_b0, z_b0 = get_xyz(df_before, 0)
    x_a0, y_a0, z_a0 = get_xyz(df_after, 0)

    fig = go.Figure(
        data=[
            # 원본 점 + 선
            go.Scatter3d(x=x_b0, y=y_b0, z=z_b0, mode='markers+text', name='원본',
                         marker=dict(size=point_size, color='blue'),
                         text=[str(i) for i in range(num_kp)], textposition='top center'),
            get_skeleton_trace(x_b0, y_b0, z_b0, 'blue'),

            # 회전본 점 + 선
            go.Scatter3d(x=x_a0, y=y_a0, z=z_a0, mode='markers+text', name='회전본',
                         marker=dict(size=point_size, color='red'),
                         text=[str(i) for i in range(num_kp)], textposition='top center'),
            get_skeleton_trace(x_a0, y_a0, z_a0, 'red')
        ],
        layout=go.Layout(
            title="원본 vs 회전본 3D 관절 애니메이션 (쥐 스켈레톤)",
            scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z'),
            updatemenus=[dict(
                type='buttons',
                showactive=False,
                buttons=[
                    dict(label='▶ Play', method='animate', args=[None]),
                    dict(label='⏸ Pause', method='animate',
                         args=[[None], {"frame": {"duration": 0, "redraw": False},
                                        "mode": "immediate", "transition": {"duration": 0}}])
                ]
            )]
        ),
        frames=[
            go.Frame(data=[
                go.Scatter3d(
                    x=get_xyz(df_before, i)[0],
                    y=get_xyz(df_before, i)[1],
                    z=get_xyz(df_before, i)[2],
                    mode='markers+text',
                    marker=dict(size=point_size, color='blue'),
                    text=[str(j) for j in range(num_kp)],
                    textposition='top center'
                ),
                get_skeleton_trace(*get_xyz(df_before, i), 'blue'),

                go.Scatter3d(
                    x=get_xyz(df_after, i)[0],
                    y=get_xyz(df_after, i)[1],
                    z=get_xyz(df_after, i)[2],
                    mode='markers+text',
                    marker=dict(size=point_size, color='red'),
                    text=[str(j) for j in range(num_kp)],
                    textposition='top center'
                ),
                get_skeleton_trace(*get_xyz(df_after, i), 'red')
            ]) for i in range(num_frames)
        ]
    )

    fig.write_html(filename)
    print(f"✅ 애니메이션 HTML 저장 완료: {filename}")


#사용방법
#df_before = pd.read_csv("3_concat_data_kp8_centered.csv")
#df_after = pd.read_csv("3_concat_data_oriented.csv")
#save_3d_keypoints_dual_animation_html(df_before, df_after, filename='compare.html', point_size=2)

def plot_global_wavelet_spectrum(df, fs=30.0, num=25):
    """
    df: time-series DataFrame (행: 시간, 열: 관절 좌표)
    fs: 샘플링 주파수 (Hz)
    num: 사용할 주파수 해상도 수
    """

    # 주파수와 스케일 계산
    sampling_period = 1.0 / fs
    freqs = np.logspace(np.log10(1), np.log10(fs/2), num=num)
    fc = pywt.central_frequency('morl')
    scales = fc / (freqs * sampling_period)

    # 전체 파워 스펙트럼 누적
    total_power = np.zeros(len(freqs))
    for col in df.columns:
        signal = df[col].values
        coef, _ = pywt.cwt(signal, scales, 'morl', sampling_period=sampling_period)
        power = np.abs(coef) ** 2
        mean_power = np.mean(power, axis=1)  # 시간 축 평균
        total_power += mean_power

    # 평균 파워 계산
    global_power = total_power / len(df.columns)

    # 시각화 (저장 없이 바로 출력)
    plt.figure(figsize=(8, 5))
    plt.plot(freqs, global_power)
    plt.title("Global Wavelet Spectrum")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Mean Wavelet Power")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return freqs, global_power
'''사용 방법
df = pd.read_csv("3_concat_data_oriented.csv")
freqs, global_power = plot_global_wavelet_spectrum(df, fs=30, num=40)
'''


def check_distance(df):
    def distance(row, kp1, kp2):
        return np.linalg.norm([
            row[f'{kp1}_x'] - row[f'{kp2}_x'],
            row[f'{kp1}_y'] - row[f'{kp2}_y'],
            row[f'{kp1}_z'] - row[f'{kp2}_z'],
        ])

    ratios = []
    for _, row in df.iterrows():
        d1 = distance(row, 'kp_3', 'kp_0')  # 분자: kp_3 - kp_0
        d2 = distance(row, 'kp_8', 'kp_0')  # 분모: kp_8 - kp_0
        ratio = d1 / d2 if d2 != 0 else np.nan
        ratios.append(ratio)

    plt.figure(figsize=(12, 4))
    plt.plot(ratios, label="|kp3 - kp0| / |kp8 - kp0|", color='blue')
    plt.xlabel("Frame Index")
    plt.ylabel("Distance Ratio")
    plt.title("Distance Ratio Over Time (kp3-kp0 / kp8-kp0)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

'''
df = pd.read_csv("small_08_oriented.csv")
check_distance(df)
'''


def find_noize(df):
    """
    노이즈가 발생한 프레임의 인덱스를 반환합니다.
    기준: 비율 (|kp3 - kp0| / |kp8 - kp0|)이 통계적 이상치일 경우
    자동 threshold = Q3 + 1.5 * IQR
    """
    kp0 = df[["kp_0_x", "kp_0_y", "kp_0_z"]].values
    kp3 = df[["kp_3_x", "kp_3_y", "kp_3_z"]].values
    kp8 = df[["kp_8_x", "kp_8_y", "kp_8_z"]].values

    dist_kp3 = np.linalg.norm(kp3 - kp0, axis=1)
    dist_kp8 = np.linalg.norm(kp8 - kp0, axis=1)

    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = dist_kp3 / dist_kp8
        ratio[np.isnan(ratio)] = 0
        ratio[np.isinf(ratio)] = 0

    # 자동 threshold 계산 (IQR 방식)
    q1 = np.percentile(ratio, 25)
    q3 = np.percentile(ratio, 75)
    iqr = q3 - q1
    threshold = q3 + 1.5 * iqr

    noisy_indices = np.where(ratio > threshold)[0]

    print(f"자동 계산된 threshold: {threshold:.4f}")
    print(f"노이즈 프레임 수: {len(noisy_indices)}")

    return noisy_indices

'''
noisy_rows = find_noize(df_oriented)
print("노이즈가 검출된 프레임 인덱스:", noisy_rows)
'''

def frame_check(df, frame):
    """
    특정 frame의 관절 위치를 3D로 시각화하고,
    kp1과 kp0 사이의 유클리드 거리도 반환합니다.

    Args:
        df (pd.DataFrame): 원본 데이터프레임
        frame (int): 시각화할 프레임 인덱스 (row index)

    Returns:
        float: kp1과 kp0 사이의 유클리드 거리
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # 3D plot 지원
    import numpy as np

    # 관절 번호 추출
    kp_cols = [col for col in df.columns if col.startswith("kp_")]
    joint_ids = sorted(set(int(col.split('_')[1]) for col in kp_cols))
    
    # 관절 위치 추출
    joint_coords = {
        i: (
            df[f"kp_{i}_x"].iloc[frame],
            df[f"kp_{i}_y"].iloc[frame],
            df[f"kp_{i}_z"].iloc[frame]
        )
        for i in joint_ids
    }

    # kp1과 kp0 거리 계산
    if 0 in joint_coords and 1 in joint_coords:
        p0 = np.array(joint_coords[0])
        p1 = np.array(joint_coords[1])
        kp1_kp0_dist = np.linalg.norm(p1 - p0)
    else:
        kp1_kp0_dist = None

    # 컬러 매핑
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(joint_ids))]

    # 3D plot 시작
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # 관절 점 및 번호 표시
    for i, coord in joint_coords.items():
        x, y, z = coord
        ax.scatter(x, y, z, color=colors[i % 20], s=60)
        ax.text(x, y, z, str(i), fontsize=10, color='black')

    # 지정된 관절쌍만 선으로 연결
    connections = [
        (0, 1), (0, 2), (0, 3), (3, 4), (3, 5),
        (3, 6), (3, 7), (3, 8), (8, 9), (9, 10)
    ]
    for i, j in connections:
        if i in joint_coords and j in joint_coords:
            x_vals = [joint_coords[i][0], joint_coords[j][0]]
            y_vals = [joint_coords[i][1], joint_coords[j][1]]
            z_vals = [joint_coords[i][2], joint_coords[j][2]]
            ax.plot(x_vals, y_vals, z_vals, color='gray', alpha=0.8)

    # 제목에 거리 표시
    if kp1_kp0_dist is not None:
        ax.set_title(f"3D Skeleton at Frame {frame} | ‖kp1 - kp0‖ = {kp1_kp0_dist:.4f}")
    else:
        ax.set_title(f"3D Skeleton at Frame {frame} | Distance N/A")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=20, azim=45)
    plt.tight_layout()
    plt.show()

    return kp1_kp0_dist


'''
df = pd.read_csv("250325_070650_v2_rotation.csv")
frame_check(df, frame=1234)

'''

def find_noize_strict(df, z_thresh=5.0):
    """
    극단적으로 튀는 ratio만 노이즈로 간주하는 함수.
    기준: z-score > z_thresh 또는 ratio > mean + z_thresh * std

    Args:
        df (pd.DataFrame): 3D 좌표 데이터프레임
        z_thresh (float): 튐의 정도 기준 (default: 5.0)

    Returns:
        np.ndarray: 노이즈 프레임 인덱스
    """
    kp0 = df[["kp_0_x", "kp_0_y", "kp_0_z"]].values
    kp3 = df[["kp_3_x", "kp_3_y", "kp_3_z"]].values
    kp8 = df[["kp_8_x", "kp_8_y", "kp_8_z"]].values

    dist_kp3 = np.linalg.norm(kp3 - kp0, axis=1)
    dist_kp8 = np.linalg.norm(kp8 - kp0, axis=1)

    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = dist_kp3 / dist_kp8
        ratio[np.isnan(ratio)] = 0
        ratio[np.isinf(ratio)] = 0

    # Z-score 기반 극단값 필터링
    mean = np.mean(ratio)
    std = np.std(ratio)
    upper_threshold = mean + z_thresh * std

    noisy_indices = np.where(ratio > upper_threshold)[0]

    print(f"평균: {mean:.4f}, 표준편차: {std:.4f}")
    print(f"Z-score 기준 상한 threshold: {upper_threshold:.4f}")
    print(f"탐지된 노이즈 프레임 수: {len(noisy_indices)}")

    return noisy_indices
'''
noisy_frames = find_noize_strict(df, z_thresh=5.0)  # or try 4.0 for 조금 더 민감하게

'''

def check_angle_tail(df):
    """
    중심점이 kp_0인 경우, kp_1 → kp_0 → kp_2가 이루는 각도를 시계열로 플롯합니다.
    (단위: 도)
    """
    angles = []

    for _, row in df.iterrows():
        p0 = np.array([row['kp_9_x'], row['kp_9_y'], row['kp_9_z']])  # 중심점
        p1 = np.array([row['kp_8_x'], row['kp_8_y'], row['kp_8_z']])
        p2 = np.array([row['kp_10_x'], row['kp_10_y'], row['kp_10_z']])

        v1 = p1 - p0  # kp_0 → kp_1
        v2 = p2 - p0  # kp_0 → kp_2

        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)

        if norm_v1 == 0 or norm_v2 == 0:
            angle_deg = np.nan
        else:
            cos_theta = np.clip(np.dot(v1, v2) / (norm_v1 * norm_v2), -1.0, 1.0)
            angle_rad = np.arccos(cos_theta)
            angle_deg = np.degrees(angle_rad)

        angles.append(angle_deg)

    # 시각화
    plt.figure(figsize=(12, 4))
    plt.plot(angles, label="Angle at kp_9 (kp_8 → kp_9 → kp_10)", color='purple')
    plt.xlabel("Frame Index")
    plt.ylabel("Angle (degrees)")
    plt.title("Angle Over Time (kp_8 → kp_9 → kp_10)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
'''
df = pd.read_csv("250325_070650_v2_rotation.csv")
check_angle_tail(df)

'''

def find_noize_choose(df, method='distance', z_thresh=3.0, window_size=30, visualize=True):
    """
    튐(noise)을 distance 또는 angle 기준으로 탐지하는 함수 (이동평균 기반 국소 이상치 방식).

    Args:
        df (pd.DataFrame): 3D 좌표 데이터프레임
        method (str): 'distance' 또는 'angle'
        z_thresh (float): 이동 평균 기준 이상치 판별 임계값
        window_size (int): 이동 평균 계산에 사용할 윈도우 크기
        visualize (bool): True면 시계열 그래프를 시각화함

    Returns:
        tuple: (노이즈 프레임 인덱스 np.ndarray, 해당 값 np.ndarray)
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.ndimage import uniform_filter1d

    # -----------------------
    # 1. 신호 추출
    # -----------------------
    if method == 'distance':
        kp0 = df[["kp_0_x", "kp_0_y", "kp_0_z"]].values
        kp1 = df[["kp_1_x", "kp_1_y", "kp_1_z"]].values
        signal = np.linalg.norm(kp1 - kp0, axis=1)
        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
        label = "‖kp1 - kp0‖ (거리)"

    elif method == 'angle':
        angles = []
        for _, row in df.iterrows():
            p0 = np.array([row['kp_0_x'], row['kp_0_y'], row['kp_0_z']])
            p1 = np.array([row['kp_1_x'], row['kp_1_y'], row['kp_1_z']])
            p2 = np.array([row['kp_2_x'], row['kp_2_y'], row['kp_2_z']])
            v1 = p1 - p0
            v2 = p2 - p0
            nv1 = np.linalg.norm(v1)
            nv2 = np.linalg.norm(v2)

            if nv1 == 0 or nv2 == 0:
                angle_deg = np.nan
            else:
                cos_theta = np.clip(np.dot(v1, v2) / (nv1 * nv2), -1.0, 1.0)
                angle_deg = np.degrees(np.arccos(cos_theta))
            angles.append(angle_deg)

        signal = np.array(angles)
        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
        label = "Angle at kp_0 (kp_1 → kp_0 → kp_2)"

    else:
        raise ValueError("method는 'distance' 또는 'angle'이어야 합니다.")

    # -----------------------
    # 2. 이동평균 기반 이상치 탐지
    # -----------------------
    mov_avg = uniform_filter1d(signal, size=window_size, mode='nearest')
    mov_std = uniform_filter1d((signal - mov_avg) ** 2, size=window_size, mode='nearest') ** 0.5
    upper_threshold = mov_avg + z_thresh * mov_std

    noisy_indices = np.where(signal > upper_threshold)[0]
    noisy_values = signal[noisy_indices]

    print(f"탐지된 노이즈 프레임 수: {len(noisy_indices)}")
    for idx, val in zip(noisy_indices, noisy_values):
        print(f"Frame {idx}: Value {val:.4f}")

    # -----------------------
    # 3. 시각화
    # -----------------------
    if visualize:
        plt.figure(figsize=(12, 4))
        plt.plot(signal, label=label)
        plt.plot(upper_threshold, 'r--', alpha=0.6, label="Moving Threshold")
        plt.scatter(noisy_indices, noisy_values, s=10, label="Noisy points")
        plt.xlabel("Frame Index")
        plt.ylabel("Value")
        plt.title(f"{label} (Window={window_size}, Z-thresh={z_thresh})")
        plt.grid(True)
        plt.legend(loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
        plt.tight_layout()
        plt.show()

    return noisy_indices, noisy_values
'''
# 거리 비율 기반 노이즈 탐지
noisy_frames_dist = find_noize_choose(df, method='distance', z_thresh=5.0)

# 각도 기반 노이즈 탐지
noisy_frames_angle = find_noize_choose(df, method='angle', z_thresh=5.0)
'''
'''
noisy_frames = find_noize_choose(df, method='angle', z_thresh=3.0, window_size=50)
'''


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def plot_angle_time_series(df, kp_left='kp_0', kp_center='kp_3', kp_right='kp_8'):
    """
    중심 키포인트(kp_center)를 기준으로 양쪽 두 점(kp_left, kp_right)이 이루는 각도를 시계열로 플로팅합니다.
    각도는 3D 벡터 사이의 코사인 법칙을 기반으로 계산됩니다.
    """

    def compute_angle(row):
        # 벡터 u = left - center (kp_0 - kp_3)
        u = np.array([
            row[f'{kp_left}_x'] - row[f'{kp_center}_x'],
            row[f'{kp_left}_y'] - row[f'{kp_center}_y'],
            row[f'{kp_left}_z'] - row[f'{kp_center}_z'],
        ])

        # 벡터 v = right - center (kp_8 - kp_3)
        v = np.array([
            row[f'{kp_right}_x'] - row[f'{kp_center}_x'],
            row[f'{kp_right}_y'] - row[f'{kp_center}_y'],
            row[f'{kp_right}_z'] - row[f'{kp_center}_z'],
        ])

        # 각도 계산 (cosine formula)
        norm_u = np.linalg.norm(u)
        norm_v = np.linalg.norm(v)
        if norm_u == 0 or norm_v == 0:
            return np.nan

        cos_theta = np.dot(u, v) / (norm_u * norm_v)
        cos_theta = np.clip(cos_theta, -1.0, 1.0)  # numerical stability
        angle_rad = np.arccos(cos_theta)
        angle_deg = np.degrees(angle_rad)
        return angle_deg

    angles = df.apply(compute_angle, axis=1)

    # plot
    plt.figure(figsize=(12, 4))
    plt.plot(angles, label=f'Angle: ∠({kp_left}, {kp_center}, {kp_right})', color='darkgreen')
    plt.xlabel("Frame Index")
    plt.ylabel("Angle (degrees)")
    plt.title(f"Angle Over Time at {kp_center} between {kp_left} and {kp_right}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
'''
plot_angle_time_series(df)
'''

def bone_length(df, kp1='kp_0', kp2='kp_1'):
    """
    두 키포인트 간의 bone length를 시계열로 플롯하고,
    그 평균과 분산을 출력합니다.

    Parameters:
    - df: DataFrame with kp_{i}_x/y/z columns
    - kp1, kp2: 키포인트 이름 (예: 'kp_3', 'kp_4')

    Returns:
    - lengths: bone length 리스트
    """

    lengths = []

    for _, row in df.iterrows():
        vec = np.array([
            row[f'{kp1}_x'] - row[f'{kp2}_x'],
            row[f'{kp1}_y'] - row[f'{kp2}_y'],
            row[f'{kp1}_z'] - row[f'{kp2}_z'],
        ])
        lengths.append(np.linalg.norm(vec))

    lengths = np.array(lengths)
    mean_val = np.nanmean(lengths)
    var_val = np.nanvar(lengths)

    print(f"📏 Bone Length: Mean = {mean_val:.4f}, Variance = {var_val:.4f}")

    # 시각화
    plt.figure(figsize=(12, 4))
    plt.plot(lengths, label=f'Distance: |{kp1} - {kp2}|', color='blue')
    plt.xlabel("Frame Index")
    plt.ylabel("Bone Length")
    plt.title(f"Bone Length Over Time: {kp1} to {kp2}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    return lengths.tolist()

'''
lengths = bone_length(df, kp1='kp_3', kp2='kp_4')
'''
def over_23(df, kp1='kp_0', kp2='kp_1'):
    """
    두 키포인트 간 bone length가 23을 초과하는 프레임의 인덱스를 반환합니다.

    Parameters:
    - df: DataFrame with kp_{i}_x/y/z columns
    - kp1, kp2: 키포인트 이름 (예: 'kp_3', 'kp_4')

    Returns:
    - over_indices: bone length > 23 인 index 리스트
    """

    over_indices = []

    for idx, row in df.iterrows():
        vec = np.array([
            row[f'{kp1}_x'] - row[f'{kp2}_x'],
            row[f'{kp1}_y'] - row[f'{kp2}_y'],
            row[f'{kp1}_z'] - row[f'{kp2}_z'],
        ])
        length = np.linalg.norm(vec)
        if length > 23:
            over_indices.append(idx)

    return over_indices

'''
over_23_indices = over_23(df, kp1='kp_3', kp2='kp_4')
print("23 초과 bone length index:", over_23_indices)
'''

def check_centroid_stability(df):
    n_kps = 11
    centers = []
    for i in range(n_kps):
        centers.append(df[[f'kp_{i}_x', f'kp_{i}_y', f'kp_{i}_z']].values)
    centers = np.stack(centers, axis=1)  # shape: (n_frames, 11, 3)
    centroid = np.mean(centers, axis=1)  # shape: (n_frames, 3)
    return centroid

import plotly.graph_objs as go
import plotly.io as pio

def generate_joint_distribution_3d_html(df, output_path="joint_distribution.html"):
    """
    관절별(kp_0 ~ kp_10) 3D 위치 분포를 HTML로 저장하고,
    드롭다운으로 각 관절의 분포만 선택적으로 볼 수 있도록 합니다.

    Parameters:
        df (pd.DataFrame): 관절 위치 정보를 담고 있는 데이터프레임 (kp_0_x, kp_0_y, kp_0_z ...)
        output_path (str): 생성할 HTML 파일 경로

    Returns:
        str: 생성된 HTML 파일 경로
    """
    n_kps = 11
    traces = []
    buttons = []

    for i in range(n_kps):
        # 관절 i의 3D 좌표
        x = df[f'kp_{i}_x']
        y = df[f'kp_{i}_y']
        z = df[f'kp_{i}_z']

        # 모든 trace 비활성화, 단 현재 i번째만 활성화
        visible = [False] * n_kps
        visible[i] = True

        trace = go.Scatter3d(
            x=x, y=y, z=z,
            mode='markers',
            marker=dict(size=2),
            name=f'kp_{i}',
            visible=(i == 0)  # 처음엔 kp_0만 표시
        )
        traces.append(trace)

        # 버튼 구성
        buttons.append(dict(
            label=f'kp_{i}',
            method='update',
            args=[{'visible': visible},
                  {'title': f'3D Distribution: kp_{i}'}]
        ))

    layout = go.Layout(
        title="3D Distribution: kp_0",
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z'
        ),
        updatemenus=[{
            'buttons': buttons,
            'direction': 'down',
            'showactive': True,
            'x': 1.2,
            'xanchor': 'left',
            'y': 1,
            'yanchor': 'top'
        }]
    )

    fig = go.Figure(data=traces, layout=layout)
    pio.write_html(fig, file=output_path, auto_open=False)
    return output_path
'''
html_file = generate_joint_distribution_3d_html(df)
'''


def vector_38(df):
    """
    kp_3과 kp_8 사이의 방향 벡터가 시간에 따라 얼마나 일정한지를
    각도(degree) 변화로 시각화하고, 해당 각도 배열을 반환함.

    Parameters:
        df (pd.DataFrame): 관절 좌표가 포함된 데이터프레임

    Returns:
        np.ndarray: 각 프레임에서의 각도 변화 (degrees)
    """
    head = df[['kp_3_x', 'kp_3_y', 'kp_3_z']].values
    tail = df[['kp_8_x', 'kp_8_y', 'kp_8_z']].values

    vec = tail - head
    norm_vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)

    ref_dir = norm_vec[0]
    dot_products = np.clip(np.sum(norm_vec * ref_dir, axis=1), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dot_products))

    plt.figure(figsize=(10, 4))
    plt.plot(angles_deg, color='orange')
    plt.title("Angle deviation between kp_3 and kp_8 over time")
    plt.xlabel("Frame")
    plt.ylabel("Angle deviation (degrees)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return angles_deg
import plotly.graph_objects as go
import numpy as np

def restore_check(df, frame):
    """
    특정 프레임의 관절 위치를 회전 가능한 Plotly 3D로 시각화하고
    kp1과 kp0의 거리 반환.

    Args:
        df (pd.DataFrame): 관절 좌표 포함 데이터프레임
        frame (int): 시각화할 프레임 인덱스

    Returns:
        float: kp1과 kp0 사이의 유클리드 거리
    """
    # 관절 번호 추출
    kp_cols = [col for col in df.columns if col.startswith("kp_")]
    joint_ids = sorted(set(int(col.split('_')[1]) for col in kp_cols))

    # 좌표 추출
    joint_coords = {
        i: (
            df.at[frame, f"kp_{i}_x"],
            df.at[frame, f"kp_{i}_y"],
            df.at[frame, f"kp_{i}_z"]
        )
        for i in joint_ids
    }

    # kp1 - kp0 거리 계산
    kp1_kp0_dist = None
    if 0 in joint_coords and 1 in joint_coords:
        p0 = np.array(joint_coords[0])
        p1 = np.array(joint_coords[1])
        kp1_kp0_dist = np.linalg.norm(p1 - p0)

    # 연결 정보
    connections = [
        (0, 1), (0, 2), (0, 3), (3, 4), (3, 5),
        (3, 6), (3, 7), (3, 8), (8, 9), (9, 10)
    ]

    # joint 위치들
    xs = [joint_coords[i][0] for i in joint_ids]
    ys = [joint_coords[i][1] for i in joint_ids]
    zs = [joint_coords[i][2] for i in joint_ids]
    labels = [str(i) for i in joint_ids]

    # 점 + 텍스트
    scatter = go.Scatter3d(
        x=xs, y=ys, z=zs,
        mode='markers+text',
        text=labels,
        textposition="top center",
        marker=dict(size=5, color=joint_ids, colorscale="Viridis"),
        name="joints"
    )

    # 연결선
    lines = []
    for i, j in connections:
        if i in joint_coords and j in joint_coords:
            xi, yi, zi = joint_coords[i]
            xj, yj, zj = joint_coords[j]
            lines.append(
                go.Scatter3d(
                    x=[xi, xj], y=[yi, yj], z=[zi, zj],
                    mode="lines",
                    line=dict(color="gray", width=2),
                    showlegend=False
                )
            )

    # 레이아웃
    title = f"3D Skeleton at Frame {frame}"
    if kp1_kp0_dist is not None:
        title += f" | ‖kp1 - kp0‖ = {kp1_kp0_dist:.4f}"

    layout = go.Layout(
        title=title,
        margin=dict(l=0, r=0, b=0, t=30),
        scene=dict(
            xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
            aspectmode="data",
        )
    )

    fig = go.Figure(data=[scatter] + lines, layout=layout)
    fig.show()

    return kp1_kp0_dist