import pandas as pd
import hdbscan
import numpy as np
import plotly.graph_objects as go
import matplotlib.cm as cm
import plotly.express as px
def attach_cluster(csv_path, output_path='umap_emb_cluster.csv',
                   min_cluster_size=100, min_samples=20):
    """
    UMAP 임베딩된 csv 데이터를 불러와 HDBSCAN 클러스터링을 적용하고
    'Cluster' 열을 추가하여 저장합니다.

    Args:
        csv_path (str): UMAP 임베딩된 csv 파일 경로 (예: 'umap_embedding.csv')
        output_path (str): 클러스터 정보가 포함된 csv 저장 경로
        min_cluster_size (int): 최소 클러스터 크기
        min_samples (int): HDBSCAN의 min_samples 값
    """

    # CSV 로드 및 임베딩 좌표 추출
    df = pd.read_csv(csv_path)
    embedding = df[["UMAP-1", "UMAP-2"]].values

    # HDBSCAN 클러스터링
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    labels = clusterer.fit_predict(embedding)

    # 결과 저장
    df['Cluster'] = labels
    df.to_csv(output_path, index=False)
    print(f"✅ 클러스터 열이 추가된 파일 저장 완료: {output_path}")
'''사용방법
attach_cluster("umap_embedding.csv")'''


import pandas as pd
import plotly.graph_objs as go
import plotly.express as px

import pandas as pd
import plotly.graph_objs as go
import plotly.express as px

def save_3d_cluster_animation_html(original_csv_path, cluster_csv_path, output_html='cluster_animation_light.html'):
    df_kp = pd.read_csv(original_csv_path)
    df_cluster = pd.read_csv(cluster_csv_path)

    assert len(df_kp) == len(df_cluster), "길이가 다릅니다."
    df_kp['cluster'] = df_cluster['Cluster'].values

    num_kp = len([col for col in df_kp.columns if '_x' in col])
    num_frames = len(df_kp)

    skeleton_edges = [(2, 0), (1, 0), (0, 3), (3, 8), (8, 9), (9, 10),
                      (3, 4), (3, 5), (3, 6), (3, 7)]

    def get_xyz(df, i):
        return ([df.loc[i, f'kp_{j}_x'] for j in range(num_kp)],
                [df.loc[i, f'kp_{j}_y'] for j in range(num_kp)],
                [df.loc[i, f'kp_{j}_z'] for j in range(num_kp)])

    def get_skeleton(x, y, z, color):
        xs, ys, zs = [], [], []
        for a, b in skeleton_edges:
            xs += [x[a], x[b], None]
            ys += [y[a], y[b], None]
            zs += [z[a], z[b], None]
        return go.Scatter3d(x=xs, y=ys, z=zs, mode='lines',
                            line=dict(color=color, width=2), showlegend=False)

    cluster_ids = sorted(df_kp['cluster'].unique())
    colors = px.colors.qualitative.Dark24
    color_map = {cid: colors[i % len(colors)] for i, cid in enumerate(cluster_ids)}

    # 초기 프레임
    x0, y0, z0 = get_xyz(df_kp, 0)
    c0 = df_kp.loc[0, 'cluster']
    fig = go.Figure(
        data=[
            go.Scatter3d(x=x0, y=y0, z=z0, mode='markers',
                         marker=dict(size=4, color=color_map[c0]),
                         name=f'Cluster {c0}'),
            get_skeleton(x0, y0, z0, color_map[c0])
        ],
        layout=go.Layout(
            title="가벼운 3D 클러스터 애니메이션",
            scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z'),
            margin=dict(l=0, r=0, b=0, t=30),
            updatemenus=[dict(
                type='buttons',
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
                    x=x, y=y, z=z,
                    mode='markers',
                    marker=dict(size=4, color=color_map[c]),
                    name=f'Cluster {c}'
                ),
                get_skeleton(x, y, z, color_map[c])
            ]) for i in range(num_frames)
            for x, y, z, c in [(get_xyz(df_kp, i) + (df_kp.loc[i, 'cluster'],))]
        ]
    )

    fig.write_html(output_html)
    print(f"✅ 저장 완료: {output_html}")


'''
사용방법

save_3d_cluster_animation_html(
    original_csv_path="250325_070650_v2_rotation.csv",
    cluster_csv_path="umap_emb_cluster.csv",
    output_html="cluster_animation.html"
)
'''
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
#평균 위치에 가장 가까운 값을 대표값으로 선출, meanoid로 한거 같음
def represent_3d_html(original_csv_path, cluster_csv_path, output_html='represent_3d_html.html'):
    # 1. 데이터 로드
    df_kp = pd.read_csv(original_csv_path)
    df_cluster = pd.read_csv(cluster_csv_path)
    
    # 클러스터 열 병합
    assert len(df_kp) == len(df_cluster), "프레임 수가 일치하지 않습니다."
    df_kp['cluster'] = df_cluster['Cluster'].values

    # 쥐 관절 수
    num_kp = len([col for col in df_kp.columns if col.endswith('_x')])
    cluster_ids = sorted(df_kp['cluster'].unique())

    # 스켈레톤 구조
    skeleton_edges = [
        (2, 0), (1, 0), (0, 3), (3, 8), (8, 9), (9, 10),
        (3, 4), (3, 5), (3, 6), (3, 7)
    ]

    colors = px.colors.qualitative.Alphabet
    color_map = {cid: colors[i % len(colors)] for i, cid in enumerate(cluster_ids)}

    def get_xyz(df, frame_idx):
        x = [df.loc[frame_idx, f'kp_{i}_x'] for i in range(num_kp)]
        y = [df.loc[frame_idx, f'kp_{i}_y'] for i in range(num_kp)]
        z = [df.loc[frame_idx, f'kp_{i}_z'] for i in range(num_kp)]
        return x, y, z

    def get_skeleton_trace(x, y, z, color, name):
        xs, ys, zs = [], [], []
        for i, j in skeleton_edges:
            xs += [x[i], x[j], None]
            ys += [y[i], y[j], None]
            zs += [z[i], z[j], None]
        return go.Scatter3d(x=xs, y=ys, z=zs, mode='lines', line=dict(color=color, width=3), name=name)

    # 🔍 대표 프레임 인덱스 계산
    rep_indices = []
    for cid in cluster_ids:
        idxs = df_kp[df_kp['cluster'] == cid].index
        umaps = df_cluster.loc[idxs, ['UMAP-1', 'UMAP-2']].values
        centroid = umaps.mean(axis=0)
        closest_idx = idxs[np.argmin(np.linalg.norm(umaps - centroid, axis=1))]
        rep_indices.append((cid, closest_idx))

    # 📈 그래프 생성
    fig = go.Figure()
    for cid, idx in rep_indices:
        x, y, z = get_xyz(df_kp, idx)
        color = color_map[cid]
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z,
            mode='markers+text',
            name=f'Cluster {cid}',
            marker=dict(size=5, color=color),
            text=[str(i) for i in range(num_kp)],
            textposition='top center'
        ))
        fig.add_trace(get_skeleton_trace(x, y, z, color, f'Cluster {cid}'))

    fig.update_layout(
        title='클러스터 대표 프레임 3D 시각화',
        scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z'),
        legend_title='Clusters'
    )

    fig.write_html(output_html)
    print(f"✅ 대표 포즈 시각화 HTML 저장 완료: {output_html}")


'''
represent_3d_html(
    original_csv_path="원본_경로.csv",
    cluster_csv_path="umap_emb_cluster.csv",
    output_html="represent_3d_html.html"
)

'''
from scipy.spatial.transform import Rotation as R
import numpy as np

def reverse_quater(df):
    """
    orient_quater에서 회전된 관절 좌표를 역회전시켜 원래대로 복원.
    필요한 정보는 'rotated_angle'과 'rot_axis_(x,y,z)' 컬럼에서 가져옴.
    """

    x_cols = sorted([col for col in df.columns if '_x' in col])
    y_cols = sorted([col for col in df.columns if '_y' in col])
    z_cols = sorted([col for col in df.columns if '_z' in col])

    for idx, row in df.iterrows():
        angle = row['rotated_angle']
        axis = np.array([row['rot_axis_x'], row['rot_axis_y'], row['rot_axis_z']])

        axis_norm = np.linalg.norm(axis)
        if np.isclose(angle, 0.0) or np.isclose(axis_norm, 0.0):
            R_inv = R.identity()
        else:
            axis_unit = axis / axis_norm
            R_inv = R.from_rotvec(angle * axis_unit)  # ⬅️ 역방향 회전

        # 회전 적용
        for x_col, y_col, z_col in zip(x_cols, y_cols, z_cols):
            coord = np.array([row[x_col], row[y_col], row[z_col]])
            original = R_inv.apply(coord)
            df.at[idx, x_col] = original[0]
            df.at[idx, y_col] = original[1]
            df.at[idx, z_col] = original[2]

    return df
'''
df_restored = reverse_quater(df.copy())
'''