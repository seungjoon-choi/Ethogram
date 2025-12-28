import re
import numpy as np
import pandas as pd

def compare_raw_rotate(
    raw_df: pd.DataFrame,
    rot_df: pd.DataFrame,
    out_html: str = "compare_raw_rotate_overlay.html",
    title: str = "Raw (before) vs Rotated (after) - overlay",
    frame_step: int = 5,
    max_frames: int | None = 800,
    joints: list[int] | None = None,
    edges: list[tuple[int, int]] | None = None,
    marker_size: int = 4,
    opacity: float = 0.85,
    show_axes: bool = True,
    # 스타일(원하면 바꿔도 됨)
    raw_name: str = "RAW",
    rot_name: str = "ROTATED",
    raw_color: str = "rgba(0,120,255,0.85)",
    rot_color: str = "rgba(255,80,0,0.85)",
):
    """
    RAW와 ROTATED를 같은 3D 좌표계(scene)에 '겹쳐서' 애니메이션으로 비교하고 HTML 저장.

    가정:
      - 컬럼명이 kp_0_x, kp_0_y, kp_0_z ... 형태
      - raw_df, rot_df의 관절 수(J)가 같아야 함
      - 길이 N이 다르면 공통구간(min(N))만 사용
    """

    # -------------------------
    # 1) 좌표 컬럼 정렬/파싱
    # -------------------------
    def _coord_cols_sorted(df_cols):
        cols = [c for c in df_cols if str(c).startswith("kp_") and str(c).endswith(("_x", "_y", "_z"))]
        if not cols:
            raise ValueError("No coordinate columns found (expected kp_*_x/kp_*_y/kp_*_z).")

        def key(c):
            s = str(c)
            m = re.search(r"kp[_\-]?(\d+)", s)
            kp_id = int(m.group(1)) if m else 10**9
            axis_ord = 0 if s.endswith("_x") else (1 if s.endswith("_y") else 2)
            return (kp_id, axis_ord)

        return sorted(cols, key=key)

    def _df_to_xyz(df: pd.DataFrame):
        coord_cols = _coord_cols_sorted(df.columns)
        arr = df[coord_cols].to_numpy(dtype=float)
        N, C = arr.shape
        if C % 3 != 0:
            raise ValueError(f"Coordinate column count must be multiple of 3, got {C}.")
        J = C // 3
        return arr.reshape(N, J, 3), J

    raw_xyz, J_raw = _df_to_xyz(raw_df)
    rot_xyz, J_rot = _df_to_xyz(rot_df)

    if J_raw != J_rot:
        raise ValueError(f"Joint count mismatch: raw J={J_raw}, rot J={J_rot}")

    N = min(raw_xyz.shape[0], rot_xyz.shape[0])
    raw_xyz = raw_xyz[:N]
    rot_xyz = rot_xyz[:N]

    # joints subset
    if joints is None:
        joints = list(range(J_raw))
    else:
        joints = [int(j) for j in joints]
        for j in joints:
            if j < 0 or j >= J_raw:
                raise ValueError(f"joint index out of range: {j} (J={J_raw})")

    # frame sampling
    frame_step = max(1, int(frame_step))
    idx = np.arange(0, N, frame_step)
    if max_frames is not None:
        idx = idx[: int(max_frames)]
    if len(idx) < 2:
        raise ValueError("Not enough frames after sampling. Decrease frame_step or increase max_frames.")

    # -------------------------
    # 2) Plotly figure 구성 (단일 scene overlay)
    # -------------------------
    import plotly.graph_objects as go

    def _scatter(xyz_frame, name, color):
        pts = xyz_frame[joints, :]
        return go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="markers",
            marker=dict(size=marker_size, color=color),
            opacity=opacity,
            name=name,
            showlegend=True,
        )

    def _lines(xyz_frame, name, color):
        xs, ys, zs = [], [], []
        for a, b in edges:
            if a in joints and b in joints:
                pa, pb = xyz_frame[a], xyz_frame[b]
                xs += [pa[0], pb[0], None]
                ys += [pa[1], pb[1], None]
                zs += [pa[2], pb[2], None]
        return go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode="lines",
            line=dict(width=3, color=color),
            opacity=opacity,
            name=name,
            showlegend=True,
        )

    # 초기 프레임
    f0 = int(idx[0])
    raw0 = raw_xyz[f0]
    rot0 = rot_xyz[f0]

    data0 = [_scatter(raw0, raw_name, raw_color), _scatter(rot0, rot_name, rot_color)]
    if edges is not None:
        data0 += [_lines(raw0, f"{raw_name} edges", raw_color), _lines(rot0, f"{rot_name} edges", rot_color)]

    fig = go.Figure(data=data0)

    # 축 범위 통일 (raw+rot 전체에서 계산)
    all_xyz = np.concatenate([raw_xyz[idx][:, joints, :], rot_xyz[idx][:, joints, :]], axis=0)
    xyz_min = np.nanmin(all_xyz, axis=(0, 1))
    xyz_max = np.nanmax(all_xyz, axis=(0, 1))

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(range=[xyz_min[0], xyz_max[0]], visible=show_axes),
            yaxis=dict(range=[xyz_min[1], xyz_max[1]], visible=show_axes),
            zaxis=dict(range=[xyz_min[2], xyz_max[2]], visible=show_axes),
            aspectmode="data",
        ),
        margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(x=0.01, y=0.99),
    )

    # -------------------------
    # 3) frames
    # trace order:
    # 0 raw points
    # 1 rot points
    # 2 raw edges (optional)
    # 3 rot edges (optional)
    frames = []
    for k, fi in enumerate(idx):
        rawf = raw_xyz[int(fi)]
        rotf = rot_xyz[int(fi)]

        frame_data = [_scatter(rawf, raw_name, raw_color), _scatter(rotf, rot_name, rot_color)]
        if edges is not None:
            frame_data += [_lines(rawf, f"{raw_name} edges", raw_color), _lines(rotf, f"{rot_name} edges", rot_color)]

        frames.append(go.Frame(data=frame_data, name=str(k)))

    fig.frames = frames

    # 슬라이더/버튼
    steps = [
        dict(
            method="animate",
            args=[[str(k)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))],
            label=str(int(idx[k])),
        )
        for k in range(len(idx))
    ]

    fig.update_layout(
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            x=0.1, y=1.08, xanchor="left",
            buttons=[
                dict(label="Play", method="animate",
                     args=[None, dict(frame=dict(duration=50, redraw=True), transition=dict(duration=0), fromcurrent=True)]),
                dict(label="Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))]),
            ],
        )],
        sliders=[dict(
            active=0,
            x=0.1, len=0.85, y=0.02,
            pad=dict(t=30),
            currentvalue=dict(prefix="frame index: "),
            steps=steps,
        )],
    )

    fig.write_html(out_html, include_plotlyjs="cdn", full_html=True)
    return out_html
'''
edges = [(0,1),(0,2),(0,3),(3,4),(3,5),(3,6),(3,7),(3,8),(8,9),(9,10)]  # 예시. 네 skeleton에 맞게 바꾸면 됨

html_path = compare_raw_rotate(raw, rot, out_html="raw_vs_rot_edges.html",
                               edges=edges, frame_step=10)

'''