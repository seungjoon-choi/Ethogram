import pandas as pd
import re
import numpy as np
from scipy.spatial.transform import Rotation as R

def center_body(df):
    """
    관절 0,3,4,5,6,7,8의 무게중심(Center of Mass)을 계산해,
    전체 관절 좌표를 그 무게중심만큼 원점으로 이동시킴.
    """

    # 중심에 사용할 관절 번호
    center_kps = [0, 3, 4, 5, 6, 7, 8]

    # 무게중심 오프셋 계산
    offset_x = df[[f'kp_{i}_x' for i in center_kps]].mean(axis=1)
    offset_y = df[[f'kp_{i}_y' for i in center_kps]].mean(axis=1)
    offset_z = df[[f'kp_{i}_z' for i in center_kps]].mean(axis=1)

    # 전체 관절 좌표에 대해 오프셋 적용
    for col in df.columns:
        if col.endswith('_x'):
            df[col] = df[col] - offset_x
        elif col.endswith('_y'):
            df[col] = df[col] - offset_y
        elif col.endswith('_z'):
            df[col] = df[col] - offset_z

    return df


'''
df = pd.read_csv("your_data.csv")
df_centered = center_body(df)
'''



#xy로만 하고 z값 보존, k8과 k0
#그런데 rad 양수 음수 생각해서 보정해야함
def orienting_xy(df):
    rotated_angles = []

    # 기준 벡터: [1, 1, 0] 단위 벡터
    ref_vec = np.array([1.0, 1.0, 0.0])
    ref_vec /= np.linalg.norm(ref_vec)

    # 좌표 열 이름 수집
    x_cols = sorted([col for col in df.columns if '_x' in col])
    y_cols = sorted([col for col in df.columns if '_y' in col])
    z_cols = sorted([col for col in df.columns if '_z' in col])

    for idx, row in df.iterrows():
        # 기준 벡터: kp_3 - kp_8
        v = np.array([
            row['kp_3_x'] - row['kp_8_x'],
            row['kp_3_y'] - row['kp_8_y'],
            row['kp_3_z'] - row['kp_8_z']
        ])
        v_norm = np.linalg.norm(v)

        if v_norm == 0:
            R = np.eye(3)
            angle_main = 0.0
        else:
            v_unit = v / v_norm
            axis = np.cross(v_unit, ref_vec)
            sin_theta = np.linalg.norm(axis)
            cos_theta = np.dot(v_unit, ref_vec)

            if sin_theta == 0:
                R = np.eye(3) if cos_theta > 0 else -np.eye(3)
                angle_main = 0.0 if cos_theta > 0 else np.pi
            else:
                axis = axis / sin_theta
                K = np.array([
                    [0, -axis[2], axis[1]],
                    [axis[2], 0, -axis[0]],
                    [-axis[1], axis[0], 0]
                ])
                theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))

                # 🔁 뒤집힘 방지: 회전 방향을 z축 기준으로 결정
                direction = np.sign(np.dot(np.cross(ref_vec, v_unit), [0, 0, 1]))
                angle_main = theta * direction

                R = np.eye(3) + np.sin(theta) * K + (1 - cos_theta) * (K @ K)

        # 회전 적용
        for x_col, y_col, z_col in zip(x_cols, y_cols, z_cols):
            coord = np.array([row[x_col], row[y_col], row[z_col]])
            rotated = R @ coord
            df.at[idx, x_col] = rotated[0]
            df.at[idx, y_col] = rotated[1]
            df.at[idx, z_col] = rotated[2]

        rotated_angles.append(angle_main)

    df['rotated_angle'] = rotated_angles
    return df


#사용 예시
#df = pd.read_csv('3_concat_data_kp8_centered.csv')  # 이전에 정렬한 파일
#df_rotated = orienting(df)
#df_rotated.to_csv('3_concat_data_oriented.csv', index=False) --> 저장용

#[1 1 1]에 맞게 평행이동시키고 시계방향으로 회전시킴
def orienting_xyz(df):
    rotated_angles = []

    # 기준 벡터: [1, 1, 1]
    ref_vec = np.array([1.0, 1.0, 1.0])
    ref_vec /= np.linalg.norm(ref_vec)

    # 좌표 컬럼 목록
    x_cols = sorted([col for col in df.columns if '_x' in col])
    y_cols = sorted([col for col in df.columns if '_y' in col])
    z_cols = sorted([col for col in df.columns if '_z' in col])

    for idx, row in df.iterrows():
        # 회전 대상 벡터: kp_3 - kp_8
        v = np.array([
            row['kp_3_x'] - row['kp_8_x'],
            row['kp_3_y'] - row['kp_8_y'],
            row['kp_3_z'] - row['kp_8_z']
        ])
        v_norm = np.linalg.norm(v)

        if v_norm == 0:
            R = np.eye(3)
            angle = 0.0
        else:
            v_unit = v / v_norm
            axis = np.cross(v_unit, ref_vec)
            axis_norm = np.linalg.norm(axis)
            cos_theta = np.dot(v_unit, ref_vec)

            if axis_norm == 0:
                # 벡터가 이미 평행한 경우 or 정확히 반대일 때
                R = np.eye(3) if cos_theta > 0 else -np.eye(3)
                angle = 0.0 if cos_theta > 0 else np.pi
            else:
                axis = axis / axis_norm
                theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
                angle = -theta  # ❗ 항상 시계방향으로 돌리기 위해 부호 반전

                # 회전 행렬 (Rodrigues' formula)
                K = np.array([
                    [0, -axis[2], axis[1]],
                    [axis[2], 0, -axis[0]],
                    [-axis[1], axis[0], 0]
                ])
                R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

        # 회전 적용
        for x_col, y_col, z_col in zip(x_cols, y_cols, z_cols):
            vec = np.array([row[x_col], row[y_col], row[z_col]])
            rotated = R @ vec
            df.at[idx, x_col] = rotated[0]
            df.at[idx, y_col] = rotated[1]
            df.at[idx, z_col] = rotated[2]

        rotated_angles.append(angle)

    df['rotated_angle_rad'] = rotated_angles
    return df
'''
df = pd.read_csv("your_data.csv")
df_oriented = orienting_xyz(df)
'''

from scipy.spatial.transform import Rotation as R
import numpy as np
import pandas as pd

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

def orient_quater(df):
    """
    kp_3 - kp_8 벡터를 [1, 1, 0] 방향으로 정렬하도록 회전시킴.
    쿼터니언 기반 회전벡터(rotvec)를 사용하며,
    rotvec_x/y/z 컬럼에 회전 정보 저장.
    """

    # 기준 방향 벡터
    ref_vec = np.array([1.0, 1.0, 0.0])
    ref_vec /= np.linalg.norm(ref_vec)

    # 좌표 컬럼 정리
    x_cols = sorted([col for col in df.columns if '_x' in col])
    y_cols = sorted([col for col in df.columns if '_y' in col])
    z_cols = sorted([col for col in df.columns if '_z' in col])

    # 회전벡터 저장용 리스트
    rotvec_x, rotvec_y, rotvec_z = [], [], []

    for idx, row in df.iterrows():
        # 현재 프레임의 벡터 v = kp_3 - kp_8
        v = np.array([
            row['kp_3_x'] - row['kp_8_x'],
            row['kp_3_y'] - row['kp_8_y'],
            row['kp_3_z'] - row['kp_8_z']
        ])

        v_norm = np.linalg.norm(v)

        if v_norm == 0:
            rotvec = np.zeros(3)
        else:
            v_unit = v / v_norm
            dot = np.dot(v_unit, ref_vec)
            angle = np.arccos(np.clip(dot, -1.0, 1.0))
            axis = np.cross(v_unit, ref_vec)
            axis_norm = np.linalg.norm(axis)

            if axis_norm == 0 or np.isclose(angle, 0.0):
                if np.isclose(dot, -1.0):
                    # 반대 방향일 때는 수직 축을 임의 지정 (예: [1,0,0] 또는 [0,1,0])
                    axis_unit = np.array([1.0, 0.0, 0.0])
                    if np.allclose(v_unit, axis_unit):
                        axis_unit = np.array([0.0, 1.0, 0.0])
                    rotvec = np.pi * axis_unit
                else:
                    rotvec = np.zeros(3)
            else:
                axis_unit = axis / axis_norm
                rotvec = -angle * axis_unit  # 회전방향 보정

        # 회전 적용 (모든 좌표에)
        R_quat = R.from_rotvec(rotvec)
        for x_col, y_col, z_col in zip(x_cols, y_cols, z_cols):
            coord = np.array([row[x_col], row[y_col], row[z_col]])
            rotated = R_quat.apply(coord)
            df.at[idx, x_col] = rotated[0]
            df.at[idx, y_col] = rotated[1]
            df.at[idx, z_col] = rotated[2]

        # 회전벡터 기록
        rotvec_x.append(rotvec[0])
        rotvec_y.append(rotvec[1])
        rotvec_z.append(rotvec[2])

    # 결과 저장
    df['rotvec_x'] = rotvec_x
    df['rotvec_y'] = rotvec_y
    df['rotvec_z'] = rotvec_z

    return df


def orienting_fix(df, forward_pair=("kp_3", "kp_8"), lateral_pair=("kp_1", "kp_2"), alpha_anatomy=0.3):
    """
    좌표를 지정한 2축(forward, lateral)에 맞춰 정렬하고,
    복구용 쿼터니언을 함께 반환.

    Args:
        df: (DataFrame) 원본 좌표 데이터
        forward_pair: (str, str) 전방 벡터를 정의하는 두 keypoint
        lateral_pair: (str, str) 좌우 벡터를 정의하는 두 keypoint
        alpha_anatomy: 해부학적 기준 벡터 섞기 비율 (0~1)

    Returns:
        DataFrame: 정렬된 좌표 + quat_x/y/z/w (복구용)
    """
    df = df.copy()
    coords = df.filter(regex='_(x|y|z)$').values
    N = coords.shape[0]
    J = coords.shape[1] // 3

    coords_3d = coords.reshape(N, J, 3)

    # 전방/좌우 벡터 계산
    f_idx = (df.columns.get_loc(forward_pair[0] + "_x") // 3,
             df.columns.get_loc(forward_pair[1] + "_x") // 3)
    l_idx = (df.columns.get_loc(lateral_pair[0] + "_x") // 3,
             df.columns.get_loc(lateral_pair[1] + "_x") // 3)

    forward_vec = coords_3d[:, f_idx[0], :] - coords_3d[:, f_idx[1], :]
    lateral_vec = coords_3d[:, l_idx[0], :] - coords_3d[:, l_idx[1], :]

    # 해부학 기준 적용
    forward_ref = np.array([1.0, 0.0, 0.0])
    lateral_ref = np.array([0.0, 1.0, 0.0])

    forward_vec = (1 - alpha_anatomy) * forward_vec + alpha_anatomy * forward_ref
    lateral_vec = (1 - alpha_anatomy) * lateral_vec + alpha_anatomy * lateral_ref

    # 정규화
    forward_vec /= np.linalg.norm(forward_vec, axis=1, keepdims=True) + 1e-8
    lateral_vec /= np.linalg.norm(lateral_vec, axis=1, keepdims=True) + 1e-8

    # Up 벡터 계산
    up_vec = np.cross(forward_vec, lateral_vec)
    up_vec /= np.linalg.norm(up_vec, axis=1, keepdims=True) + 1e-8

    # 직교 좌표계 재계산
    lateral_vec = np.cross(up_vec, forward_vec)

    # 목표 좌표계
    target_mat = np.tile(np.eye(3), (N, 1, 1))

    # 원본 좌표계
    source_mat = np.stack([forward_vec, lateral_vec, up_vec], axis=2)

    # 회전행렬 → 쿼터니언
    R_align = target_mat @ np.transpose(source_mat, (0, 2, 1))
    quats = R.from_matrix(R_align).as_quat()  # (N,4) [x,y,z,w]

    # 회전 적용
    R_all = R.from_quat(quats)
    coords_rot = R_all.apply(coords_3d.reshape(N, -1, 3).reshape(-1, 3))
    coords_rot = coords_rot.reshape(N, -1)

    # DataFrame 반환
    coord_cols = df.filter(regex='_(x|y|z)$').columns
    df_out = pd.DataFrame(coords_rot, columns=coord_cols)
    df_out[["quat_x", "quat_y", "quat_z", "quat_w"]] = quats

    return df_out


def orienting_fix_inverse(df_oriented):
    """
    orienting_fix로 정렬된 좌표를 복구.

    Args:
        df_oriented: orienting_fix 출력 DataFrame
                     (정렬된 좌표 + quat_x/y/z/w)

    Returns:
        DataFrame: 복원된 원본 좌표
    """
    df = df_oriented.copy()
    coords = df.filter(regex='_(x|y|z)$').values
    N = coords.shape[0]
    J = coords.shape[1] // 3

    coords_3d = coords.reshape(N, J, 3)

    quats = df[["quat_x", "quat_y", "quat_z", "quat_w"]].values
    R_all = R.from_quat(quats).inv()
    coords_orig = R_all.apply(coords_3d.reshape(-1, 3)).reshape(N, -1)

    coord_cols = df.filter(regex='_(x|y|z)$').columns
    df_out = pd.DataFrame(coords_orig, columns=coord_cols)

    return df_out
'''
df_oriented = orienting_fix(
    df,
    forward_pair=("kp_3", "kp_8"),   # 전방축: 목~골반
    lateral_pair=("kp_1", "kp_2"),   # 좌/우 어깨
    alpha_anatomy=0.3                 # 해부학 기준축 30% 혼합
)
df_restored = orienting_fix_inverse(df_oriented)
'''

def rotate_yaw(data, center_idx=8, forward_idx=3, verbose=False, skip_centering=False, eps=1e-12):
    """
    Rotates 3D joint data to align the forward direction with the x-axis.

    Args:
        data: (N, J*3) or (N, J, 3) array, or a pandas.DataFrame.
              If DataFrame, columns must include joint coords like 'kp_0_x','kp_0_y','kp_0_z',...
              Non-coordinate columns are preserved and coords are overwritten in-place.
        center_idx: index of the center joint (e.g., tail base)
        forward_idx: index of the forward joint (e.g., head)
        verbose: print brief info
        skip_centering: if True, skip centering around center joint
        eps: small value to avoid division by zero
    Returns:
        If input is DataFrame: DataFrame (same as input) with rotated coords written back.
        If input is ndarray: ndarray of the same shape as input (coords rotated).
    """

    # --- Helper: sort & select coordinate columns in DF ---
    def _coord_cols_sorted(df_cols):
        cols = [c for c in df_cols if str(c).endswith(('_x','_y','_z'))]
        if not cols:
            raise ValueError("No coordinate columns found (expected names ending with _x/_y/_z).")
        def key(c):
            s = str(c)
            m = re.search(r'kp[_\-]?(\d+)', s)
            kp_id = int(m.group(1)) if m else 10**9  # non-matching goes last
            axis_ord = 0 if s.endswith('_x') else (1 if s.endswith('_y') else 2)
            return (kp_id, axis_ord)
        return sorted(cols, key=key)

    input_is_df = isinstance(data, pd.DataFrame)

    if input_is_df:
        # 1) 좌표 컬럼만 자동 선별 + 정렬 (kp_0_x, kp_0_y, kp_0_z, kp_1_x, ...)
        coord_cols = _coord_cols_sorted(data.columns)
        arr = data[coord_cols].to_numpy()
        N, C = arr.shape
        if C % 3 != 0:
            raise ValueError(f"Coordinate column count must be multiple of 3, got {C}.")
        J = C // 3
        data_3d = arr.reshape(N, J, 3)
    else:
        arr = np.asarray(data)
        if arr.ndim == 3:
            # (N, J, 3)
            if arr.shape[2] != 3:
                raise ValueError(f"Last dim must be 3 for (N,J,3) input, got {arr.shape}.")
            data_3d = arr
            N, J, _ = data_3d.shape
        elif arr.ndim == 2:
            # (N, J*3)
            N, C = arr.shape
            if C % 3 != 0:
                raise ValueError(f"Second dim must be multiple of 3, got {C}.")
            J = C // 3
            data_3d = arr.reshape(N, J, 3)
        else:
            raise ValueError(f"Input must be 2D or 3D array, got shape {arr.shape}.")

    if center_idx < 0 or center_idx >= J or forward_idx < 0 or forward_idx >= J:
        raise IndexError(f"center_idx ({center_idx})/forward_idx ({forward_idx}) out of range [0,{J-1}].")

    # 2) Centering (optional)
    if not skip_centering:
        center = data_3d[:, center_idx, :]        # (N,3)
        centered_3d = data_3d - center[:, None, :]  # (N,J,3)
    else:
        centered_3d = data_3d

    # 3) Yaw 계산 (xy 평면에서의 전방 벡터 각도)
    fx = centered_3d[:, forward_idx, 0]
    fy = centered_3d[:, forward_idx, 1]

    # 전방 벡터가 0에 가까울 때 안전장치
    mag = np.sqrt(fx*fx + fy*fy)
    zero_mask = mag < eps
    if np.any(zero_mask):
        if verbose:
            n = int(zero_mask.sum())
            print(f"[rotate_yaw] Warning: forward vector magnitude ~0 detected in {n} rows; yaw set to 0.")
        fx = fx.copy(); fy = fy.copy()
        fx[zero_mask] = 1.0
        fy[zero_mask] = 0.0

    yaw = np.arctan2(fy, fx)          # (N,)
    cos_yaw = np.cos(-yaw)
    sin_yaw = np.sin(-yaw)

    # 4) Z-축 회전 행렬 (N,3,3)
    Rz = np.zeros((N, 3, 3), dtype=centered_3d.dtype)
    Rz[:, 0, 0] = cos_yaw
    Rz[:, 0, 1] = -sin_yaw
    Rz[:, 1, 0] = sin_yaw
    Rz[:, 1, 1] = cos_yaw
    Rz[:, 2, 2] = 1

    # 5) 회전 적용: (N,3,3) · (N,J,3)^T → (N,J,3)
    rotated_3d = np.einsum('nij,nkj->nki', Rz, centered_3d)

    # 6) 반환 형태 맞추기
    if input_is_df:
        out = data.copy()
        out.loc[:, coord_cols] = rotated_3d.reshape(len(out), -1)
        if verbose:
            print(f"[rotate_yaw] DataFrame in/out; coords overwritten. N={len(out)}, J={J}")
        return out
    else:
        # numpy 입력은 동일한 shape으로 반환
        return rotated_3d if arr.ndim == 3 else rotated_3d.reshape(N, J*3)
    

def clean_df(df):
    """
    CSV에서 frame, id 컬럼을 제거하고
    kp_ 로 시작하는 좌표들만 남긴 DataFrame 반환
    """
    # kp_로 시작하는 컬럼만 선택
    coord_cols = [col for col in df.columns if col.startswith("kp_")]
    clean = df[coord_cols].copy()
    return clean
'''
df1 = pd.read_csv("../normal1.csv")
df2 = pd.read_csv("../normal2.csv")

clean1 = clean_df(df1)
clean2 = clean_df(df2)

yaw1 = relocate.rotate_yaw(clean1)
yaw2 = relocate.rotate_yaw(clean2)
'''   