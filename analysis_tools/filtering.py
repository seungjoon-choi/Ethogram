import numpy as np

def kalman_filter(data, process_variance=1e-4, measurement_variance=1e-2):
    """
    UMAP 2D 데이터를 위한 간단한 칼만 필터 구현.

    Parameters:
        data (np.ndarray): (N, 2) 형태의 2차원 시계열 데이터
        process_variance (float): 시스템 노이즈 공분산
        measurement_variance (float): 관측 노이즈 공분산

    Returns:
        np.ndarray: 필터링된 데이터
    """
    n_timesteps, n_dim = data.shape
    filtered = np.zeros((n_timesteps, n_dim))
    
    # 초기값
    x = data[0]
    P = np.eye(n_dim)

    Q = process_variance * np.eye(n_dim)
    R = measurement_variance * np.eye(n_dim)
    A = np.eye(n_dim)
    H = np.eye(n_dim)

    for t in range(n_timesteps):
        # 예측 단계
        x_pred = A @ x
        P_pred = A @ P @ A.T + Q

        # 업데이트 단계
        z = data[t]
        y = z - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)

        x = x_pred + K @ y
        P = (np.eye(n_dim) - K @ H) @ P_pred

        filtered[t] = x

    return filtered

'''
df = pd.read_csv("umap_embedding.csv")
umap_data = df.values

smoothed = kalman_filter(umap_data)

plt.plot(umap_data[:, 0], umap_data[:, 1], color='gray', label='Original')
plt.plot(smoothed[:, 0], smoothed[:, 1], color='blue', label='Kalman Smoothed')
plt.legend()
plt.show()
'''
import numpy as np
import pandas as pd

def kalman_umap_cv(
    embedding,
    dt=1.0,                      # float 또는 길이 N의 1D 배열
    q="auto", r="auto",          # 수치 or "auto"
    q_scale=1.0, r_scale=1.0,    # 자동 추정값에 곱해 미세조정
    use_smoother=True,
    return_dataframe=True,       # 입력이 array여도 DF로 반환
    colnames=("UMAP-1","UMAP-2","UMAP-3"),
    dtype=np.float32
):
    """
    Constant-Velocity Kalman filter (+ optional RTS smoother) for time-ordered UMAP embeddings.

    Parameters
    ----------
    embedding : (N, D) array-like or DataFrame
    dt : float or (N,) array-like
        Frame interval(s). If array is given, per-step model is built.
    q, r : float or "auto"
        Process / measurement noise scale. If "auto", estimated from data statistics.
    q_scale, r_scale : float
        Multipliers applied to auto-estimated q/r for fine tuning.
    use_smoother : bool
        Apply RTS smoother (backward pass).
    return_dataframe : bool
        Return pandas.DataFrame with *_kf columns.
    colnames : tuple
        Column names when input is array.
    dtype : np.dtype
        Internal dtype (float32 recommended).

    Returns
    -------
    filtered : (N, D) array or DataFrame (columns: <col>_kf)
    """
    # ----- prepare -----
    if isinstance(embedding, pd.DataFrame):
        Z = embedding.values.astype(dtype, copy=False)
        cols = list(embedding.columns)
    else:
        Z = np.asarray(embedding, dtype=dtype)
        cols = list(colnames)[:Z.shape[1]]
    N, D = Z.shape
    if N < 2:
        raise ValueError("Need at least 2 frames.")
    dt_arr = np.full(N, float(dt), dtype=dtype) if np.isscalar(dt) else np.asarray(dt, dtype=dtype)
    if dt_arr.shape[0] != N:
        raise ValueError("dt must be scalar or length-N array.")

    # ----- robust auto-estimation for q, r -----
    def robust_var(x, axis=0):
        # median absolute deviation based variance proxy
        med = np.nanmedian(x, axis=axis)
        mad = np.nanmedian(np.abs(x - med), axis=axis)
        # For Gaussian: MAD ≈ 0.6745 * sigma  -> sigma^2 ≈ (MAD/0.6745)^2
        return (mad / 0.6745) ** 2

    diffs = np.diff(Z, axis=0)                     # velocity proxy
    acc = np.diff(diffs, axis=0)                   # acceleration proxy

    if r == "auto":
        r_dim = robust_var(diffs, axis=0)          # per-dim
        r_val = float(np.nanmean(r_dim)) * r_scale
    else:
        r_val = float(r)

    if q == "auto":
        if acc.shape[0] > 0:
            q_dim = robust_var(acc, axis=0)
            q_val = float(np.nanmean(q_dim)) * q_scale
        else:
            q_val = float(np.nanmean(robust_var(diffs, axis=0))) * 0.1 * q_scale
    else:
        q_val = float(q)

    # Measurement noise matrix (D x D)
    R = np.eye(D, dtype=dtype) * r_val

    # State: [pos, vel] per dimension -> size 2D
    H_block = np.array([[1.0, 0.0]], dtype=dtype)      # observe position only
    H = np.kron(np.eye(D, dtype=dtype), H_block)       # (D, 2D)
    I = np.eye(2*D, dtype=dtype)

    # initial state (use first valid obs)
    x = np.zeros((2*D,), dtype=dtype)
    first_valid = np.where(np.all(np.isfinite(Z), axis=1))[0]
    if len(first_valid) > 0:
        x[0::2] = Z[first_valid[0]]
    P = np.eye(2*D, dtype=dtype) * 1.0

    xs = np.zeros((N, 2*D), dtype=dtype)
    Ps = np.zeros((N, 2*D, 2*D), dtype=dtype)

    # ----- forward filter -----
    for t in range(N):
        dt_t = float(dt_arr[t])

        # build per-step A, Q for CV model
        A_block = np.array([[1.0, dt_t],
                            [0.0, 1.0]], dtype=dtype)
        A = np.kron(np.eye(D, dtype=dtype), A_block)

        Q_block = np.array([[dt_t**4/4, dt_t**3/2],
                            [dt_t**3/2, dt_t**2   ]], dtype=dtype)
        Q = q_val * np.kron(np.eye(D, dtype=dtype), Q_block)

        # predict
        x = A @ x
        P = A @ P @ A.T + Q

        # update (skip NaN dims)
        z = Z[t]
        valid = np.isfinite(z)
        if np.any(valid):
            H_t = H[valid]                  # (d_valid, 2D)
            R_t = R[np.ix_(valid, valid)]
            y = z[valid] - (H_t @ x)
            S = H_t @ P @ H_t.T + R_t
            K = P @ H_t.T @ np.linalg.inv(S)
            x = x + K @ y
            P = (I - K @ H_t) @ P

        xs[t] = x
        Ps[t] = P

    filt_pos = xs[:, 0::2]

    # ----- RTS smoother -----
    if use_smoother and N >= 2:
        x_s = xs.copy()
        P_s = Ps.copy()
        for t in range(N-2, -1, -1):
            dt_t = float(dt_arr[t+1])  # same A,Q as used to go t -> t+1
            A_block = np.array([[1.0, dt_t],
                                [0.0, 1.0]], dtype=dtype)
            A = np.kron(np.eye(D, dtype=dtype), A_block)
            Q_block = np.array([[dt_t**4/4, dt_t**3/2],
                                [dt_t**3/2, dt_t**2   ]], dtype=dtype)
            Q = q_val * np.kron(np.eye(D, dtype=dtype), Q_block)

            P_pred = A @ Ps[t] @ A.T + Q
            C = Ps[t] @ A.T @ np.linalg.inv(P_pred)
            x_s[t] = xs[t] + C @ (x_s[t+1] - (A @ xs[t]))
            P_s[t] = Ps[t] + C @ (P_s[t+1] - P_pred) @ C.T
        filt_pos = x_s[:, 0::2]

    if return_dataframe:
        out_cols = [f"{c}_kf" for c in cols[:D]]
        return pd.DataFrame(filt_pos, columns=out_cols)
    return filt_pos
'''
df = pd.read_csv("3data_umap_3d.csv")  # columns: UMAP-1, UMAP-2, UMAP-3

# 시간 간격이 일정한 경우 (예: 1 프레임)
df_kf = kalman_umap_cv(df, dt=1.0, q="auto", r="auto", use_smoother=True)
df_kf.to_csv("3data_umap_3d_kf.csv", index=False)
'''