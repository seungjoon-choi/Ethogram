import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from scipy.stats import norm

def move_pause_graph(emb,
                     fs=30.0,
                     eps=1e-10,
                     speed_smooth_win=None,   # ← 추가: 속도 롤링-중앙값 창(프레임). 예: 5
                     smooth_method="median",  # "median" | "mean"
                     show=True):
    """
    UMAP 임베딩(2D/3D)에서 프레임 간 속도를 구해 GMM으로 pause/move 분리하고
    4개 패널(분포, 임베딩 산점도, 시간-속도, 점유율)을 그립니다.

    Args
    - emb: (T,2) 또는 (T,3) ndarray/DataFrame
    - fs : 샘플링 주파수(프레임/초)
    - speed_smooth_win: 속도 시계열 롤링 창(프레임). 0/None이면 스무딩 없음.
    - smooth_method: "median"(권장) 또는 "mean"
    """
    Z = emb.values if isinstance(emb, pd.DataFrame) else np.asarray(emb)
    assert Z.ndim == 2 and Z.shape[1] in (2, 3), "emb must be (T,2) or (T,3)"
    dt = 1.0 / fs

    # --- 속도 계산 (한 프레임 차분의 노름)
    v = np.linalg.norm(np.diff(Z, axis=0), axis=1) / dt
    v = np.r_[0.0, v]  # 길이 맞추기

    # --- 롤링 스무딩(옵션)
    if speed_smooth_win and speed_smooth_win > 1:
        win = int(speed_smooth_win)
        if win % 2 == 0:  # 중앙 정렬 특성상 홀수 창 권장
            win += 1
        s = pd.Series(v)
        if smooth_method == "mean":
            v_s = s.rolling(win, center=True, min_periods=1).mean().to_numpy()
        else:  # "median"
            v_s = s.rolling(win, center=True, min_periods=1).median().to_numpy()
    else:
        v_s = v

    # --- GMM으로 pause/move 분리 (log10(speed))
    x = np.log10(v_s + eps)[:, None]
    gm = GaussianMixture(n_components=2, covariance_type="full", random_state=42).fit(x)
    means = gm.means_.ravel()
    move_comp = np.argmax(means)   # 평균 큰 쪽을 'move'
    proba = gm.predict_proba(x)[:, move_comp]
    labels = (proba >= 0.5).astype(int)  # 1=move, 0=pause

    # 임계값(사후확률 0.5) 표시용
    grid = np.linspace(x.min(), x.max(), 2000).reshape(-1, 1)
    grid_prob = gm.predict_proba(grid)[:, move_comp]
    thr_log = float(grid[np.argmin(np.abs(grid_prob - 0.5))])
    thr_speed = 10 ** thr_log

    if show:
        fig = plt.figure(figsize=(12, 8))

        # (1) log10(speed) + GMM
        ax1 = plt.subplot2grid((2, 3), (0, 0))
        ax1.hist(np.log10(v_s + eps), bins=80, density=True, alpha=0.4, color="gray", label="log10 speed")
        xx = grid.ravel()
        pdf = (gm.weights_[0]*norm.pdf(xx, gm.means_[0,0], np.sqrt(gm.covariances_[0].ravel()[0])) +
               gm.weights_[1]*norm.pdf(xx, gm.means_[1,0], np.sqrt(gm.covariances_[1].ravel()[0])))
        ax1.plot(xx, pdf, 'k', lw=1.5, label="GMM total")
        for k in range(2):
            ax1.plot(xx, gm.weights_[k]*norm.pdf(xx, gm.means_[k,0], np.sqrt(gm.covariances_[k].ravel()[0])),
                     '--', lw=1, label=f"comp{k} (μ={gm.means_[k,0]:.2f})")
        ax1.axvline(thr_log, color='r', ls='--', label=f"thr (v≈{thr_speed:.2e})")
        ax1.set_xlabel("log10 speed"); ax1.set_ylabel("density"); ax1.legend(frameon=False, fontsize=8)

        # (2) UMAP 산점도
        if Z.shape[1] == 3:
            from mpl_toolkits.mplot3d import Axes3D  # noqa
            ax2 = plt.subplot2grid((2, 3), (0, 1), projection='3d', colspan=2)
            m = labels.astype(bool)
            ax2.scatter(Z[~m, 0], Z[~m, 1], Z[~m, 2], s=4, alpha=0.6, label="pause")
            ax2.scatter(Z[m, 0],  Z[m, 1],  Z[m, 2],  s=6, alpha=0.6, label="move")
            ax2.set_xlabel("UMAP-1"); ax2.set_ylabel("UMAP-2"); ax2.set_zlabel("UMAP-3")
        else:
            ax2 = plt.subplot2grid((2, 3), (0, 1), colspan=2)
            m = labels.astype(bool)
            ax2.scatter(Z[~m, 0], Z[~m, 1], s=4, alpha=0.6, label="pause")
            ax2.scatter(Z[m, 0],  Z[m, 1],  s=6, alpha=0.6, label="move")
            ax2.set_xlabel("UMAP-1"); ax2.set_ylabel("UMAP-2")
        ax2.set_title("UMAP (pause/move)"); ax2.legend(frameon=False, fontsize=8)

        # (3) 시간-속도
        ax3 = plt.subplot2grid((2, 3), (1, 0))
        ax3.plot(v_s, color='0.2', lw=0.8)
        ax3.axhline(thr_speed, color='r', ls='--', label='threshold')
        ax3.fill_between(np.arange(len(labels)), 0, v_s, where=(labels==0),
                         color='C0', alpha=0.15, label='pause')
        ax3.set_xlabel("time (frames)")
        ax3.set_ylabel("speed (embedding units/s)")
        ax3.set_title("Speed over time"); ax3.legend(frameon=False, fontsize=8)

        # (4) 점유율
        ax4 = plt.subplot2grid((2, 3), (1, 1), colspan=2)
        frac_pause = (labels == 0).mean()
        ax4.bar(["pause", "move"], [frac_pause, 1-frac_pause], color=["C0", "C1"], alpha=0.8)
        ax4.set_ylim(0, 1); ax4.set_ylabel("fraction")
        ax4.set_title(f"Occupancy: pause={100*frac_pause:.1f}%, move={100*(1-frac_pause):.1f}%")
        plt.tight_layout(); plt.show()

    return labels, v_s, thr_speed
'''
labels, v_s, thr = move_pause_graph(emb, fs=30,
                                    speed_smooth_win=5,  # 3–7 권장
                                    smooth_method="median")
'''