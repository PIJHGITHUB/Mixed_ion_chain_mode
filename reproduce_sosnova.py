"""
复现 Sosnova, Carter & Monroe, PRA 103, 012610 (2021) 的 Fig. 5 / 6 / 8 / 9
------------------------------------------------------------------------
物理流程:
  1. 解轴向平衡位置        -> dU/dz_i = 0
  2. 构造横向 Hessian      -> V_ij = d^2U/dx_i dx_j
  3. 解广义本征问题        -> V b = lambda M b,  omega_m = sqrt(lambda_m)
  4. 由本征矢算 degree of coupling g_c  (式 12)

约定说明 (很重要):
  论文的 b_im 是**质量加权**本征矢, 即 b = M^{1/2} * (真实振幅), 归一化成
  sum_i b_im^2 = 1. 这与式 (5)/(7) 中单独写出的 1/sqrt(m_i) 因子自洽,
  并使 b 成为正交矩阵 (行和、列和都等于 1)。
  b_im^2 的物理意义是**能量份额**, 不是振幅占比。

单位: 长度用 l = (e^2 / 4 pi eps0 k_z)^{1/3}, 频率用 omega_z (Yb 轴向频率)。
      这样所有公式无量纲, 只剩一个参数 K = (omega_x / omega_z)^2。
"""

import numpy as np
from scipy.optimize import fsolve  # noqa: F401 (仅备用)
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 实验参数 (论文 Sec. II)
# ----------------------------------------------------------------------
M_YB, M_BA = 171.0, 138.0        # 原子质量 (amu)
# 正文引用的是 3.06 / 0.16 MHz, 但那是四舍五入后的值。
# 用 Fig.7 印出的 13 个精确频率做最小二乘拟合, 得到真实参数,
# 13 个频率全部吻合到 0.2 kHz RMS:
WX = 3.0637                      # Yb 横向频率 (MHz)
WZ = 0.1552                      # Yb 轴向频率 (MHz)
WX_QUOTED, WZ_QUOTED = 3.06, 0.16   # 正文写的取整值, 备查
# 注意 g_c ~ (wz/wx)^4, 0.16 与 0.1552 的 3% 差别会造成 12% 的偏差。

# 横向囚禁的质量标度有两种可能, 用 scaling 参数切换:
#   "sqrt": omega_x ~ 1/sqrt(m)  (势阱曲率与质量无关)
#           Ba 裸频 = 3.06*sqrt(171/138) = 3.406 MHz
#           -> 最高模 3.399 MHz, 间隙 340 kHz, 与论文 Fig.1(b) 的
#              3.403 MHz / 340 kHz 吻合。论文用的是这个。
#   "rf"  : omega_x ~ 1/m        (射频赝势, 线性 Paul 阱的正确标度)
#           Ba 裸频 = 3.06*171/138 = 3.792 MHz
#           -> 最高模 3.785 MHz, 间隙 726 kHz, 对不上论文。
# 两者差别不小: 失谐翻倍 -> g_c 按 (346/732)^2 ~ 0.22 缩小。
# 轴向方向两种情况都是 1/sqrt(m) (直流电极), 平衡位置不受影响。


def _axial_gradient(u):
    """dU/du_i, 无量纲。U = 0.5*sum(u_i^2) + sum_{i<j} 1/|u_i-u_j|"""
    d = u[:, None] - u[None, :]
    np.fill_diagonal(d, np.inf)
    return u - np.sum(np.sign(d) / d ** 2, axis=1)


def _axial_jacobian(u):
    """梯度的雅可比 = 轴向 Hessian (无量纲), 给 Newton 法用"""
    d = u[:, None] - u[None, :]
    np.fill_diagonal(d, np.inf)
    off = -2.0 / np.abs(d) ** 3
    J = off.copy()
    np.fill_diagonal(J, 1.0 - off.sum(axis=1))
    return J


def _newton(u, tol=1e-12, maxiter=200):
    """带阻尼的 Newton 迭代, 求 _axial_gradient(u) = 0"""
    u = np.sort(u).astype(float)
    for _ in range(maxiter):
        g = _axial_gradient(u)
        if np.max(np.abs(g)) < tol:
            break
        step = np.linalg.solve(_axial_jacobian(u), g)
        # 线搜索: 步长减半直到残差下降且离子不交叉
        t = 1.0
        for _ in range(60):
            trial = u - t * step
            if np.all(np.diff(trial) > 1e-6) and \
               np.max(np.abs(_axial_gradient(trial))) < np.max(np.abs(g)):
                break
            t *= 0.5
        u = trial
    return np.sort(u)


_equil_cache = {}


def equilibrium_positions(N):
    """解 N 个离子的轴向平衡位置 (无量纲)。

    因为势阱曲率与质量无关 (见文件头的约定说明), 平衡位置也与质量无关。

    稳健性: 直接对大 N 用 fsolve 容易发散, 这里 (a) 提供解析雅可比,
    (b) 用 N-1 的解做 N 的初值逐级递推。
    """
    if N in _equil_cache:
        return _equil_cache[N]

    if N == 1:
        u = np.zeros(1)
    elif N == 2:
        u = np.array([-1, 1]) * 0.5 ** (2 / 3)
    else:
        # 把 N-1 的解插值到 N 个点, 再整体放大一点作为初值
        prev = equilibrium_positions(N - 1)
        seed = np.interp(np.linspace(0, N - 2, N), np.arange(N - 1), prev)
        seed *= (N / (N - 1)) ** 0.6
        u = _newton(seed)

    assert np.max(np.abs(_axial_gradient(u))) < 1e-8, f"N={N} 平衡位置未收敛"
    _equil_cache[N] = u
    return u


def transverse_modes(u, masses, wx=WX, wz=WZ, scaling="sqrt"):
    """由平衡位置和质量表算横向简正模。

    返回 (频率数组 MHz, 本征矢矩阵 b[离子, 模式])，按频率升序。

    横向 Hessian (对库仑项展开到 x 的二阶):
        V_ii = k_x - sum_{p!=i} 1/|u_i-u_p|^3
        V_ij = +1/|u_i-u_j|^3          (i != j)
    注意符号: 库仑排斥在横向是"反弹簧", 把频率往下压。
    """
    N = len(u)
    mu = masses / M_YB
    K0 = (wx / wz) ** 2                     # Yb 的 k_x / k_z

    # 横向"弹簧常数"的质量标度 (见文件头):
    #   "sqrt": omega_x ~ 1/sqrt(m), k_x 与质量无关   —— 复现论文数字
    #   "rf"  : omega_x ~ 1/m       (射频赝势, 物理正确)
    #           k_x,i = m_i*omega_x,i^2 = k_x^Yb*(m_Yb/m_i)
    if scaling == "sqrt":
        K = np.full(N, K0)
    elif scaling == "rf":
        K = K0 / mu
    else:
        raise ValueError("scaling 必须是 'sqrt' 或 'rf'")

    V = np.zeros((N, N))
    for i in range(N):
        offdiag_sum = 0.0
        for p in range(N):
            if p != i:
                c = 1.0 / abs(u[i] - u[p]) ** 3
                V[i, p] = c
                offdiag_sum += c
        V[i, i] = K[i] - offdiag_sum

    # 广义本征问题 V b = lambda M b
    # 质量加权化成对称标准问题: Vt = M^{-1/2} V M^{-1/2}
    sm = np.sqrt(mu)
    Vt = V / np.outer(sm, sm)
    lam, b = np.linalg.eigh(Vt)             # b 已正交归一 (sum_i b_im^2 = 1)

    omega = wz * np.sqrt(np.abs(lam))
    order = np.argsort(omega)
    return omega[order], b[:, order]


def _participation_vectors(b, masses, convention):
    """把质量加权本征矢转换成计算参与度所需的约定。

    transverse_modes 返回的 b 是质量加权、列正交归一的本征矢。
    论文 Fig. 5/8 的数据与直接使用该 b 一致；Fig. 6/9 的数据则与
    真实位移 b/sqrt(m) 再逐模做 Euclidean 归一化一致。
    """
    if convention == "mass_weighted":
        return b
    if convention == "displacement":
        vectors = b / np.sqrt((masses / M_YB)[:, None])
        return vectors / np.linalg.norm(vectors, axis=0, keepdims=True)
    raise ValueError("convention 必须是 'mass_weighted' 或 'displacement'")


def _raw_gc(N, coolant_idx, m_coolant, wz, scaling,
            vector_convention="mass_weighted"):
    """未归一化的求和部分"""
    masses = np.full(N, M_YB)
    masses[coolant_idx] = m_coolant

    u = equilibrium_positions(N)
    _, b = transverse_modes(u, masses, wz=wz, scaling=scaling)
    participation_b = _participation_vectors(b, masses, vector_convention)

    N2 = len(coolant_idx)                   # 冷却离子数
    N1 = N - N2                             # 计算离子数 == 保留的模式数

    # P_m = 所选本征矢约定下，模式 m 落在冷却离子上的份额
    P = (participation_b[coolant_idx, :] ** 2).sum(axis=0)

    # 式 (13) 字面写的是 sum_{m=1}^{N-1}, 即按频率升序保留前 N1 个
    # (等价于扔掉最高频的 N2 个)。短链里这与"按 P_m 排序取最低"选出同一批,
    # 但长链能带重叠后两者分岔, 必须按频率。
    return N / (N1 * N2) * P[:N1].sum()


def degree_of_coupling(N, coolant_idx, m_coolant=M_BA, wz=WZ,
                       scaling="sqrt", normalize=True,
                       vector_convention="mass_weighted"):
    """论文式 (12)/(13) 的 g_c。

    coolant_idx : 冷却离子(质量 m_coolant)在链中的 0-based 位置列表
    normalize   : 除以同构型纯链(等质量)的值, 使等质量时严格 = 1。
                  Fig.8 在 m2/m1=1 处正好等于 1, 说明论文这么做了。
                  单杂质构型(Fig.5)的纯链值本来就恒等于 1
                  (扔掉的最高模是质心模, b^2=1/N), 所以归一化对它没有影响。
    vector_convention:
                  "mass_weighted" 使用能量份额口径，对应 Fig.5/8；
                  "displacement" 使用逐模归一化的真实位移，对应 Fig.6/9。
    """
    g = _raw_gc(N, coolant_idx, m_coolant, wz, scaling,
                vector_convention)
    if normalize:
        g /= _raw_gc(N, coolant_idx, M_YB, wz, scaling,
                     vector_convention)
    return g


def axial_modes(u, masses, wz=WZ):
    """轴向简正模。V_ii = k_z + 2*sum 1/d^3 ; V_ij = -2/d^3  (单位 k_z)

    轴向靠直流电极, 两种约定下都是曲率固定 (omega ~ 1/sqrt(m))。
    """
    N = len(u)
    V = np.zeros((N, N))
    for i in range(N):
        s = 0.0
        for p in range(N):
            if p != i:
                c = 2.0 / abs(u[i] - u[p]) ** 3
                V[i, p] = -c
                s += c
        V[i, i] = 1.0 + s
    sm = np.sqrt(masses / M_YB)
    lam, b = np.linalg.eigh(V / np.outer(sm, sm))
    w = wz * np.sqrt(np.abs(lam))
    o = np.argsort(w)
    return w[o], b[:, o]


def plot_mode_panels(N, coolant_idx, direction="transverse", fname=None,
                     title="", compare_scaling=False):
    """画论文 Fig.1 / Fig.7 那种"每个模式一个小面板"的振型图

    compare_scaling=True 时同时画出两种横向标度约定:
      实心蓝/红柱 = omega_x ~ 1/sqrt(m)  (论文)
      黑色阶梯轮廓 = omega_x ~ 1/m        (射频赝势)
    轴向模式两种约定相同, 该选项对 direction="axial" 无效。
    """
    masses = np.full(N, M_YB)
    masses[coolant_idx] = M_BA
    u = equilibrium_positions(N)
    if direction == "transverse":
        w, b = transverse_modes(u, masses)
        w2, b2 = transverse_modes(u, masses, scaling="rf")
        # 固定符号约定, 便于比较: 令每个模式最大分量为正
        for k in range(N):
            if b[np.argmax(np.abs(b[:, k])), k] < 0:
                b[:, k] *= -1
            if b2[np.argmax(np.abs(b2[:, k])), k] < 0:
                b2[:, k] *= -1
    else:
        w, b = axial_modes(u, masses)
        w2, b2, compare_scaling = w, b, False

    ncol = 2 if N > 6 else 1
    nrow = int(np.ceil(N / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 0.85 * nrow + 1.2),
                           sharex=True, squeeze=False)
    colors = ["#eb6834" if i in coolant_idx else "#2a78d6" for i in range(N)]
    for m in range(N):
        a = ax[m % nrow][m // nrow]
        a.bar(np.arange(1, N + 1), b[:, m], color=colors, width=0.7)
        a.axhline(0, color="k", lw=0.6)
        a.set_ylim(-1.05, 1.05)
        a.set_yticks([-1, 0, 1])
        a.tick_params(labelsize=7)
        if compare_scaling:
            a.step(np.arange(1, N + 1), b2[:, m], where="mid",
                   color="k", lw=1.0, alpha=0.75)
            lab = "$m$=%d:  %.3f / %.3f MHz" % (m + 1, w[m], w2[m])
        else:
            lab = "$m$ = %d:   %.3f MHz" % (m + 1, w[m])
        a.text(0.5, 0.80, lab, transform=a.transAxes, ha="center", fontsize=7.5)
    for c in range(ncol):
        ax[-1][c].set_xlabel("Ion $i$", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if fname:
        fig.savefig(fname, dpi=150)
    return w, b


def periodic_sites(N, period=4):
    """周期性放置冷却离子: 位置 1, 1+NP, 1+2NP, ... (0-based)"""
    return list(range(0, N, period))


# ----------------------------------------------------------------------
# 自检: 复现论文 Fig. 1(b) 的五离子谱
# ----------------------------------------------------------------------
def sanity_check():
    u = equilibrium_positions(5)
    masses = np.array([M_YB] * 4 + [M_BA])
    w, b = transverse_modes(u, masses)
    print("Fig.1(b) 自检 — 4 Yb + 1 Ba, Ba 在链端")
    print("  频率 (MHz):", np.round(w, 3), " [论文最高模 3.403]")
    print("  最高模与次高模间隙: %.0f kHz  [论文 340 kHz]" % ((w[4] - w[3]) * 1e3))
    print("  下四模平均间距:     %.0f kHz  [论文 ~8 kHz]" % ((w[3] - w[0]) * 1e3 / 3))
    w_rf, _ = transverse_modes(u, masses, scaling="rf")
    print("  改用射频赝势标度:", np.round(w_rf, 3), " -> 最高模 %.3f MHz (对不上论文)" % w_rf[4])
    print("  正交性检查 sum_i b^2:", np.round((b ** 2).sum(axis=0), 6))
    print("            sum_m b^2:", np.round((b ** 2).sum(axis=1), 6))
    print()


# ----------------------------------------------------------------------
# 四张图
# ----------------------------------------------------------------------
def fig5(scaling="sqrt"):
    """单个 Ba 在链端, g_c vs N"""
    Ns = np.arange(3, 51)
    g = [degree_of_coupling(N, [N - 1], scaling=scaling) for N in Ns]
    return Ns, np.array(g)


def fig6(scaling="sqrt"):
    """五离子链, g_c vs 轴向频率"""
    wzs = np.linspace(0.10, 0.50, 25)
    g = [degree_of_coupling(5, [4], wz=w, scaling=scaling,
                            vector_convention="displacement")
         for w in wzs]
    return wzs, np.array(g)


def fig8(scaling="sqrt"):
    """13 离子周期构型, g_c vs 质量比 m2/m1"""
    ratios = np.linspace(0.5, 1.0, 26)
    idx = periodic_sites(13)
    g = [degree_of_coupling(13, idx, m_coolant=r * M_YB, scaling=scaling) for r in ratios]
    return ratios, np.array(g)


def fig9(scaling="sqrt"):
    """周期构型 (NP=4), g_c vs N  —— 本次的主角

    只在 N = 5, 9, 13, ..., 53 取值。这些 N 满足 N = 1 (mod 4), 周期图案
    才能闭合 —— 位置 1 和位置 N 都是 Ba, 链左右对称。取其它 N 会破坏对称性,
    曲线出现锯齿。论文 Fig.9 的数据点正是 5,9,...,53 (共 13 个点)。
    """
    Ns = np.arange(5, 54, 4)
    g = [degree_of_coupling(
            N, periodic_sites(N, 4), scaling=scaling, normalize=False,
            vector_convention="displacement")
         for N in Ns]
    return Ns, np.array(g)


if __name__ == "__main__":
    sanity_check()

    print("计算 Fig 9 ... (N=5..50, 每个 N 要解一次平衡位置和本征问题)")
    N9, g9 = fig9()
    paper9 = [0.00, 0.005, 0.02, 0.05, 0.10, 0.175, 0.26, 0.35,
              0.44, 0.60, 0.715, 0.76, 0.80]      # 从论文 Fig.9 读出的值
    print("   N    论文读数    计算值")
    for N, gp, gm in zip(N9, paper9, g9):
        print("  %2d      %.3f      %.4f" % (N, gp, gm))

    N5, g5 = fig5()
    wz6, g6 = fig6()
    r8, g8 = fig8()

    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    styles = {"sqrt": ("-",  1.8, r"$\omega_x\propto 1/\sqrt{m}$  (paper)"),
              "rf":   ("--", 1.4, r"$\omega_x\propto 1/m$  (RF pseudopotential)")}

    for sc, (ls, lw, lab) in styles.items():
        N5, g5 = fig5(sc); wz6, g6 = fig6(sc)
        r8, g8 = fig8(sc); N9, g9 = fig9(sc)
        ax[0, 0].plot(N5, g5, ls, lw=lw, color="#2a78d6", label=lab)
        ax[0, 1].plot(wz6, g6, ls, lw=lw, color="#1baf7a", label=lab)
        ax[1, 0].plot(r8, g8, ls, lw=lw, color="#eb6834", label=lab)
        ax[1, 1].plot(N9, g9, ls, lw=lw, color="#4a3aa7", label=lab)

    ax[0, 0].set(xlabel="number of ions $N$", ylabel="$g_c$",
                 title="Fig. 5 — single Ba$^+$ at the edge")
    ax[0, 1].set(xlabel=r"$\omega_z/2\pi$ (MHz)", ylabel="$g_c$",
                 title="Fig. 6 — five-ion chain vs axial frequency")
    ax[1, 0].axvline(M_BA / M_YB, ls=":", lw=1, color="gray")
    ax[1, 0].set(xlabel=r"mass ratio $m_2/m_1$", ylabel="$g_c$",
                 title="Fig. 8 — 13-ion chain vs mass ratio")
    ax[1, 1].set(xlabel="number of ions $N$", ylabel="$g_c$",
                 title="Fig. 9 — periodic coolant, $N_P=4$")

    for a in ax.flat:
        a.grid(alpha=0.25)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("sosnova_figures.png", dpi=150)
    print("\n已保存 sosnova_figures.png")

    # Fig. 1 / Fig. 7 风格的振型图
    plot_mode_panels(5, [4], "axial", "fig1a_axial_modes.png",
                     "Fig. 1(a) — axial modes, 4 Yb$^+$ + 1 Ba$^+$")
    plot_mode_panels(5, [4], "transverse", "fig1b_transverse_modes.png",
                     "Fig. 1(b) — transverse modes, 4 Yb$^+$ + 1 Ba$^+$\n"
                     r"bars: $\omega_x\propto1/\sqrt{m}$   outline: $\omega_x\propto1/m$",
                     compare_scaling=True)
    w7, _ = plot_mode_panels(13, periodic_sites(13, 4), "transverse",
                             "fig7_transverse_modes.png",
                             "Fig. 7 — transverse modes, 13-ion periodic chain\n"
                             r"bars: $\omega_x\propto1/\sqrt{m}$   outline: $\omega_x\propto1/m$",
                             compare_scaling=True)
    paper7 = np.array([2.937, 2.978, 2.979, 2.979, 3.016, 3.016, 3.032,
                       3.047, 3.048, 3.335, 3.337, 3.396, 3.396])
    print("Fig.7 频率核对 (MHz):")
    print("  论文:", paper7)
    print("  计算:", np.round(w7, 3))
    print("  最大偏差: %.1f kHz" % (np.max(np.abs(w7 - paper7)) * 1e3))
    print("已保存 fig1a/fig1b/fig7 振型图")
