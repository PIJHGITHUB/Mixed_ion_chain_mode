# Mixed-ion chain motional modes

本项目复现 K. Sosnova、A. Carter 与 C. Monroe 在 *Physical Review A* **103**, 012610 (2021) 中混合离子链的简正模与耦合度结果，重点覆盖论文 Fig. 1、5、6、7、8 和 9。

论文：*Character of motional modes for entanglement and sympathetic cooling of mixed-species trapped-ion chains*  
DOI：[10.1103/PhysRevA.103.012610](https://doi.org/10.1103/PhysRevA.103.012610)

## 快速开始

建议使用 Python 3.10 或更高版本，并安装：

```bash
python3 -m pip install numpy scipy matplotlib
```

进入项目目录后运行脚本：

```bash
cd ~/Downloads/Mixed_ion_chain_mode
python3 reproduce_sosnova.py
```

必须先进入一个可写目录。脚本目前使用相对文件名保存图片，因此图片会写入运行命令时的当前目录，而不一定是脚本所在目录；若当前目录只读，`savefig` 会报 `OSError: [Errno 30] Read-only file system`。

## 生成结果

运行 `reproduce_sosnova.py` 会生成或覆盖：

| 文件 | 内容 |
| --- | --- |
| `sosnova_figures.png` | Fig. 5、6、8、9 的 2×2 汇总图，同时比较两种横向质量标度 |
| `fig1a_axial_modes.png` | 五离子链的轴向模，复现 Fig. 1(a) |
| `fig1b_transverse_modes.png` | 五离子链的横向模，复现 Fig. 1(b) |
| `fig7_transverse_modes.png` | 13 离子周期链的横向模，复现 Fig. 7 |

仓库中的 `fig9_comparison.png` 是论文 Fig. 9 读数与不同计算口径的诊断对比图，不由当前主脚本重新生成。

## 计算流程

脚本采用无量纲形式完成以下步骤：

1. 用带阻尼 Newton 法求轴向平衡位置，使 `dU/dz_i = 0`。
2. 在平衡位置构造轴向或横向 Hessian。
3. 将广义本征问题质量加权为对称标准本征问题：

   ```text
   V b = lambda M b
   V_tilde = M^(-1/2) V M^(-1/2)
   omega_m = sqrt(lambda_m)
   ```

4. 根据论文 Eq. (12)/(13) 计算不同离子种类之间的 degree of coupling `g_c`。
5. 绘制简正模、频谱和参数扫描结果。

长度单位取

```text
l = (e^2 / (4 pi epsilon_0 k_z))^(1/3)
```

频率以 Yb 轴向频率为基准，因此横向模式主要由 `(omega_x / omega_z)^2` 控制。

## 核心公式

### 1. 平衡位置与 Hessian

离子链总势能由外部谐振势和 Coulomb 排斥组成：

$$
U=\sum_i \Phi(\mathbf r_i,m_i)
+\sum_{i<j}\frac{e^2}{4\pi\epsilon_0|\mathbf r_i-\mathbf r_j|}.
$$

轴向平衡位置由

$$
\left.\frac{\partial U}{\partial z_i}\right|_{\mathbf r=\mathbf r^{(0)}}=0
$$

确定。脚本使用无量纲轴向坐标 $u_i$。在此坐标下，轴向 Hessian 为

$$
A_{ii}=1+2\sum_{j\ne i}\frac{1}{|u_i-u_j|^3},\qquad
A_{ij}=-\frac{2}{|u_i-u_j|^3},
$$

横向 Hessian 为

$$
T_{ii}=K_i-\sum_{j\ne i}\frac{1}{|u_i-u_j|^3},\qquad
T_{ij}=+\frac{1}{|u_i-u_j|^3},
$$

其中

$$
K_i=\frac{k_{x,i}}{k_z}\sim
\left(\frac{\omega_x}{\omega_z}\right)^2.
$$

横向 Coulomb 项的符号与轴向相反，因为离子发生横向相对位移时，离子间距离增大，Coulomb 能量降低；因此 Coulomb 相互作用会降低横向模式频率。

### 2. 质量加权简正模

设 $M=\operatorname{diag}(m_1,\ldots,m_N)$，$V$ 为相应方向的 Hessian。广义本征问题

$$
V\mathbf a_m=\omega_m^2M\mathbf a_m
$$

可转换为对称本征问题

$$
D\mathbf b_m=\omega_m^2\mathbf b_m,\qquad
D=M^{-1/2}VM^{-1/2}.
$$

`transverse_modes` 和 `axial_modes` 返回的 `b[i, m]` 就是质量加权本征矢 $b_{im}$，满足

$$
\sum_i b_{im}b_{in}=\delta_{mn}.
$$

论文 Eq. (5) 中离子 $i$ 的量子位移为

$$
\hat q_i=\sum_m b_{im}
\sqrt{\frac{\hbar}{2m_i\omega_m}}
(\hat a_m+\hat a_m^\dagger).
$$

因此 $b_{im}^2$ 更接近模式能量的质量加权份额；若要比较几何意义上的真实位移振幅，需要除以 $\sqrt{m_i}$。脚本对 Fig. 6/9 使用的逐模归一化位移本征矢为

$$
d_{im}=
\frac{b_{im}/\sqrt{\mu_i}}
{\sqrt{\sum_j b_{jm}^2/\mu_j}},
\qquad \mu_i=\frac{m_i}{M_{\rm Yb}}.
$$

### 3. 模式参与度与耦合度

对第 $m$ 个模式，冷却离子或第二种离子的总参与度定义为

$$
P_m^{(2)}=\sum_{i\in\text{species 2}}c_{im}^2,
$$

其中 $c_{im}$ 根据具体图取质量加权本征矢 $b_{im}$ 或真实位移本征矢 $d_{im}$。设链中有 $N_1$ 个第一种离子、$N_2$ 个第二种离子，$N=N_1+N_2$，则论文 Eq. (12) 的 degree of coupling 为

$$
g_c=\frac{N}{N_1N_2}
\sum_{m\in\mathcal S}P_m^{(2)}.
$$

脚本中 $\mathcal S$ 是按频率升序排列的前 $N_1$ 个模式。若只有一个位于链端的 Ba 离子，即 $N_2=1$，则 Eq. (13) 化为

$$
g_c=\frac{N}{N-1}\sum_{m=1}^{N-1}c_{Nm}^2.
$$

Fig. 8 还使用等质量链作为基准：

$$
g_c^{(\mathrm{norm})}(r)=
\frac{g_c^{(\mathrm{raw})}(m_2/m_1=r)}
{g_c^{(\mathrm{raw})}(m_2/m_1=1)}.
$$

### 4. 位移涨落与冷却含义

论文 Eq. (14) 给出离子 $i$ 的均方位移：

$$
\langle q_i^2\rangle=
\sum_m\frac{\hbar}{2m_i\omega_m}b_{im}^2
\left(\bar n_m+\frac12\right).
$$

如果某一模式在冷却离子上的 $b_{im}^2$ 很小，激光冷却该离子就很难移除该模式中的声子。因此，图中的低 $g_c$ 不只是“振幅看起来不同”，也意味着横向模式的 sympathetic cooling 效率较低。

## 各图片的公式解释

### Fig. 1(a)：五离子链的轴向模式

![Fig. 1(a) axial modes](fig1a_axial_modes.png)

- 每个小面板对应一个轴向模式 $m$；标题中的数值为 $\omega_m/2\pi$。
- 横轴是离子位置 $i$，柱高是质量加权本征矢分量 $b_{im}$；正负号表示该模式中离子的相对运动方向。
- 轴向 Hessian 的非对角元为负，因此低阶模式通常表现为较多离子同向运动，高阶模式包含更多相邻反相运动。
- Yb 与 Ba 的质量差约为 19%，但轴向 Coulomb 耦合较强，因此五个轴向模式中两种离子仍有明显共同参与。

### Fig. 1(b)：五离子链的横向模式

![Fig. 1(b) transverse modes](fig1b_transverse_modes.png)

- 柱高仍为 $b_{im}$，但矩阵换成横向 Hessian $T$。
- 实心柱采用论文对应的 `sqrt` 标度；黑色阶梯采用 `rf` 标度。
- 在 `sqrt` 标度下，Ba 的单离子横向频率约为

  $$
  \omega_{x,\rm Ba}\approx
  \omega_{x,\rm Yb}\sqrt{\frac{M_{\rm Yb}}{M_{\rm Ba}}},
  $$

  因而最高频模式几乎局域在链端 Ba 上，其余四个模式主要由 Yb 参与。
- 最高模式与其余频带约有 $340\ \mathrm{kHz}$ 的间隙。这个局域化正是横向混合种类量子门和 sympathetic cooling 困难的根源。

### Fig. 5、6、8、9：耦合度扫描

![Degree-of-coupling scans](sosnova_figures.png)

#### Fig. 5：单个链端 Ba，扫描总离子数

这里 $N_2=1$，使用质量加权参与度：

$$
g_c(N)=\frac{N}{N-1}
\sum_{m=1}^{N-1}b_{Nm}^2.
$$

短链中 Ba 几乎只参与最高频局域模式，而求和恰好排除该模式，所以 $g_c$ 接近零。随着 $N$ 增大，横向频带变密、模式混合增强，Ba 在较低频模式中的参与度逐渐增加，因此曲线上升。

#### Fig. 6：五离子链，扫描轴向频率

此图固定 $N=5$，使用真实位移本征矢 $d_{im}$：

$$
g_c(\omega_z)=\frac54\sum_{m=1}^{4}d_{5m}^2.
$$

增大 $\omega_z$ 会减小相对横向约束参数

$$
K\sim\left(\frac{\omega_x}{\omega_z}\right)^2,
$$

使 Coulomb 项相对更强，从而增强 Ba 与 Yb 横向模式的混合。在弱混合区可粗略理解为

$$
g_c\propto\left(\frac{\omega_z}{\omega_x}\right)^4,
$$

所以 Fig. 6 呈明显向上弯曲的增长趋势。

#### Fig. 8：13 离子周期链，扫描质量比

周期为 $N_P=4$，冷却离子位于 $1,5,9,13$。横轴为 $r=m_2/m_1$，纵轴使用等质量链归一化后的质量加权耦合度：

$$
g_c^{(\mathrm{norm})}(r)=
\frac{g_c^{(\mathrm{raw})}(r)}{g_c^{(\mathrm{raw})}(1)}.
$$

当 $r=1$ 时两种离子动力学上完全相同，所以定义上 $g_c=1$。质量比稍微偏离 1 后，两类离子的横向裸频开始分离，高频模式迅速局域在较轻的冷却离子上，导致用于处理离子的低频模式中冷却离子参与度急剧下降。实际 Yb/Ba 质量比为

$$
\frac{M_{\rm Ba}}{M_{\rm Yb}}=\frac{138}{171}\approx0.807.
$$

#### Fig. 9：周期链，扫描总离子数

仍取 $N_P=4$，并只计算保持左右对称的

$$
N=5,9,13,\ldots,53.
$$

此时

$$
N_2=\frac{N-1}{4}+1,\qquad N_1=N-N_2,
$$

并使用未做纯链二次归一化的真实位移参与度：

$$
g_c(N)=\frac{N}{N_1N_2}
\sum_{m=1}^{N_1}\sum_{i\in\rm Ba}d_{im}^2.
$$

链变长后模式间距缩小，Yb 主导频带与 Ba 主导频带发生更多混合，因此 $g_c$ 随 $N$ 增大。图中的陡增区与长链频带交叠及模式重排有关，而不是 Newton 求解误差。

### Fig. 7：13 离子周期链的横向模式

![Fig. 7 transverse modes](fig7_transverse_modes.png)

- 周期构型为 Ba-Yb-Yb-Yb-Ba-…-Ba，即 Ba 位于 $i=1,5,9,13$。
- 每个小面板显示一个横向模式的 $b_{im}$ 和频率 $\omega_m/2\pi$。
- 前九个低频模式主要由九个 Yb 离子参与；最高四个模式主要由四个 Ba 离子参与。
- 两组模式之间约有 $290\ \mathrm{kHz}$ 的频带间隙。这说明在短周期链中，增加冷却离子数量并不会自动保证所有横向模式都能被有效冷却；关键仍是每个待冷却模式在 Ba 上的参与度。

### Fig. 9 诊断对比图

![Fig. 9 comparison](fig9_comparison.png)

该图用于比较论文读数与不同质量标度或参与度口径。最终与论文 Fig. 9 对齐的组合是：

```text
scaling = "sqrt"
vector_convention = "displacement"
normalize = False
```

绿色 `rf` 曲线明显偏低，是因为 $\omega_x\propto1/m$ 会使 Ba 与 Yb 的横向裸频分离得更远，从而进一步抑制两类离子之间的模式混合。

## 参数

默认使用：

```python
M_YB = 171.0
M_BA = 138.0
WX = 3.0637  # MHz
WZ = 0.1552  # MHz
```

论文正文给出的是取整后的 `3.06 MHz` 和 `0.16 MHz`。这里的 `WX`、`WZ` 由论文 Fig. 7 标注的 13 个模式频率反推，使计算频率与图中标注达到约 `0.2 kHz RMS` 的一致度。由于 `g_c` 对频率比非常敏感，直接使用 `0.16 MHz` 会带来可见差异。

### 横向质量标度

脚本支持两种 `scaling`：

- `sqrt`：`omega_x ∝ 1/sqrt(m)`，即不同离子的横向势阱曲率相同。这一选择与论文 Fig. 1(b) 和 Fig. 7 的频谱一致，是复现论文时的默认值。
- `rf`：`omega_x ∝ 1/m`，对应理想射频赝势的质量标度，用于展示不同模型假设造成的差异。

例如在五离子链中，`sqrt` 模型给出约 `3.403 MHz` 的最高横向模，并产生约 `340 kHz` 的隔离能隙；`rf` 模型会预测明显更高的 Ba 裸频，不能复现论文图示。

## Fig. 5、6、8、9 的参与度口径

论文正文使用同一个 `g_c` 定义，但没有说明不同图采用不同的本征矢或归一化口径。逐点对照公开曲线后，复现各图需要使用下表中的实际口径：

| 图 | 构型与扫描量 | 参与度本征矢 | 额外纯链归一化 |
| --- | --- | --- | --- |
| Fig. 5 | 单个 Ba 在链端，扫描离子数 `N` | `mass_weighted` | 无；单杂质时基准天然为 1 |
| Fig. 6 | 单个 Ba 在链端，扫描 `omega_z` | `displacement` | 是否执行结果等价 |
| Fig. 8 | 13 离子周期构型，扫描质量比 | `mass_weighted` | 有，使质量比为 1 时 `g_c = 1` |
| Fig. 9 | 周期构型，扫描离子数 `N` | `displacement` | 无 |

`transverse_modes` 返回质量加权且逐列正交归一的本征矢 `b`。真实位移口径按下式转换，并对每个模式重新做 Euclidean 归一化：

```python
b_displacement = b / np.sqrt((masses / M_YB)[:, None])
b_displacement /= np.linalg.norm(
    b_displacement, axis=0, keepdims=True
)
```

这一区分是根据论文图中数值反推得到的复现规则，不是论文明确声明的物理定义。全局只使用一种口径无法同时复现四张图，说明原论文不同图的生成程序可能存在未记录的约定差异。

模式求和仍按频率升序保留前 `N1` 个模式，即 `P[:N1]`。虽然论文正文使用了“参与度最低的模式”这一表述，但 Fig. 9 的实际数据与频率排序一致；在长链中改为按 `P` 排序会产生明显偏差。

## 数值检查

主程序会打印以下自检信息：

- Fig. 1(b) 的五个横向模式频率；
- 最高模与次高模之间的频率间隙；
- 模式矩阵的行、列正交性；
- Fig. 9 的论文读数与计算值；
- Fig. 7 的 13 个论文频率与计算频率，以及最大偏差。

采用当前图别口径后，Fig. 6 在 `omega_z/2pi = 0.30, 0.40, 0.50 MHz` 处分别得到约：

```text
0.004857, 0.014681, 0.034038
```

Fig. 9 相对从论文图中读取的数据，整体 RMSE 约为 `0.0022`；例如 `N = 53` 时计算值约为 `0.802`，论文图约为 `0.800`。

## 文件结构

```text
Mixed_ion_chain_mode/
├── reproduce_sosnova.py        # 主计算与绘图脚本
├── README.md                    # 项目说明
├── Sosnova 等 - 2021 - ...pdf   # 原论文
├── sosnova_figures.png          # Fig. 5/6/8/9 汇总图
├── fig1a_axial_modes.png        # Fig. 1(a)
├── fig1b_transverse_modes.png   # Fig. 1(b)
├── fig7_transverse_modes.png    # Fig. 7
└── fig9_comparison.png          # Fig. 9 诊断对比图
```

## 备注

- `scipy.optimize.fsolve` 目前只作为备用导入；平衡位置的默认求解器是脚本内实现的带阻尼 Newton 法。
- 对大离子数计算时，平衡位置会从较短链逐级构造初值并缓存，以提高收敛稳定性。
- 输出图会覆盖同名文件，运行前请自行保留需要的旧版本。
