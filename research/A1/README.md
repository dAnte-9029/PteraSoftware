# A1　主翼几何、机构与柔性有限元

[离线示例](demo/wing.html) · [示例配置](example.json) · [结果表](demo/results.csv) · [独立检查](demo/check.json) · [资料权限](../../DATA_INDEX.md)

**本轮结论**　已建立可计算的运动边界和分层结构原型。历史装配可由曲柄销、连杆眼和翼架孔轴独立闭合。实际装配与旧 CAD 的杆件布局、安装关系和相位约定有差异。按现有质量预算不能同时复现历史称重和一阶矩。面内平衡后仍有压应力，简单保留压应力造成不稳定。规定机构全幅驱动使线性预测超出小变形范围。现阶段可以检查结构、相位、静载和低阶模态，尚不具备实机动态预测精度。

仓库公开。此处所有数值表和页面只对应独立合成样翼。实机报告、参数字典、安装角冲突、实际质量对照、节点状态和可视化保存在服务器。未修改或运行 A0 和原生气动求解器。

## 复现

Linux、CPython 3.11.7，在仓库根目录执行。数值库限定单线程，默认六进程。首次浏览器测试另需 Playwright 的 Chromium 和系统运行库。建议每个配置用新的输出目录。缓存命中会跳过结构求解，页面、检查和小型探针会更新。

```bash
python3.11 -m venv .venv-fsi
source .venv-fsi/bin/activate
cd research/A1
python -m pip install -r requirements.txt
python -m pip check
python -m playwright install chromium --only-shell
BROWSER=1 bash replicate.sh example.json /tmp/fsi-demo
# 可选并行吞吐测试，16 个相近但不同的工况一组
source env.sh
python run.py example.json /tmp/fsi-demo bench
```

不测浏览器可省去浏览器安装和 BROWSER。缓存按配置、网格、模型层、阶数、源文件与数值依赖计算指纹，逐例原子替换。瞬态按来源和程序修改时间更新，搬迁输出时使用新目录。可用 WORKERS 调整主体进程池。下载 wing.html 原文件，用现代浏览器离线打开。Linux 无网 Chromium 已验证基本操作，未在 Windows 实测。

## 数据与坐标

* SI，参考面坐标依次向外、向后、向下。edge 为后缘折点，末点在梁尖。ribs 为每根肋的起止展坐标。rear 为两固定点间距，brace 是斜撑总长，section 是主梁、斜撑、肋的外内径。全长和拓扑由 wing.mesh 检查。Triangle 先求约束交点再分段加密。膜外边为自然边界。杆件中心线与膜共面，未建偏心胶层。渲染使用最小线宽。
* 机体 FRD。root 为铰轴半间距，gap 为梁起点向外偏移，pin 为曲柄销离中线距离，radius 为曲柄半径。ratio 是每曲柄转对应编码器转数，counts 为每编码器转计数。仅使用有效的最新 Hall 零计数。offset 为机械相位修正，incidence 为弦线相对轴的安装角，均为 rad。示例相位零取中位开始上扑。该约定迁移到其他装配时必须重新确认。
* 设 q 加上 offset 后为 θ，k=radius/(root−pin)，u=k sin θ。投影空间连杆得 β=atan(u)，正值抬翼。对 θ 的导数为 u′/(1+u²)，二阶为 −u/(1+u²)−2u(u′)²/(1+u²)²。链式法则支持变速。右侧绕前向轴转 −β，左侧相反。sample.py 检查曲柄到铰点距离和反转回翼架后的共面性，driver.npz 输出双侧根点与姿态。运动由机构约束决定。
* wing.motion 输入材料坐标、曲柄角及导数、相对速度和加速度，可带机身旋转矩阵、位置、速度、加速度、角速度及角加速度（后五项为世界分量）。返回位置、速度、加速度、右手旋转矩阵、角速度与角加速度。左侧材料图为反射，返回旋转矩阵的第一轴已反向，应用到左侧材料坐标须先取反展分量。静止机身时原点在两铰点中间。转到 Ptera 前还要按具体求解器检查轴向、参考点和表观速度符号。

## 结构方法与边界

S0 刚性。S1 空间圆梁在平面基态分解为面内轴拉弯曲与面外弯扭，每节点共六自由度。Euler–Bernoulli 截面面积 π(D²−d²)/4，I=π(D⁴−d⁴)/64，J=2I。E、G 独立给定 Pa，rho 为成品密度。接头共节点，默认刚接。可选 spring 为标量或按 joints 顺序的正值数组，单位 N m/rad。连续次杆相对主杆的转角通过无质量弹簧静力凝聚。两根均固支于共同随动框架。

S2 按杆长、交点、根座增加 tape (kg/m)、joint 和 mount (kg)，布 cloth (kg/m²) 从三角形集总至最近杆节点。S3 布质量直接分到膜节点，杆上共享平移。前缘相邻的自由膜点按竖移和扭角消元近似完全粘接，宽度依赖网格，无法表达局部剥离。面内工程应变顺序为展、弦、剪切。C 为三项独立面刚度 (N/m)，暂忽略泊松耦合。预张力 T (N/m) 沿两轴相等。先求面内 K u=−∫BᵀN₀，再将梁轴力和膜主应力合力加入面外几何刚度。膜项为 ∫∇Nᵀσ∇N。仅面外切线将主应力合力限制在 floor 以上。该正则化不保证原应力平衡，也没有求起皱形貌。raw 保留受压对照，负号频率是负特征值标记。结果表隐藏失稳例的挠度和频率。移位反演只检查零点附近的特征值，不能证明全谱稳定。

面外计算使用平移集总质量与近似截面转动质量，整体惯量表按平移点质量计算。静载为沿局部负法向 1 g 的质量比例力。模态只含面外振型。动态按质量归一模态、zeta 阻尼比和步中刚体法向惯性力推进，分段常力用矩阵指数。初态相对位移速度零，输出六拍。缺少旋转刚化、变形反馈和几何非线性。数值步长稳定不能证明大位移可信。HTML 振型以 10 mm 峰值归一，倍率作用于法向位移。播放仅为观测振型。

## 独立合成例结果

|层级，20 mm|质量 g|峰值 mm|前三阶 Hz|
|---|---:|---:|---|
|S1|11.265|1.210|18.28 / 52.01 / 94.90|
|S2|22.408|1.950|14.68 / 33.36 / 60.44|
|S3|22.408|2.645|14.40 / 19.47 / 20.76|

10 mm S3 首阶 14.39 Hz，第二阶 21.02 Hz。20 mm 下约 9.2% 面积出现主压应力。示例也说明只看首阶不足以宣称收敛。verify.py 检验空心与实心悬臂的 FL³/(3EI)、ML/(GJ)、根部弯矩和扭矩，简支单位方膜按解析 f=√2/2 对比，8→64 格相对误差从 −0.641% 到 −0.010%。另检查周期、反射、刚体应变、外部运动差分、接头刚度极限、独立质量与静力平衡、模态 MAC 和异网格虚功。切线不平衡单独记录，不能用平衡公式重新定义为零。

## 工具验证

已用 Kratos 10.4.4 运行官方 [梁测试](https://github.com/KratosMultiphysics/Kratos/blob/master/applications/StructuralMechanicsApplication/tests/test_patch_test_cr_beam.py) 与 [膜测试](https://github.com/KratosMultiphysics/Kratos/blob/master/applications/StructuralMechanicsApplication/tests/test_patch_test_membrane.py)。初次 22 项通过，缺少本构应用跳过褶皱，安装后该项单独通过。覆盖空间梁弯成圆、静力和显隐式动态。服务器保留当日 master 源文件哈希，不能保证后续 master 不变。在含这两份脚本的目录用单线程环境运行 `python -m unittest -v test_patch_test_cr_beam test_patch_test_membrane`。

[共旋梁实现](https://github.com/KratosMultiphysics/Kratos/blob/master/applications/StructuralMechanicsApplication/custom_elements/beam_elements/cr_beam_element_3D2N.cpp) 由 E/(2(1+ν)) 求 G，此路径直接输入独立剪切模量有局限。[膜实现](https://github.com/KratosMultiphysics/Kratos/blob/master/applications/StructuralMechanicsApplication/custom_elements/membrane_elements/membrane_element.cpp) 处理初应力方向。probe.py 在安装版本上实际构造空心和实心梁，弯扭柔度比为 1。正交异性预应力膜切线沿两轴不同，共节点规定位移后梁膜均有恢复力，速度和点载荷可读写。这是局部矩阵试验，尚未验证整翼 Kratos 随动边界与重启。Gmsh 只验证了一维网格。整翼用 NumPy/SciPy 和 Triangle，便于独立指定 EI、GJ 和审计应力处理。

## 流固接口

```python
H, quad, P = panels(config, data, side=1)
vertices, velocity = H @ positions, H @ velocities
corners = vertices[quad]
force_nodes = P.T @ panel_forces
force, moment = reaction(positions, data["m"], acceleration, force_nodes, reference)
```

interface.panels 在参考材料三角形上求重心权重，翼面顶点按固定 H 更新。示例 P 是四分之一弦中点插值。合力、关于任意点的合矩和虚功一致依赖载荷位置也使用 P。其他作用点须换权重，纯力偶需另传。reaction 返回翼对共同驱动架的合力和矩，外力应含所需重力，未计截面自旋和传动件。Stepper.step 接收每个节点的法向净力，输出相对位移与速度列，save/reset 供子迭代回滚。独立示例随机传递残差低于 1e−13 SI。尚未实现 Ptera 原生分步适配、尾迹回滚或双向耦合。A2 先解决质量、非线性、预应力与惯性反作用。
