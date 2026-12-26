# 双翼单步接口

这是规定基座上的离线研究接口。使用同一父版的 A2 梁膜求解器、A2_5 映射、T02 的联合格点与载荷传递、T03 的分块核及 T06 的探针。这里不分发算例。使用独立的结构虚拟环境，先按父版构建 frame2、contact 并安装 NumPy、SciPy、Numba、trimesh 等依赖。从本目录运行合成检查。

```bash
bash test.sh
```

需要全历史输运时，另在本目录编译并加载批量核。以下入口供已有合法输入的调用者使用。所有缓存和输出留在忽略目录。

```bash
source ../UVLM_S02_T04/env.sh
export PYTHONPATH="$PWD/../UVLM_S02_T06:$PWD/../UVLM_S02_T04:$PYTHONPATH"
export WAKE_THREADS=1 NUMBA_NUM_THREADS=1
g++ -O3 -march=native -fopenmp -ffp-contract=off -fno-math-errno -fno-trapping-math -shared -fPIC ../UVLM_S02_T03/tiled.cpp -o private/tiled.so
```

```python
from tiles import install
from stepper import Stepper, shift

def advance_once(port, bodies, wing, restart, stations, sample, arm):
    install()
    solver = Stepper(port, bodies, wing, restart, stations)
    output = solver.step(sample)
    at_point = shift(output["wing"]["aero"], arm)
    return output, at_point, solver.snapshot()
```

## 时钟与边界

使用 SI、弧度。G 后右上，原点 O 固连基座。行向量由 G 到惯性系右乘 R 的转置。Input.time 为下一层秒数，步长固定为 port.c.dt。origin、velocity、acceleration 是 O 在惯性系的位置、速度与加速度。omega、alpha 是基座角速度与角加速度在 G 的分量。wind 为惯性系均匀空气速度，gravity 为惯性系重力加速度，关闭时传零向量。density 为正。phase、drive 依次给右、左机构展开相位和前根实际角，采用各自局部正向。由调用方保证驱动、相位、位姿及导数一致。检查只拦截明显不连续、非有限值、时钟和旋转错误，不能替代输入资格审查。

初始化需要 coupling.Port、screening.bodies 返回值、同拓扑 Wing 模板和一份已验收的加载状态。状态为带 input、wings、history 的属性对象。input 是当前层，wings 是两份 Wing.save() 字典。history 的 surface、points、gamma 遵循 fluid.lattice 和 Flow 形状。grid 按侧、由新到旧的线、展站、惯性坐标排列。release 按由旧到新、侧、展格排列，含当前尾缘环量，行数等于线数且至少三行。两翼共享材料与参考拓扑，状态和载荷独立。旧涡仅按物理风输运。stations 是 G 中逐行给出的点，可包含多组偏转位置。表面运动由位置差分进入边界条件，结构用两阶后向差分及旋转系惯性项。未提供冷启动、可变步长、机身积分或气动反向干扰。

step 成功后一次发布新状态。snapshot() 返回深复制，restore(snapshot) 用同配置恢复。调用方需验证归档完整性。输入、几何、数值或迭代失败抛出异常，保留已接受层。可选 shape(side, input) 返回该时刻自有的可写节点位置、转阵和后根角。可再传 basis(side, input) 以自由分量为行提供投影方向。投影仅解子空间残差。两种受限形式均须另审施加的分布约束。

## 载荷和功

wing 下首维按右、左。六分量先力后矩，均在 G 表达且已移到 O。aero、gravity、inertia、constraint 分别为外气动、重量、质量乘惯性加速度的广义合量、自由分量所需的附加外约束。roots 含每侧前后两处对基座的反作用。balance 等于气动加重量加附加约束减根反作用减惯性合量。shift 的 arm 从 O 指向目标点。机身独立方程取根反作用。整机用外力与含运动翼的动量，momentum 的角动量绕 O，移动原点求导时需计原点输运。翼质量仅计入一次。

drivePower、basePower、airPower、weightPower 和 constraintPower 均取输入机翼为正。气动功按材料节点绝对速度计算。kinetic 与 U 为焦耳，loss 为单步耗散焦耳。x、r、vel、acc 用结构局部坐标。检查 residual、normal、freePeak、clear、short、iterations 和 constrained。valid 只表示单步通过数值保护。induced 是各站主翼诱速在 G 的三分量。尾面相对空气速度取 (wind−velocity) 旋回 G 后加 induced，减 omega 叉位置和关节速度。panels.pose 更新位置和速度，forces 使用单位气动弦向、展向、实际面积、局部系数与去展向速度。几何角与有效入射约定由调用者分别设置。

active.py 仅用于对称规定运动的独立局部自由尾迹试验。convect 接受包含当前附着线的网格与已脱落强度，返回被输运的旧线。调用者追加新附着线和上层尾缘强度，计算全历史配点诱速并用 circulation 重求束缚环量。求诱速回调必须显式处理自身端点的零贡献，不能直接用未处理零分母的批量核。子步保持束缚源固定。活动区以外只随风移动，近区自诱导的源龄截断与全历史配点求值分开。
