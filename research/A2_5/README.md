# A2.5 | 规定翼面运动的单向输入检查

基线为 13607aa4。此处只有通用算子与合成测试。实物派生运动、适用段、网格和诊断位于私有归档。没有更改 Ptera 或 A2 求解器。

## 复核

从仓库根目录使用 A2 构建环境与 A0 原生 Ptera 环境，Eigen 目录可通过 EIGEN 设置。回放文件另行提供。

```bash
source .venv-fsi/bin/activate
source research/A1/env.sh
(cd research/A2_5 && bash build.sh && python test_geometry.py)
PYTHONPATH=. .venv-a0/bin/python research/A2_5/synthetic.py
python research/A2_5/read.py "$PACK"
PYTHONPATH=. .venv-a0/bin/python research/A2_5/native.py "$PACK"
```

* contact.cpp 对固定三角形建立层次包围盒，动态面按第一轴扫掠，以分离轴测试非共节点的面或线段。杆用重复末点的线段。输入必须有限，单位米。按固定对角线拆四边形，共节点对另查法向，不证明连续碰撞安全。关于同一平面的精确镜像，若连通曲面全在正侧，最近距离等于最小横距的两倍，穿过平面时距离为零。该简化不适用于非对称运动。
* geometry.py 用面元中心向量与各角雅可比比较，另查空间邻片和相邻步。局部参考随面元转动。vortex 检查按前后对应材料行构造涡段，排除自身环及重复边。extend_corner 是可选固定仿射延拓，允许负权重。应独立评估它引入的局部误差。
* read.py 的 frame 返回 G 系顶点、速度、按 Fr/Fl/Bl/Br 排列的下标及五个作用点。G 轴向后、右、上。数组按弦行再展列展开，镜像侧颠倒展列。只应用一次位姿。调用端需要逐时刻新建 Panel 并刷新几何缓存、边界标志、编号、上一步速度和尾迹历史。默认 Wing 截面重建不能无损表示任意弯度。
* native.py 用真实 Panel、原生 _initialize_panel_vortices_at 和 _calculate_loads_joukowski。规定环量、流速、无尾迹，读取方法返回时的分项并对照 hook。测试对象是几何和载荷算子。CPython trace 只供离线检查。通过原生几何对速度和虚位移直接求值，并另作中心差分。力分项顺序固定为右、前、左、后、非定常。前三维力矩关于同一指定点计算一次。
* transfer.py 给出作用点 P=A X+B Xold+G Δt U。最后一行后涡点为当前尾缘加四分之一步相对位移，首步省略位置差。其余后涡点使用下一行前涡点。两层伴随为 AᵀF、BᵀF，来流端为 GᵀF。合矩包含 Δt U 叉乘来流端力。instantaneous 将历史力移到当前并保留力偶。work 对任意参考角速度补偿历史与来流相对输运功，代数上等于逐点内积。不能把历史力直接作为当前结构力或忽略输运项。冻结历史和风时，单步对当前节点的偏导仅为 A。没有定义双向耦合的时间离散。
* read.py 的 valid 是所选参考面的使用范围。flags 中原膜、原网格和所选网格相互独立。冷启动首层历史为空，Ptera 默认首步运动诱导速度为零，此后取几何后差分的相反数。不能再叠加一份输入速度。上一步几何不提供环量或尾迹。
