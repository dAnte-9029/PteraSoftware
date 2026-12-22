# A2 · 有限转动骨架与受压松弛膜

**可用范围**　无气动结构诊断、给定机构边界和任意外力下的单步推进、网格映射与反作用检查。两个构型和后根圆柱副已经实现。局部自由角可折叠，峰值膜张力对离散敏感，质量边界和成品性能仍不闭合。现阶段不宜直接使用全翼面计算可信的绝对载荷。未运行双向 UVLM 或整机。

[模型理论](THEORY.md) · [独立合成检查](demo/check.txt) · [示例结果](demo/results.csv) · [数据边界](../../DATA_INDEX.md)

## 环境与复现

Ubuntu 22.04，CPython 3.11.7，g++ 11.4，Eigen 3.4 头文件，OpenMP。保持 A1 源码可见，复用其几何插值、截面与机构函数。进入仓库根目录。用独立环境执行，已有环境可跳过创建。

```bash
python3.11 -m venv .venv-fsi
source .venv-fsi/bin/activate
cd research/A2
python -m pip install -r requirements.txt
python -m pip check
source ../A1/env.sh
# 设置 EIGEN 为包含 Eigen/Core 的目录，默认 /usr/include/eigen3
bash build.sh
bash demo.sh /tmp/frame-demo
python audit.py /tmp/frame-demo
# 可选离线浏览器复核
python -m playwright install chromium --only-shell
python browser.py /tmp/frame-demo
```

build.sh 将 frame2 编译到当前虚拟环境。若在 A1 已锁定环境中使用，构建依赖也可通过 pip install --target "$VIRTUAL_ENV/a2build" pybind11==3.1.0 安装。变更 C++ 必须重新构建。示例沿用 A1 合成轮廓，四肋和五肋教程分别求解 10 个时段。单文件 wing.html 直接离线查看。示例两翼的参与量最大模态为 13.06、13.04 Hz，末段翼尖相对峰值 33.87、33.93 mm。这两个数字只用于工程回归。

## 计算与输出

* example.py 写出独立示例。私有配置与实机结果在仓库外。所有求解器输入为 SI。layout.py 从 A1 约束网格扩展到可变肋数，包含每一处杆件相交，保留沿杆连续性。mass.py 给出按组件分账的质量与 FRD 张量。
* check.py、validate.py 检验梯度、切线、弯扭轴向柔度、任意刚体运动、松弛、自由振动、外载传递和回滚。audit.py 另以纯端矩圆弧检查有限转动，并从第九个文件重放第十个文件首步。所有正式算例均通过。bench.py 比较进程池与 OpenMP 吞吐。
* run.py 使用每个工况独立目录，mesh.npz 内含配置、网格、初始平衡、模态和指纹，编号文件是完整时段和末状态。中途失败保留最后接受状态，续算以完整时段为界。配置、环境和源文件哈希变更后请换目录。对不同编译环境、A1 基线或后处理版本也用新目录。无膜对照只读杆件节点，不能用空闲膜节点绘图。
* suite.sh 运行附加质量、结构主组和边界及材料对照。follow.py 在原主组断点上延长及补足网格对照，另需 W5thick.json 候选。shellcases.py 为曲率正则化试算。amplitude.py 为小输入对照，单独输出 small.csv。三者服务于特定矩阵，demo.sh 可完全独立使用。
* analysis.py OUTPUT [时段数] 按整段生成 history、details 和 results。compare.py 比较同相位的最后一个完整时段，diagnose.py 针对延长的主算例输出逐拍表。surface.py 检查参考材料三角形、离散气动四边形面积及相邻法向。view.py OUTPUT '目录模式' 嵌入匹配算例的最后一个文件，模式只选同一网格档及同一参数版本的带膜工况。全幅未收敛的局部量仅供诊断。Linux Chromium 161 无网验证，未实测 Windows。
* 已实现 port.Port 和 model.Wing。输入每步同一坐标基下的节点力或六维力矩、刚体位姿和主动角。仅接受相同 dt 的连续推进。初始化静止，先 equilibrate，再在时间步前 save，拒绝试步时 restore。调用方负责机体位姿、载荷时间层、几何有效性和重力。需按实际受力点更新映射。没有原生 Ptera 尾迹和环量的状态管理。

## 主要判断

历史五肋实物和 CAD 有相符的几何特征，不能认定截面与附件完全相同。四肋无质量实测约束。固定杆留在机身，移动件分开计量。被动后根相对前根出现明显转角，重新固支改变变形和扭矩。近共振时线性外推大幅高估部分响应，有限转动预测依然很大。张力场消除了 A1 的人为正张力底值，局部松弛产生接近零的软模态。额外曲率项也没有在所有频率恢复局部有效性。后续先冻结称重、根部偏置和可接受的翼面几何，再决定耦合范围。
