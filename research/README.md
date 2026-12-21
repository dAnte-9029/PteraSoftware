# A0 复核入口

先读 [中文报告](A0.md)、[源码与方程](MODEL.md)、[研究计划](../RESEARCH_PLAN.md) 和 [决策记录](../DECISIONS.md)。在 GitHub 下载 [flight.html](results/flight.html) 原文件到 Windows，用现代浏览器本地打开，无需网络。页面采用原生 Canvas、正交投影和真实三维顶点，绘制线网，不做流体插帧或隐面消除。已在 Linux 无头 Chromium 验证播放、拖转、滚轮、复位与点曲线选相位，未实际测试 Windows。

## 安装与重跑

在本分支仓库根目录操作。基线提交 7c5c94148d9fb47a8032f48ba7e318da960fc7bc，Ubuntu 22.04.5，CPython 3.11.7，系统已有 libOSMesa.so、libGL、GNU time、taskset。全新复现实验建议另开干净工作区，脚本会重新生成 research/results 下的同名文件，包括本机计时。不要从未信任的版本执行，run.py 会编译并执行固定版本验证脚本中构建算例的部分。

```bash
python3.11 -m venv .venv-a0
source research/env.sh
python -m pip install -r research/lock.txt -e .
python -m pip check
python research/verify.py
# 全流程，包括官方脚本。检查本机可用核心，如有需要调整绑定。
bash research/replicate.sh
```

verify.py 仅读已有导出，检查独立重建、官方同网格复算、时序、谐波直接求和、误差平方分解、缓存邻点与惯量等。仅重算评分或绘图可依次运行 analyze.py、observation.py、figures.py。view.py 依赖 run.py F 生成的 .venv-a0/frames.json。锁文件是 pip freeze --exclude-editable 的环境快照，含起初安装但最终未用的 Plotly。绘图使用 Matplotlib。额外的页面测试工具未进入求解环境。

* 官方脚本通过 `bash research/official.sh` 在新临时目录运行。目录路径写到终端，详细日志在该目录的 log。可将同一目录作为参数继续，缓存只在副本更新。python -ui 的 -i 用于脚本正常结束后通过标准输入导出仍在内存的原始数组，未修改脚本和数值实现。环境使用 Agg、OSMesa、PyVista 离屏。official.sh 先探测 libOSMesa.so.8，若 Python 自带 C++ 库版本过低，仅在脚本进程中预加载本机系统库。sweep.time 记录历史渲染失败，official.time 对应最终成功运行。每次正常运行重新解析最终 solver。复算后用 `python research/cache_audit.py "$d"`（d 为临时目录），对照 97 个网格。若参考哈希恰与随仓缓存相同，将直接命中并显示相同指纹，不能称为独立重算。若欲强制冷算，仅在新临时副本中预先移走该 JSON。
* run.py P 和 F 分别建规定、自由尾迹矩阵。用上游导入、轮廓和傅里叶运动构建，替换参考网格常数，停止在 Movement 之前，显式设 Δt 和拍数，原生 run 不生成流线。static.py 的辅助分支重建静翼并可平移翼根。neighbors.py 复算通过判据处及邻点。sensitivity.py 只改变速度或翼尖内缩。ports.py 与 observation.py 完成测点模拟，另以 ports.py check 做时间与插值对照。drift.py 和 probes.py 区分尾迹形状、合力与固定点流速。structure.py 使用上游测试夹具。bench.py 在独立进程中量冷、热和并行。
* 复现脚本按本机核心编号绑定。官方 NUMBA_NUM_THREADS=8，内核最多 6 线程，CPU 0,2,4,6,8,10。主矩阵单线程，分别 12 与 14。补充工作进程用池宽 3，实际最多 2 个线程。BLAS、OMP 设 1。代码见 _aerodynamics_functions.py:62–124，单次核按每线程约一万次线段点评估及点数限流。多进程与线程测试详见 performance.csv。锁定依赖不会保证调度、JIT 时间或自由尾迹逐位一致。

## 文件和口径

|results 文件|读法|
|---|---|
|official.txt / official.time / official.csv / official_native.csv|最终进程摘要、秒和 KiB、官方 100 点对齐序列、原始末拍秒与升力。lift_validation.pdf 和 draw.webp 为运行产物。原版仍在 ../validation。|
|cache_compare.csv / tolerance.csv|匹配键后逐例比较六均值和随仓差异。空 independent_max_dFM 表示未额外导出该时序，有值为六个原始分量各自数值差的最大绝对值，仅用于回归。cache_s 是缓存记录的一次求解计时。tolerance 为差值除允许差值。|
|P 或 F 开头的单例 CSV|例 F3x6t40b2ja0，依次为尾迹、每侧弦×展、间隔/拍、总拍数、j/k/p 载荷算法、迎角度。末拍含两个端点，风轴 N 和关于 CG 的 N·m，末两列是左右翼尖按距中线绝对值还原的扑角，单位度。|
|metrics.csv / errors.csv / aligned.csv / differences.csv|100 相位，不重复末端。N 和度。A 为单边峰幅，phi 是余弦相位。upstream 与 cycle 分别为原投影与整拍投影。误差按模型减参考，d_ 为差，rmsape 和 dc_pct 为百分数。differences 的固定参照是扫描通过点，并非真值。|
|ports.csv / synthetic*.csv / sampling.csv / local_pressure.csv / operator.csv / sampling_check.csv|实验压力贡献，模拟测点的竖向面力密度及两种积分，各级网格结果，测点法向压力，观测误差及复核。测点顺序为蓝、橙、绿，各组前、中、后。|
|timingP.csv / timingF.csv / stencil.csv / performance.csv|init 为模块启动至编译完算例构造代码，build 包含运动、网格、problem 和 solver 构造，solve 为 run 墙钟，beat 为摊销。峰值为进程截至该例的 ru_maxrss，不能跨行相加。performance 的 wall_s 每批重复列示，jit_s 为编译事件耗时，已包含在建模或求解内。|
|static.csv / strip.csv / sensitivity.csv|静翼与参考点平移、质量检查、速度与几何扰动。|
|drift.csv / probes.csv|逐拍末镜像误差、全拍原生样本 RMS（去首保尾），以及第三拍末 GP1 探针，单位 m、m/s。station 从 CG 沿 +x 量，vz_center 取 y=0.1、z=0；rms_vz 是同站 18 点空间 RMS。|
|environment.txt / tests.txt|本机软件、CPU 与线程，原生集成测试结果。|

原始文件检查可运行 `git diff --exit-code 7c5c9414 -- pterasoftware validation tests`。仓库不含虚拟环境、运行缓存、巨型中间状态或私有飞行记录。
