# 连续规定运动的双翼回放与配对

依赖相邻 A3_1a 的滚动求解器、A2_5 的两层映射及同一解释器环境。只含通用工具。合成回归从仓根执行，无需输入包。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  python -B research/A3_1b/test_continuous.py
```

## 数据接口

调用方在本目录被忽略的 private/ 下提供 config.json。计算前须自行确认数据权限、摘要、输出位置与资源余量。使用 SI、G 后右上、固定原点。配置继承前阶段的刚翼 input、sha256、beats、frequency、ns、nc、period、flow、rho、nu，rigid 为既有参照目录，reference 为相应的参考尺度与核参数字典。packages 依次映射两个待比较的短标识到 [文件名, SHA256]，start 为长、短窗原步，end 为共用末步，vertices 为重建顶点的零基材料编号。路径相对仓根，标识须为安全目录名。workers 与 threads 控制进程数和每例 Numba 线程数，启动前令 NUMBA_NUM_THREADS 与 threads 一致并限制嵌套数值库为单线程。独立设置缓存目录。

输入包沿用 A2_5 的双翼格式。要求整拍连续原步、有效标记和无异常的选定面。曲柄零相位起算，首个四分之一拍向上。F、S 分别从空尾迹启动，短窗较长窗晚一拍。两窗均需要至少两拍，刚翼冷启动 R0 和首步运动对照 R1 分别需要六拍、四拍，主窗用四拍。运动按绝对步选取，保留展开相位。仅统计相位归档循环。旧验证器的索引周期传入整个数组长度，所有运动索引均在数组内。

## 运行及复核

在新的输出目录树下按需执行。已有求解文件时只做后三步，参数为 private/ 下的新子目录名。保留日志和所有完整逐步记录，不能凭预分配数组长度判定完成。沿用原生 Joukowski 局部变量捕获，需要 CPython。运行时不要使用 -O。

```sh
python -B research/A3_1b/continuous.py
python -B research/A3_1b/compare.py summary
python -B research/A3_1b/checks.py audit
python -B research/A3_1b/regions.py regions
```

* steps、components 与二进制历史沿用前阶段字段，source、sourceTime、q、beta 保存原步、秒和两种角度（弧度）。检查项、尾迹重建和正负功约定见前阶段说明。checks 另存关键帧、原步重叠核对、五项合计、释放线及独立扰动试验。
* waves 的键为算例或配对加物理量，首轴为拍，末轴含积分端点。beats 给左闭右开统计及端点梯形积分。第二、三四分之一拍为下扑，其余合并为上扑。intervals 线性插零，仅用于分段功。复系数用负指数、除以点数，rest 移除直流与前四阶。harmonics 的幅值为两倍系数模，低于尺度或波形扰动门槛时相位留空。
* adjacent 与 windows 按前阶段准则检查单组、连续两组，beat 为末拍。contrasts 区分均值与差波形 RMS。比较长短配对差、各自相邻差、远期参照、首步对照与速度定义，组内取大再相加。无对应对照的组填零，仅表示未计入。均值要求同号，波形要求与主窗倒数第二拍内积为正。ranks 另给两者各自 RMS 之差。controls 为各扰动的单独记录。敏感性倍数乘在变化合计上。该统计不提供收敛保证。
* regions 的逐帧数组轴为时刻、双翼展列最快的面元、右前左后及配点、推力与其余两力三矩和功率。map 按顶点接触、共顶点一圈、其余分三组，标出各作用点直接依赖及释放列。partition 与 span 分别按面元分区、镜像材料展列统计。absoluteTerms 先逐面元逐项取绝对值再求和与拍均，absoluteNet 先区内求和再取绝对值与拍均。配对先逐项相减。closure 逐帧对账。分区无法隔离环量重分布或证明物理精度。
