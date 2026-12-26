# UVLM · 纵向入射与双向反馈

本目录复用 T02 的结构与流体联立求解器、T03 的冷启动、连续检查点及同相判据。这里只发布通用实现和合成测试。实物输入、私有配置、历史和计算结果不在仓库中。

## 约定

右手 G 系向后、向右、向上。安装固定，正入射将来流从 +x 转向 +z。速度大小保持不变。单位来流为 u，升力方向为 l = (−sin α, 0, cos α)。T = −F·u，L = F·l。保留旧字段 thrust 表示 −Fx。力矩关于输入包给定的占位原点。本入口要求零参考点。各力与气动耗功是双翼量。rootPower 和结构账本是单翼量，rootPair 和 lossPair 是双翼输入和耗散率。采用 SI，输入角与谐波相位为度，机构状态角为弧度。

每例独立建立尾迹，分支前只写一次。A 回放连续结构记录，C 从相同边界推进反馈。入射进入近尾缘释放、尾迹输运、流体求解、映射和传功。使用原生四条涡段与非定常项。右端点统计，比较共同第二拍，后期只比较 C。功率不包含驱动电损。规定尾迹和薄面模型不能用于判定真实分离、配平或可用动力。

## 复现入口

在相同 ABI 的结构虚拟环境中从本目录运行，需已安装前序原生扩展。先检查 CPU 负载，限制线程。构建只用于新目录。合成测试使用已有的虚构示例。

```bash
source env.sh
bash build.sh
bash test.sh
```

正式数据需要独立访问授权。按精确清单检查输入后冻结 private/inputs.sha256，包含输入、依赖、配置和编译产物的 sha256sum 记录。沿用 T03 的 source、suffix、archive、feed、body、mount、main、branch、end，其中 archive 是原流体配置目录，main 从构型名映射到主模态序号。cases 将独立标签映射到 [构型名, 入射度数, CPU 编号列表]，不同并发任务的 CPU 集合分开。标签与构型名应为不同的简单文件名。POST 在配置上增加 zero，指向只读的 T03 结果目录。下列环境变量由已审核的本地配置提供，TAG 为新例，BASE 为对应构型，N 为经批准的反馈拍数，J 为分析进程数。不要重复运行已完成的实验。

```bash
sha256sum -c private/inputs.sha256
python incidence.py "$CFG" pre 2 "$TAG"
python incidence.py "$CFG" A 2 "$TAG"
python incidence.py "$CFG" C "$N" "$TAG"
python validate.py "$CFG" "$J" "$TAG$N"
python response.py "$POST" all "$J" "${TAG}A2" "${TAG}C$N" "${BASE}A2" "${BASE}C$N"
# 在全部基准及非零例完成后执行
python analysis.py "$POST"
```

标签可并列，response.py 每个参数的最后两位是分支与拍数。基准用其实际存档拍数。tables 仅处理逐拍统计、重复窗口、结构账本和验收，stations 需先有 tables 的 loads.npz。局部诊断排除束缚诱速，另加回束缚项检查无穿透。中弦附近每步采样，整网格每十步采样。risk.csv 的权重是单面元合力模，两个抽样集合不能相加。contributions.csv 按整拍归一，相位区或角度箱各自可回加，列号从根向尖递增。analysis.py 输出同历史差、局部斜率、对称分量、坐标投影差和相位展向图。

可选单点复核使用 refine.py。配置 TARGET 保留粗步配置于 coarse（含 fine 和 fineSuffix），外层 suffix 采用细步后缀，branch 和 end 加倍，cases 仅含目标标签，adapter 记录 refine.py 的 SHA256，cores 逐任务分配 CPU。复核使用 T03 的细网格一致性检查与材料映射重建。细步结果另存，避免混入粗步汇总。

```bash
python refine.py "$TARGET" "$LABEL" 2 pre
python refine.py "$TARGET" "$LABEL" 2 A C
python refine.py "$TARGET" "$LABEL" 2 verify tablesA tablesC
```

保持原指纹和路径。续算只接受连续、未拒绝且与配置和源码匹配的历史。发生断层或未完成的发布时先保留现场核查。validate.py 回读保存状态，按层核对运动、释放、镜像及重建尾迹，不重新求解。

需覆盖每步每个右翼配点时，可在常规诊断后执行下列命令。只补未采样的弦排，从保存的全历史计算诱速。coverage 文件包含合并后的全部配点，按步、展列和弦排校验唯一性。weight 是面元五项合力的模。以局部弦切向和法向速度的模判断低速，弦向非正标记反流。诊断角不代表失速界。

```bash
python flow_grid.py "$POST" "$J" "${TAG}A2" "${TAG}C$N"
```
