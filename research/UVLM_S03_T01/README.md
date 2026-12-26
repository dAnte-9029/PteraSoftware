# 规定运动整机支撑核对

离线数值研究接口，使用同版 T07 Stepper 和 panels。在独立的结构环境中从本目录运行合成测试。合成测试只需 Python 和 NumPy。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../UVLM_S02_T07 python -m unittest -v test_assembly
```

## 接口

- 输入按 SI 和弧度。T07 Input 的 origin、velocity、acceleration、wind、gravity 用惯性系分量，omega、alpha 用机体分量。R 将机体列向量转入惯性系。机体坐标 G 后右上，O 随基座运动。数组的最后一维为分量。六分量按三力、三矩排列。
- 用 assembly.install 将各刚体局部质心和质心惯量按安装姿态合并。candidate.Configuration 的前三项逐件给出非翼质量、已转换到 G 的质心位置和关于各自质心的张量。锁定的活动面各计一次。stations、drag_area 为机身分轴阻力作用点及阻力面积。probes 为尾站在 Stepper.probes 中的有序索引，其余为各站展向、有效弦向、面积、升力斜率、零升阻力系数、二次阻力因子和入射限幅。气流使用空气速度减材料点速度。诱速只加一次。
- 给 prescribed.Window 传入同源已加载的 Stepper、不可变配置记录与当前执行器状态。配置记录需含完整拓扑、材料、关节、探针定义、环境、非翼配置和求解代码的版本或内容摘要。先核对外部文件，再 restore。快照保存 Stepper 的输入、时钟、机构相位、两翼和惯性系历史，另存外部控制状态。不要反序列化不可信文件。
- 用 ramp 构造同步重力输入。换惯性系时对快照副本调用 change_frame，再逐步 translate。旧涡坐标的存储时刻是当前层。hold 以相对历元的秒数返回最新生效命令下标。
- candidate.evaluate 接受同层 Stepper 结果与惯性系面力作用点、面力两个 N×3 数组，须按相同顺序展开。父版 material 调用中的 s.points 需要先交换前两维，s.F 直接展开。可在最后一次刷新时由调用方捕获这两项。也可用已存档的面力，禁止把根力当作面力输入。
- candidate.advance 在提交外层前调用 panels_at_trial 与 accept。拒绝或异常会恢复内部历史与控制状态。调用方只发布 accepted 为真的结果。合成测试包含完整调用。实际计算需另备合法加载状态、配置、面力回调和父版的数值环境。这里不分发运行数据。

## 核对

support 从非翼刚体惯性需求中扣除非翼外载和已关于 O 的根反作用。independent 从逐件和逐节点惯性需求中扣除全部物理外载。节点自旋使用父版各向同性节点惯量。needed 为只靠尾翼消去支撑时所需的载荷。about 将同一时刻的矩移到目标点。先移矩和投影再积分。

momentum 是绝对线动量和关于 O 的角动量。derivative 已扣移动点输运。两项均用 G 分量，应用 R 逐时刻旋回惯性系再调用 defect，分别保留右端与梯形求积。power 为全机物理入功率，须积分后减动能差、储能差和每步耗散焦耳。约束残差另计。支撑是维持给定轨迹的诊断载荷。没有自由推进、周期收敛或实物配平保证。
