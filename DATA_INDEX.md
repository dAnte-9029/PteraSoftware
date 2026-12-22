# 数据目录与边界

|位置|用途与限制|
|---|---|
|research/results 与 validation|A0 基准与原始验证资料，不覆盖。|
|research/A1/example.json 和 demo/|合成示例与其求解结果，供公开复现。不可用于推断实际飞机。|
|相邻 FWAV_data/metadata/INDEX.md|仅服务器。对应版本、可信等级、冲突、A1.json 键和 SHA256SUMS。先核对版本和哈希再复用。|
|相邻 FWAV_data/geometry、kinematics、materials、measurements|只读链接、商品及原丝文件、历史称重工作簿。只读索引避免复制大文件。|
|相邻 FWAV_data/references/kratos|已核对的开放源码快照，按清单核验。|
|相邻 FWAV_data/derived/A1|完整中文 A1.md、wing.html、图、结果表、求解状态与检查日志。下载单个 HTML 即可离线查看。|

A1 仅读取工程、固件、历史报告和资料，未读取飞行样本或封存集。历史几何和现机装配未证明等同。公开报告不列可还原实机的尺寸、敏感参数或绝对路径。
