# 离线来流探针

本目录仅提供后处理与合成回归。运行时需要父版研究环境、NumPy、Numba 和 C++ 编译器。使用独立虚拟环境，在本目录执行以下命令。所有用户输入与输出保留在忽略目录。

```bash
bash test.sh
source ../UVLM_S02_T04/env.sh
g++ -O3 -fno-math-errno -fno-trapping-math -ffp-contract=off -march=native -fopenmp -shared -fPIC ../UVLM_S02_T03/tiled.cpp -o private/tiled.so
python sample.py private/example.npz 4 1 2 3 private/probe.npz
```

最后一行为自备数据的调用示例。参数依次为归档、从零开始的帧号、三个递增的涡龄层界和新输出文件。输入 NPZ 遵循父版格点顺序，浮点量用双精度 SI，包含以下键。

* nc、ns 为单侧弦展格数，nu 为运动黏度，dt 为步长，chord 为参考弦，rho 为密度。flow 为三分量恒定相对来流。坐标向后、右、上。
* edge 形状 (T,2,ns+1,3)，release 为 (T,2,ns)，corners 为 (T,4,N,3)，gamma 为 (T,N)，N 等于两侧面元总数。使用父版 fluid.lattice 角点顺序，左右展列已按原格点定向。首条输运线用第一更新帧的边线，环量来自上一层。
* points 为 (P,3) 的固定探针，vertical 为 P 个布尔值。调用者负责避开奇异端点并独立校核涡核与几何。

输出 parts 依次为束缚场和四组完整尾迹环的诱速。total 加入自由流，finite_history 省去最老组，仅供误差诊断。fields 逐点列出三分量、速度模、相对后轴的上洗或右偏角（度）与总动压。面积积分、相位表及单位升力斜率法向载荷代理见 inflow.py。截断需要独立的当前束缚场与历史释放状态。示例不求解气动反馈，不代表物理验证。
