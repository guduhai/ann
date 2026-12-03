# Hexagon HVX批量距离实验

在SM8650的cDSP v75上比较CPU NEON、HVX逐候选、32候选并行及4个DSP工作线程实现。作为独立微基准运行。

## 构建

需要Linux主机、Hexagon SDK 6.4.0.1、Tools 19.0.04、Android NDK r26c及ADB。

    export HEXAGON_SDK_ROOT=/path/to/Hexagon_SDK/6.4.0.1
    export ANDROID_NDK_ROOT=/path/to/android-ndk-r26c
    python3 build.py
    python3 run_device.py --serial DEVICE_SERIAL

可通过HEXAGON_TOOLS_ROOT指定Tools目录，通过--device-dir指定设备部署目录。

## 输入与统计

- 8192条128维FP32合成向量；1或8查询；33、128、8192候选。
- 每配置预热2次、计时7次，输出完整调用耗时及DSP内部耗时。
- mode 0/1支持任意有效候选ID；mode 2/3要求连续ID从0开始。
- 采用双精度参考检查距离，并对照候选集合内Top10。
- 驻留数据上传和转置开销单列；结果文件保存在build目录。

该实验独立于AnnEdge::Adapter的图检索查询路径。
