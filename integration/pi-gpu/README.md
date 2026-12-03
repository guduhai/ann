# 树莓派Vulkan批量距离实验

使用树莓派5的Broadcom V3D GPU计算FP32平方L2距离，比较CPU NEON和GPU完整调用耗时。

## 构建与运行

在树莓派Ubuntu ARM64环境运行：

    python3 bootstrap.py
    python3 build_run.py

bootstrap.py将Vulkan运行库、编译工具及依赖下载到本目录，build_run.py编译着色器和程序。需安装g++和Python3。

## 输入与统计

- 8192条128维合成向量；1或8查询；33、128、8192候选。
- 工作组64线程，基础向量采用转置布局。
- 每配置预热2次、计时7次，输出中位数和数值误差。
- GPU计时包括查询拷贝、提交、等待及结果拷回；首次基础数据处理单列。
- 程序检查实际设备为硬件GPU；使用双精度距离参考。
- 编译日志、命令和结果保存在build目录。

该实验独立于AnnEdge::Adapter的图检索查询路径。
