# SIMD距离算子

公共接口为hardware_distance.hpp。Auto在ARM64使用NEON，其他目标回退Scalar；可显式选择Scalar作对照。

五种索引exact/PCA及对应增量评分使用共享距离算子。INT8、local和PQ沿用各自评分实现。
get_counters()/reset_counters()统计当前线程的标量及NEON调用，backend_name()返回后端名称。

GPU/HVX批量距离实验分别位于pi-gpu/与hvx/。
