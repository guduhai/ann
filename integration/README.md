# HyperVector适配层

构建与调用见根目录 [README.md](../README.md)。

- backends/：五种索引的适配实现。
- dynamic_index.*、vector_codec.*：动态增删、增量评分与编码。
- update_log.*、recovery_store.*：WAL、检查点及恢复。
- hypervec_edge.*、edge_io.cpp：HyperVector接口与EAN1快照。
- verify*.cpp、run_*：功能和恢复测试。
- fixtures/：小型测试输入与历史快照。
- hvx/、pi-gpu/：独立硬件算子实验。
