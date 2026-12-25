# ANN HyperVector 外部适配库

本项目将 HNSW、NSG、NSSG、VAMANA、CAGRA 五种图索引接入 HyperVector 的 C++ Index 接口，提供查询、动态插入、逻辑删除、快照和 WAL 恢复功能。

适配库独立编译为 libann_edge.a，通过 AnnEdge::Adapter 链接 HyperVector。HyperVector 作为外部依赖单独提供，其源码保持原样。

## 功能

| 功能 | 接口或配置 |
| --- | --- |
| 索引 | HNSW、NSG、NSSG、VAMANA、CAGRA |
| 向量表示 | exact、INT8、PCA、PQ、local |
| 查询 | hypervec::Index::Search，支持 IDSelector 过滤 |
| 动态插入 | Add、AddWithIds |
| 逻辑删除与清空 | RemoveIds、Reset |
| 快照 | edge::save、edge::ReadIndex、edge::WriteIndex |
| 日志与恢复 | WAL、双槽检查点、日志重放 |
| SIMD | ARM64 自动使用 NEON，覆盖 exact/PCA 及对应增量评分 |

当前适配输入为已构建的图、编码和模型，通过每个索引的 Config.dimension 设置向量维度，默认 128。CAGRA 使用 CPU 图遍历。GPU/HVX 批量距离实验位于 integration/pi-gpu 和 integration/hvx，分别构建运行。

## 目录

    HNSW/ NSG/ NSSG/ VAMANA/ CAGRA/   各索引实现与构建说明
    ann_quantization/                共享编码和评分
    integration/                     HyperVector适配、动态更新、持久化与测试
    cmake/                           依赖链接配置
    scripts/                         构建、验证与SDK打包
    examples/hypervector_usage/      C++调用示例
    docs/                            依赖说明
    artifacts/                       本地构建和运行输出

## 依赖

- CMake 3.24 或以上、C++20 编译器、Python 3。
- HyperVector：已验证提交 236f8c5e831fb02dd0de9bff0755971c1de2f0d4，来源及版本见 [DEPENDENCIES.json](DEPENDENCIES.json)。
- OpenMP、BLAS/LAPACK、Boost 头文件。
- Android：Linux 构建主机、NDK r26c、arm64-v8a、API 28；参考构建使用 c++_static。
- 完整 Python 回归所需包见 [requirements.txt](requirements.txt)。

适配库与 HyperVector 使用相同的目标架构、兼容的 C++ 标准库、异常、RTTI 和 OpenMP 配置。

## 构建

### Linux 与树莓派

使用已构建的 HyperVector：

    python3 scripts/build_external.py --hypervector-root /path/to/hypervector --hypervector-library /path/to/libhypervec.a --boost-include /path/to/boost/include

省略 --hypervector-library 时，脚本先单独构建 HyperVector。Boost 已位于系统头文件目录时，可省略 --boost-include。

默认输出：

    artifacts/build/native/adapter/libann_edge.a

也可以直接使用 CMake：

    cmake -S integration -B artifacts/build/adapter -DCMAKE_BUILD_TYPE=Release -DHYPERVECTOR_ROOT=/path/to/hypervector -DHYPERVECTOR_LIBRARY=/path/to/libhypervec.a -DEDGE_BOOST_INCLUDE_DIR=/path/to/boost/include
    cmake --build artifacts/build/adapter -j3

### Android

参考脚本构建 HyperVector、数学依赖和适配库：

    python3 scripts/build_android.py --ndk /path/to/android-ndk-r26c --hypervector-root /path/to/hypervector --boost-include /path/to/boost/include --adb-serial DEVICE_SERIAL

默认输出为 artifacts/build/android/adapter/libann_edge.a。脚本使用 Netlib CLAPACK 3.2.1 和 f2c，Fortran INTEGER 为 32 位；首次准备数学依赖时通过 ADB 在目标设备上生成算术配置。

## 接入应用工程

应用已提供 HyperVector CMake 目标时：

    set(EDGE_HYPERVEC_TARGET Customer::HyperVector)
    set(EDGE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory(/path/to/ann/integration ann-edge-build)
    target_link_libraries(your_application PRIVATE AnnEdge::Adapter)

将 Customer::HyperVector 替换为应用的目标名称；名称为 hypervec 时可省略第一行。该目标应传递 HyperVector 头文件及链接依赖。

## 创建索引与查询

    #include <hypervec_edge.hpp>
    #include <utils/selector/id_selector.h>

    edge::Config config;
    config.algorithm = "HNSW";
    config.kind = "exact";
    config.dimension = 128;
    config.count = 320;
    config.width = 50;
    config.graph = "/data/HNSW.graph";

    auto adapter = std::make_unique<edge::HypervecEdge>(config);
    hypervec::Index& index = *adapter;

    std::vector<float> query(config.dimension);
    float distances[10];
    hypervec::idx_t labels[10];
    index.Search(1, query.data(), 10, distances, labels);

配置要点：

| 字段 | 含义 |
| --- | --- |
| algorithm | HNSW、NSG、NSSG、VAMANA 或 CAGRA |
| kind | exact、int8、pca、pq 或 local |
| dimension | 单条向量维度 D，范围 1 至 65536，默认 128 |
| count | 主索引向量条数 |
| width | 搜索宽度，满足 10 ≤ width < count；查询 TopK ≤ width |
| graph | 对应索引图文件 |
| base | 非 HNSW 的 exact 数据；VAMANA 为 fbin，其余为 fvecs |
| codes、model | 与图节点顺序一致的编码及模型目录 |
| code_size | PQ 子空间数须整除 D。PCA 目标维数为 1 至 D。其余编码按 D 自动计算，可保留默认值 0 |

每个索引的维度在加载时确定，同一进程可以同时持有不同维度的索引。Search、Add 和 AddWithIds 接收连续的 n × D 个 float，调用方需保证缓冲区足够大。旧 128 维快照和 WAL 可以继续读取。请为不同索引使用独立的 WAL 文件。

| 数据集示例 | dimension | PQ 的 code_size | PCA 的 code_size 示例 |
| --- | ---: | ---: | ---: |
| SIFT1M | 128 | 64 | 80 |
| DEEP1M | 96 | 48 | 80 |
| 100 维向量 | 100 | 50 | 80 |

若使用 HNSW 原始图生成配套文件，给 HNSW/src/export_compact_graph.py 和 HNSW/src/prepare_codes.py 传入相同的 --dimension。后者还支持 --pq-m 和 --pca-components。偶数维度默认每两个分量一个 PQ 子空间，奇数维度需明确指定 --pq-m。PCA 默认取 80 和 D 的较小值。CAGRA/prepare_codes.py 支持通过 --code-size 指定相应参数。独立实验的查询程序仍有各自的维度限制。

HNSW 的压缩表示使用配套 compact 图。底库、图、编码和模型应保持相同的条数与节点顺序。

## 插入与删除

    hypervec::idx_t id = 10000;
    index.AddWithIds(1, query.data(), &id);

    hypervec::IDSelectorRange selected(id, id + 1);
    index.RemoveIds(selected);

Add 自动分配 ID，AddWithIds 接收新的显式 ID。新增向量进入增量区，使用主索引模型编码；RemoveIds 将匹配项标记为删除并从结果中过滤。Reset 清空动态索引后可以继续新增。

max_delta_bytes 设置增量记录预算，默认 64 MiB。参数、ID、容量和文件错误通过 C++ 异常返回。

## 保存与加载

    edge::save(index, "/data/index.hypervec");
    auto restored = std::unique_ptr<edge::HypervecEdge>(
        edge::ReadIndex("/data/index.hypervec"));

    hypervec::Index& restored_index = *restored;
    restored_index.Search(1, query.data(), 10, distances, labels);

edge::save 同步写入并原子发布快照，目标路径需尚未存在。快照使用 EAN1 格式，支持已有 v1、v2、v3 文件。

| 索引类型 | 持久化入口 |
| --- | --- |
| HyperVector 原生索引 | hypervec::WriteIndex / hypervec::ReadIndex |
| 本适配库索引 | edge::save 或 edge::WriteIndex / edge::ReadIndex |

edge::ReadIndex 和 edge::WriteIndex 同时提供文件路径、FILE 和 IOReader/IOWriter 重载。

## WAL 与检查点恢复

构造索引前配置日志路径：

    config.wal_path = "/persistent/updates.wal";
    config.max_wal_bytes = 256ULL << 20;
    auto live = std::make_unique<edge::HypervecEdge>(config);

保存检查点并重启恢复：

    #include <recovery_store.hpp>

    edge::checkpoint(*live, "/persistent/checkpoints");
    live.reset();

    auto recovery = edge::recover_checkpoint(
        "/persistent/checkpoints", "/persistent/updates.wal");
    recovery.index->Search(1, query.data(), 10, distances, labels);

日志父目录与检查点目录需预先创建。日志先持久化，再发布更新；同一日志仅允许一个活动写者。日志默认上限为 256 MiB，达到上限时拒绝继续写入。

edge::load_recover(snapshot, wal) 从指定快照重放日志；edge::ReadIndex 仅加载快照。恢复前释放原写入实例。

## NEON 配置

    #include <hardware_distance.hpp>

    edge::hardware::set_backend(edge::hardware::Backend::Auto);

ARM64 的 Auto 使用 NEON；Scalar 用于标量对照。通过 get_counters() 获取当前线程调用次数，backend_name() 获取后端名称。在应用启动阶段设置后端策略。

## 编译调用示例

    cmake -S examples/hypervector_usage -B artifacts/build/example -DHYPERVECTOR_ROOT=/path/to/hypervector -DHYPERVECTOR_LIBRARY=/path/to/libhypervec.a -DEDGE_BOOST_INCLUDE_DIR=/path/to/boost/include
    cmake --build artifacts/build/example -j3
    artifacts/build/example/customer_example integration/fixtures /tmp/new-index.hypervec

示例依次调用查询、插入、删除、保存和加载。快照文件路径必须是新路径，后面可追加维度参数。省略时使用 128。

## Python 工具环境

    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt
    python3 -m pip install --no-build-isolation ./HNSW/vendor/hnswlib

## 测试

构建后的基础测试：

    ctest --test-dir artifacts/build/native/adapter --output-on-failure

- upstream_coexist：HyperVector 原生索引与适配索引的读写及查询。
- hardware_integration：五索引 exact/PCA 的查询、增删及实际 SIMD 调用。

完整功能回归：

    EDGE_BUILD_DIR=artifacts/build/native/adapter python3 integration/run_matrix.py
    EDGE_BUILD_DIR=artifacts/build/native/adapter python3 integration/run_dynamic_matrix.py
    EDGE_WAL_DRIVER=artifacts/build/native/adapter/edge_wal_driver python3 integration/run_wal_tests.py

测试输入位于 integration/fixtures，包含320条基准向量、8条查询及历史快照兼容样本。Android 测试入口为 scripts/verify_android.py，参数见 --help。

## SDK 打包

    python3 scripts/package_external.py --library artifacts/build/native/adapter/libann_edge.a --out artifacts/dist/ann-edge

SDK 包含 libann_edge.a、公开头文件、CMake 配置和调用示例，包内 README 提供预编译库的接入步骤。源码构建脚本随源码仓库及源码发布包提供。

## 第三方依赖

各索引保留其 vendor 目录中的许可证。依赖来源及许可证说明见 [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md)。
