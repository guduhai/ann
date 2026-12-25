# ANN Edge 预编译 SDK

本包提供HyperVector外部适配库，包含：

    include/                 适配库公开头文件
    lib/libann_edge.a        平台静态库
    AnnEdgeConfig.cmake      CMake链接配置
    example/                 查询、插入、删除及快照调用示例
    MANIFEST.json            文件校验清单

HyperVector及其运行依赖由应用提供。SDK与应用使用相同的目标架构、C++标准库、异常、RTTI及OpenMP配置。

## 接入应用工程

应用已有HyperVector目标时：

    set(EDGE_HYPERVEC_TARGET Customer::HyperVector)
    include(/path/to/sdk/AnnEdgeConfig.cmake)
    target_link_libraries(your_application PRIVATE AnnEdge::Adapter)

将Customer::HyperVector替换为实际目标名称。名称为hypervec时可省略第一行。

## 编译示例

Linux或树莓派，使用预编译HyperVector：

    cmake -S example -B build -DHYPERVECTOR_ROOT=/path/to/hypervector -DHYPERVECTOR_LIBRARY=/path/to/libhypervec.a
    cmake --build build -j3
    build/customer_example /path/to/fixtures /tmp/new-index.hypervec

HYPERVECTOR_ROOT用于提供src/include头文件。Linux环境需OpenMP、BLAS/LAPACK。

Android示例：

    cmake -S example -B build-android -DCMAKE_TOOLCHAIN_FILE=/path/to/ndk/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_static -DHYPERVECTOR_ROOT=/path/to/hypervector -DHYPERVECTOR_LIBRARY=/path/to/android/libhypervec.a "-DHYPERVECTOR_LINK_LIBRARIES=/path/to/liblapack.a;/path/to/libblas.a;/path/to/libf2c.a;m"
    cmake --build build-android -j3

HYPERVECTOR_LINK_LIBRARIES传递HyperVector的实际链接依赖；使用其他数学库时替换相应路径。NDK工具链需要能定位OpenMP；必要时提供OpenMP_CXX_FLAGS、OpenMP_CXX_LIB_NAMES和OpenMP_omp_LIBRARY。库的NDK验证配置为r26c、arm64-v8a、API28、c++_static。

## 调用

    #include <hypervec_edge.hpp>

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

每个索引使用独立的 config.dimension，范围 1 至 65536，默认 128。可在同一进程中同时加载不同维度的索引。示例程序支持在快照路径后追加维度参数，示例图需包含 320 个节点。

输入为预先构建的图、编码和模型。请确保这些文件来自同一底库且节点顺序对应。查询和插入的缓冲区必须包含连续的 n × dimension 个 float。PQ 的 code_size 为正数且整除 dimension，例如 96 维取 48、128 维取 64。PCA 的 code_size 为目标维度，范围从 1 到原始维度。其他类型可使用默认值。每个索引单独使用对应的快照和 WAL。

动态接口为Add、AddWithIds、RemoveIds、Reset。完整调用示例见example/main.cpp。

适配索引使用edge::save和edge::ReadIndex持久化；WAL恢复接口见recovery_store.hpp。HyperVector原生索引继续使用其原生读写接口。

## 源码构建

从 https://github.com/guduhai/ann 获取源码，源码根目录README提供Linux、树莓派及Android构建方法。源码包包含scripts/build_external.py和scripts/build_android.py；本SDK用于链接预编译库。

示例输入位于源码仓库integration/fixtures。最后一个示例参数为尚未存在的快照文件路径。
