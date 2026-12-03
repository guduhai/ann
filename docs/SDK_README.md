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
    config.count = 320;
    config.width = 50;
    config.graph = "/data/HNSW.graph";

    auto adapter = std::make_unique<edge::HypervecEdge>(config);
    hypervec::Index& index = *adapter;

    float query[128] = {};
    float distances[10];
    hypervec::idx_t labels[10];
    index.Search(1, query, 10, distances, labels);

输入为预先构建的图、编码和模型，当前维度128。动态接口为Add、AddWithIds、RemoveIds、Reset。完整调用示例见example/main.cpp。

适配索引使用edge::save和edge::ReadIndex持久化；WAL恢复接口见recovery_store.hpp。HyperVector原生索引继续使用其原生读写接口。

## 源码构建

从 https://github.com/guduhai/ann 获取源码，源码根目录README提供Linux、树莓派及Android构建方法。源码包包含scripts/build_external.py和scripts/build_android.py；本SDK用于链接预编译库。

示例输入位于源码仓库integration/fixtures。最后一个示例参数为尚未存在的快照文件路径。
