---
title: Mooncake Real Client 内存管理梳理：内存分成哪几块、有哪些 Pool、各自何时使用
date: 2026-12-01 14:00:00 +0800
categories: [mooncake系列]
tags: [mooncake系列]
mermaid: true
---

## 简介

Mooncake Store 的 real client（`mooncake_client` 进程）常被简单理解成「一个把自己的内存贡献给集群的守护进程」，但真去读代码会发现它体内的内存远不止「一大块 segment」：进程里同时躺着贡献给集群的全局 segment、自己用的中转 buffer、可选的热点缓存、offload 场景下的读缓冲，再加上一堆只映射不分配的 dummy 共享内存。这些块的管理方式完全不同：有的由 master 定 offset、有的由 `OffsetAllocator` 切、有的按固定 block 加 LRU 管理、有的按批次租约回收。

这篇文章按「谁分配、谁来切分、注册给 transfer engine 时是否允许远端访问、什么时候会被用到」四个维度，把 real client 的内存逐块梳理一遍。代码基于 `kvcache-v0.3.13.post1-stable` 分支；下文提到的文件若不带目录前缀均相对 `mooncake-store/`，transfer engine 的文件带 `mooncake-transfer-engine/` 前缀。

## 全景：一个 real client 进程里有哪些内存

```mermaid
flowchart TB
    subgraph OWN["进程自己分配的内存"]
        SEG["全局 segment<br/>默认 4 GB<br/>master 决定 offset"]
        LBUF["本地中转 buffer<br/>默认 0 即不开启<br/>OffsetAllocator 切分"]
        HOT["Local Hot Cache<br/>默认关闭<br/>固定 block + LRU"]
        OFF["offload 读缓冲<br/>默认 1280 MiB<br/>OffsetAllocator 切分 + 批次租约"]
        SMALL["零碎小池<br/>PinnedBufferPool / pinned restore arena / MmapArena"]
    end
    subgraph MAP["只映射或登记 不分配"]
        DUMMY["dummy 的 memfd 共享内存<br/>每个 dummy 一个 OffsetAllocator"]
        USER["调用方 register_buffer 登记的 buffer"]
    end
    TE["Transfer Engine<br/>每个 HCA 的 PD / CQ / MR / QP"]
    MASTER["master"]
    DUMMYPROC["dummy client 进程"]
    OWN -->|registerLocalMemory| TE
    MAP -->|registerLocalMemory| TE
    SEG -->|MountSegment| MASTER
    DUMMYPROC -->|memfd fd 经 Unix socket 传入| DUMMY
```

把图里的每一块展开成一张表，就是 real client 内存管理的全貌：

| 内存块 | 谁分配 | 默认大小 | 谁来切分 | TE 注册时远端可访问 | 挂给 master | 什么时候用 |
|---|---|---|---|---|---|---|
| 全局 segment | real client（`aligned_alloc` / mmap / mbind） | 4 GB | master，client 不切 | 是 | 是 | 存放落在本机的 replica，供其他节点 RDMA 读写 |
| 本地中转 buffer | real client（`ClientBufferAllocator`） | 0，不开启 | `OffsetAllocator` | 否 | 否 | by-value put、GPU 目标读、盘 / DFS 读的中转 |
| dummy 共享内存 | dummy（memfd） | 由 dummy 决定 | 每个 dummy 一个 `OffsetAllocator` | 否 | 否 | dummy 与 real client 之间零拷贝共享 |
| 调用方注册 buffer | 调用方 | 由调用方决定 | 调用方自己 | 否 | 否 | 已注册 buffer 直接作为 put 源 / get 目标，免去中转 |
| Local Hot Cache | real client（`malloc` / memfd） | 0，关闭 | 固定 block（默认 16 MiB）+ LRU | 是 | 否 | 从远端内存副本读到的热点对象的本机 DRAM 读缓存 |
| offload 读缓冲 | real client（`AlignedClientBufferAllocator`） | 1280 MiB | `OffsetAllocator`，按批次申请 | 是 | 否 | 盘上对象读出后暂存，供读方 RDMA 拉取 |
| PinnedBufferPool | 按需 `AllocatePinnedHost` | 最多缓存 32 个 | first-fit 复用 | 不注册 | 否 | 设备到主机的 pinned 暂存 |
| pinned restore arena | `PinnedBufferPool::AllocatePinned` | 0，关闭 | `OffsetAllocator` | 不注册 | 否 | 盘数据恢复到本机 segment 时的中转 |
| MmapArena | mmap bump 分配 | 8 GiB（gflag），默认不开 | 只增不减的游标 | — | — | 可选的 mmap 路径统一分配后端 |

从「谁来切分」这一列看，real client 里只有四种切分机制：**master 定 offset**（全局 segment）、**`OffsetAllocator`**（本地中转 buffer、dummy 共享内存、offload 读缓冲、pinned restore arena 四处共用同一套算法）、**固定 block + LRU**（hot cache）、**批次租约**（offload 读缓冲的释放策略）。下面逐块展开。

## 全局 segment：最大的一块，但 client 从不自己切

这是 real client 最主要的内存，也是文档里说的「贡献给集群的 DRAM」。入口在 `RealClient::setup_internal`，大小来自 `FLAGS_global_segment_size`，默认 `"4 GB"`（`src/real_client_main.cpp`），经 `string_to_byte_size` 解析后进入分配循环（`src/real_client.cpp`）。

### 怎么分段、怎么分配

循环开始前先算两个约束：`split_limit = GetTransportRegistrationLimit(protocol)`，以及 `alignment = Slab::kSize`（16 MiB）。每轮用 `GetNextSegmentSize` 决定本段大小：没有注册上限就整块一段；有上限则按上限均分，并把每段向上对齐到 16 MiB。`GetTransportRegistrationLimit`（`src/client_service.cpp`）只对 `efa` / `cxi`（返回 `max_mr_size`）和 `ub`（返回 `max_seg_size`）给出上限，其他协议都是「无上限」；`max_mr_size` 默认 1 TiB（`mooncake-transfer-engine/include/config.h`），所以常见情况就是一整段。

拿到段大小后，按「首个命中」的顺序四选一分配：

1. **NUMA 分段**：仅 `protocol == "rdma"` 且网卡跨多个 NUMA 节点时生效，调 `allocate_buffer_numa_segments` 一整块 `mmap` 后按节点 `mbind(MPOL_BIND)`（`src/utils.cpp`），location 字符串会带上各段的 NUMA 信息；
2. **hugepage**：设置了 `MC_STORE_USE_HUGEPAGE` 且协议不是 `ubshmem`（`should_use_hugepage = use_hugepage_ && protocol != "ubshmem"`），走 `allocate_buffer_mmap_memory`（`src/utils.cpp`），先试 MmapArena，否则 `mmap` + `MAP_POPULATE`（可叠加 `MAP_HUGETLB`）；
3. **Ascend fabric memory**：编译了 `USE_ASCEND_DIRECT` / `USE_UBSHMEM` 且协议为 `ascend` / `ubshmem`、`ascend_use_fabric_mem` 打开时的特化路径；
4. **默认**：`allocate_buffer_allocator_memory(segment_size, protocol)`，内部是 `aligned_alloc`，默认按 16 MiB 对齐，小于 16 MiB 的请求直接返回空（`src/client_buffer_allocation.cpp`）。

### 注册与挂载

分配完之后是本文最关键的一组调用，顺序是「可选 pin → 注册给 TE 并上报 master」：

```mermaid
sequenceDiagram
    participant RC as RealClient
    participant MEM as 分配函数
    participant TE as Transfer Engine
    participant M as master
    RC->>RC: 解析 global_segment_size 算出 split_limit 与 16 MiB 对齐
    loop 还有剩余大小
        RC->>MEM: GetNextSegmentSize 取本段大小 四选一分配
        MEM-->>RC: ptr 与 mapped_size
        RC->>TE: TryPinStoreSegment 可选 cudaHostRegister
        RC->>TE: MountSegment 内部 registerLocalMemory remote_accessible=true
        TE->>TE: ibv_reg_mr 并把带 lkey rkey 的 BufferDesc 加进本机 SegmentDesc
        RC->>M: MountSegment 上报段大小与位置
        RC->>RC: generate_uuid 生成 segment_id 记入 mounted_segments_
    end
```

`RealClient` 先按需调 `TryPinStoreSegment`，再调 `client_->MountSegment(ptr, mount_size, protocol, seg_location)`，其中 `mount_size = split_limit ? segment_size : mapped_size`。`Client::MountSegmentAndGetId`（`src/client_service.cpp`）关键的三步是：`transfer_engine_->registerLocalMemory(buffer, size, location, true, true)`（`remote_accessible=true`）、`master_client_.MountSegment(segment)`、把 segment 记进 `mounted_segments_[segment_id]`。注意 `segment_id` 是 client 本地 `generate_uuid()` 生成的，不是 master 返回的。

### 为什么说它「不被 client 切分」

`src/real_client.cpp` 里没有任何分配器覆盖这些指针，它们只被记录在 `segment_ptrs_` 等几个 `unique_ptr` 容器里（声明在 `include/real_client.h`），用于释放时按分配方式调用对应的 deleter。副本在 segment 内落在哪个 offset，是 master 分配副本时决定的：master 在 `AllocateAndInsertMetadata` 里经 allocation strategy 对选中的 segment 调 `CachelibBufferAllocator::allocate`，返回的指针就是 descriptor 里的 `buffer_address_`。所以全局 segment 不是一块可以本地 `allocate` 的 pool，real client 对它的职责只有三件：分配、注册、挂载。大小配成 0 时整个循环直接跳过。

`tearDownAll_internal` 的顺序是：先反注册本地中转 buffer 并清空 `local_buffer_region_`；再 `client_.reset()`，`Client` 析构里逐个 `UnmountSegment`；然后释放各 segment 的内存（pin 释放失败或 `setup_segment_memory_must_leak_` 置位时改为故意泄漏）；最后 `client_buffer_allocator_.reset()`。

## 本地中转 buffer：默认不开，但很多路径依赖它

第二块是 `RealClient::client_buffer_allocator_`，一个 `ClientBufferAllocator`，默认大小来自 `FLAGS_local_buffer_size`，默认 `"0"`（`src/real_client_main.cpp`）。创建在 `RealClient::setup_internal`，构造函数在 `src/client_buffer.cpp`：大小为 0 时 `buffer_` 和 `allocator_` 都是空指针；否则按 64 字节对齐分配（hugepage 走 mmap，否则 `allocate_buffer_allocator_memory`），再在上面建一个 `OffsetAllocator`。

注册同样在 `setup_internal` 里：`RegisterLocalMemory(base, local_buffer_size, kWildcardLocation, false, true)`，注意第 4 个参数 `remote_accessible=false`，也就是说它只在本地可见，不会挂给 master，也不会被远端 RDMA 访问。同时记下 `local_buffer_region_`。这一步只在 `local_buffer_size > 0` 且协议不是 `cxl` 时执行。

### OffsetAllocator 是怎么切的

`OffsetAllocator`（`include/offset_allocator/offset_allocator.h`、`src/offset_allocator.cpp`）是 cachelib 风格的两层 bin 分配器：

- size class 按 3 个尾数位划分（`MANTISSA_BITS = 3`，`SmallFloat` 命名空间），bin 分 top / leaf 两级、用位掩码索引，每个 bin 是一条空闲节点链表；
- 超过 `MAX_BIN_SIZE`（4,026,531,840 字节，约 3.75 GB）的请求先按 `multiplier_bits` 右移，在放大后的尺度上分配（`calculateMultiplier`），右移后仍超过上限则返回空；
- 节点池初始 `128 * 1024`、上限 `1 << 20`，按需增长；
- 每个实例一把 `m_mutex`，分配前先看原子的 `m_largest_free_region` 快速失败，再持锁分配；
- **没有 GC，也没有 TTL**：`BufferHandle` 是 RAII 的，析构时经 `OffsetAllocationHandle` 调 `freeAllocation`；释放时相邻的空闲节点会向前、向后合并（`__Allocator::free`）后再插回 bin。

这套算法被四块内存共用：本地中转 buffer、每个 dummy 的共享内存分配器、offload 读缓冲、pinned restore arena。

### 什么时候会用到它

| 场景 | 入口 | 说明 |
|---|---|---|
| by-value put | `put_internal` | `allocate(size)` → `gather_maybe_device_to_host` 把整个 value 一次性拷进 buffer → `split_into_slices` → `client_->Put` |
| `RealClient::put` | `RealClient::put` | 不带 slices 直接传字节，内部传的是 `client_buffer_allocator_` |
| by-value get | `get_buffer_internal` | 非 LOCAL_DISK 分支：`allocate(total_length)` → `allocateSlices` → `client_->Get` |
| `batch_get_buffer_internal` | `batch_get_buffer_internal` | 优先用 dummy 的分配器，没有才用自己的 |
| GPU 目标读 | `execute_ranged_read` | 目标是设备内存且不能本地 memcpy、或开了 hot cache 时，先读到中转 buffer 再 `scatter_host_to_maybe_device` |
| 盘 / DFS 读 | `execute_ranged_read` | 整段读到一块连续的临时 buffer，再 scatter 到目标 |
| `resolve_writable_buffer_region` | `resolve_writable_buffer_region` | 先查调用方注册的 buffer 表，再查 `local_buffer_region_`，判断能否免中转 |

`put_internal` 在分配器为空时直接返回 `INVALID_PARAMS`，所以默认配置下上面这些路径一个都走不通；只有 dummy 路径不受影响，因为 `put_dummy_helper` 传的是 dummy 自己的分配器。

## dummy 共享内存：只映射，不分配

dummy client 把自己的一块 local buffer 以 memfd 的方式交给 real client。内存是 dummy 创建的（`ShmHelper::allocate`，`src/shm_helper.cpp`：`memfd_create`、`ftruncate`、`mmap(MAP_SHARED | MAP_POPULATE)`），fd 经 Unix socket 传过来（`handle_ipc_shm_register`），real client 在 `map_shm_internal_with_device` 里做映射：

```mermaid
flowchart LR
    D["dummy 进程<br/>memfd_create + ftruncate + mmap"] -->|fd 经 Unix socket 传递| R["real client<br/>handle_ipc_shm_register"]
    R --> M["mmap MAP_SHARED<br/>记录 shm_addr_offset = real - dummy"]
    M --> REG["registerLocalMemory<br/>remote_accessible=false"]
    REG -->|is_local_buffer| A["ClientBufferAllocator 外部内存构造<br/>每个 dummy 一个 OffsetAllocator"]
    A --> U["put / get 零拷贝<br/>acquire_buffer_dummy / release_buffer_dummy"]
    U -->|dummy 超过 TTL 不 ping| X["unmap_shm_internal<br/>allocator reset + unregister + munmap"]
```

几个要点：

- 同一个 `dummy_base_addr` 重复映射会被去重；映射完立即 `close(fd)`，之后靠 `shm_addr_offset = real - dummy` 做地址换算。
- 注册同样是 `remote_accessible=false`（`RegisterLocalMemory(shm_buffer, shm_size, kWildcardLocation, false, true)`）。
- 只有 `is_local_buffer` 的映射才会建分配器，走的是 `ClientBufferAllocator::create(shm_buffer, shm_size, protocol)` 这个外部内存构造（`is_external_memory_ = true`，real client 不负责释放）；每个 dummy 只允许一个 local buffer，重复注册返回 `OBJECT_ALREADY_EXISTS`。非 local buffer 的映射不建分配器，real client 只按 `shm_addr_offset` 做地址换算。
- 每个 dummy 对应一个 `ShmContext`（`include/real_client.h`）：`mapped_shms`、`client_buffer_allocator`、`active_handles`（按 dummy 侧地址索引的 `BufferHandle` 表），整体在 `dummy_client_mutex_` 下保护。
- 使用入口是 `acquire_buffer_dummy` / `release_buffer_dummy` / `allocate_buffer_dummy`，返回的都是 dummy 侧地址，payload 在 real client 里零拷贝。
- 释放有两条路：显式 `unmap_shm_internal`（依次 reset 分配器、反注册、`munmap`），或者 dummy 超过 TTL（默认 10 s，`MC_DUMMY_CLIENT_TTL_SEC`）不 ping，由监视线程 `dummy_client_monitor_func` 回收。

## 调用方注册的 buffer：登记一下就能免中转

`register_buffer_internal` 做的事情很简单：`RegisterLocalMemory(buffer, size, kWildcardLocation, false, true)`，然后把 `registered_buffer_sizes_[buffer] = size`；反注册时 erase。real client 不为它分配任何内存，主要用途是在 `resolve_writable_buffer_region` 里判断「调用方的目标 buffer 是不是落在某块已注册的 region 里」，是的话 get 直接读进去、put 直接从那里读，省掉一次中转拷贝。这个查找只看已注册 buffer 和 `local_buffer_region_`，不查 dummy 共享内存。

## Local Hot Cache：固定 block + LRU + 准入草图

hot cache 是 `Client` 层的能力（`Client::InitLocalHotCache`，`src/client_service.cpp`），默认关闭，需要设置 `MC_STORE_LOCAL_HOT_CACHE_SIZE` 才启用。部署文档把它描述成「a DRAM read cache on top of SSD-resident objects」，但当前分支的代码并不是这样：命中改写（`RedirectToHotCache`）和准入（`ProcessSlicesAsync`）都要求 `replica.is_memory_replica()`，准入时还会跳过落在本机内存上的副本（非 shm 模式）。所以它实际缓存的是**从远端内存副本读到的对象**。

### 分配与切分

- block 默认 16 MiB（`MC_STORE_LOCAL_HOT_BLOCK_SIZE`），`block_num = total_size_bytes / block_size`（整除，余数丢弃）；后备内存默认 `std::malloc`，`MC_STORE_LOCAL_HOT_CACHE_USE_SHM == "1"` 时改用 memfd（`src/local_hot_cache.cpp`），这样 dummy 也能映射同一块内存（`handle_ipc_shm_fd_request`）。
- 按 slice 准入：每个 slice 独占一个 block（`HotMemBlock`），`slice.size` 超过 block 大小的直接拒绝；LRU 链表 + key 索引在 `lru_mutex_` 下保护（`include/local_hot_cache.h`）。
- 它以 `remote_accessible=true` 注册给 TE（`registerLocalMemory(base, total_size, kWildcardLocation, true, true)`）；代码里没有注释解释原因，能确定的效果是这块内存的 `BufferDesc` 会带 rkey。
- 准入用 `CountMinSketch`，阈值 `MC_STORE_LOCAL_HOT_ADMISSION_THRESHOLD`（1..255，默认 2）；`LocalHotCacheHandler` 有 2 个工作线程（`thread_num = 2` 硬编码），队列容量 1024。

### 读写路径

```mermaid
flowchart TB
    G["Client::Get 选中 memory replica"] --> H{"hot cache 已开启<br/>RedirectToHotCache 命中"}
    H -->|命中| RD["descriptor 的 endpoint 与 buffer_address 改写为本机 block<br/>ref_count 加一"]
    RD --> T1["submitMemoryReadOperation 同样经过 selectStrategy<br/>MC_STORE_MEMCPY 开启且 endpoint 是本进程 则 memcpy<br/>否则交给 transfer engine"]
    T1 --> RH["ReleaseHotKey ref_count 减一"]
    H -->|未命中| RD2["正常从 replica 所在节点读取"]
    RD2 --> AD{"ShouldAdmitToHotCache<br/>CountMinSketch 计数达到阈值"}
    AD -->|是| AS["ProcessSlicesAsync 逐 slice 调 SubmitPutTask"]
    AS --> PB["GetFreeBlock 从 LRU 尾部取 block 必要时淘汰"]
    PB --> CP["调用方线程 std::memcpy 到 block"]
    CP --> PUB["任务入队 工作线程 PutHotKey 发布"]
    AD -->|否| E["结束"]
    PUB --> E
    RH --> E
```

`Client::Get`（`src/client_service.cpp`）在读之前先调 `RedirectToHotCache`：命中时把 descriptor 的 `transport_endpoint_` 改成本进程（P2P 握手模式下是 `GetTransportEndpoint()`，否则 `local_hostname_`），`buffer_address_` 改成 block 地址，`GetHotKey` 里 `ref_count` 加一；读完 `ReleaseHotKey`。未命中则正常读，再由 `ShouldAdmitToHotCache`（CountMinSketch 计数达到阈值）决定是否 `ProcessSlicesAsync`，后者对每个 slice 调 `LocalHotCacheHandler::SubmitPutTask`（`src/local_hot_cache.cpp`）：`GetFreeBlock` 从 LRU 尾部取 block（必要时淘汰），**在调用方线程上** `std::memcpy` 到 block，然后把发布任务入队；`LocalHotCacheHandler` 的工作线程出队后调 `PutHotKey` 发布。所以「异步」的只是发布这一步，拷贝本身在 Get 的调用线程上完成。

有一个容易想当然的点：**在 RDMA 协议下，命中 hot cache 并不是一次 `memcpy`。** `RedirectToHotCache` 只改了 descriptor，搬运走哪条路仍由 `TransferSubmitter` 决定：`submitMemoryReadOperation` 和 WRITE 一样先调 `selectStrategy`，只有 `canUseLocalMemcpy(endpoint)` 为真（`MC_STORE_MEMCPY` 打开且 endpoint 与本进程一致）才 memcpy，否则提交给 transfer engine。而 `MC_STORE_MEMCPY` 未设时 `memcpy_enabled_` 取 `engine_.isTcpOnly()`，装了 RDMA transport 就为假。所以 RDMA 下命中热点对象是把一个 READ 请求提交给 transfer engine、目标 segment 是本进程自己，走的是和读远端副本相同的提交路径；显式设 `MC_STORE_MEMCPY=1` 之后才会变成 memcpy。

另外，一旦 hot cache 开启，目标为 GPU 内存的读会额外经过一次本地中转 buffer（条件是 `!CanUseLocalMemcpy(replica) || IsHotCacheEnabled()`），这时 `--local_buffer_size` 必须非零，否则报 `INVALID_PARAMS`。

## offload 读缓冲：按批次租借的 1280 MiB

只在 `--enable_offload`（默认 false）时存在，由 `FileStorage` 持有。构造在 `src/file_storage.cpp`：`AlignedClientBufferAllocator::create(config.local_buffer_size, protocol)`，大小向上对齐到 4096 后用 `posix_memalign` 分配并清零（`src/aligned_client_buffer.cpp`）；虽然名字不同，它继承了 `ClientBufferAllocator` 的外部内存构造函数，切分算法仍是 `OffsetAllocator`。默认大小 1280 MiB（`include/storage_backend.h`）。

它以 `remote_accessible=true` 注册（`FileStorage::RegisterLocalMemory`），注释写得很直白：这块缓冲承载 SSD offload 的读结果，远端靠 RDMA READ 来取，所以必须带 rkey；`remote_accessible=false` 的话 rkey 数组是空的，远端读会报 "No rkey for MR access"。

### 批次租约

`AllocateBatch`（`src/file_storage.cpp`）的流程：

1. 租约时间 `lease_timeout = now + client_buffer_gc_ttl_ms`，默认 5000 ms（`include/storage_backend.h`）；
2. 逐个对象检查：`sizes[i]` 为负或大于 `local_buffer_size` 直接 `INVALID_PARAMS`；
3. 申请大小：io_uring 模式下是 `align_up(data_size, 4096) + 2 * 4096`，否则 `max(data_size, 1)`；
4. `allocator.allocate(alloc_size)`，失败就先做一次内联 GC 回收已过期的 batch 再重试（只对默认分配器、只重试一次），仍失败返回 `BUFFER_OVERFLOW`。

```mermaid
sequenceDiagram
    participant C as 调用方
    participant RPC as batch_get_offload_object
    participant FS as FileStorage
    participant GC as GC 线程
    C->>RPC: keys 与 sizes
    RPC->>FS: BatchGet
    FS->>FS: AllocateBatch 分配一段连续空间 租约 now + ttl
    FS->>FS: 从盘读入该段空间
    FS-->>RPC: batch_id 指针 endpoint ttl
    RPC-->>C: 指针与 endpoint
    C->>C: 通过 transfer engine RDMA READ 拉走数据
    C->>RPC: release_offload_buffer
    RPC->>FS: ReleaseBuffer 立即释放
    GC->>FS: 每秒扫描 回收租约过期的 batch
```

读方通过 `batch_get_offload_object` 拿到 batch_id、指针、`client_->GetSegmentEndpoint()` 和 ttl，用 transfer engine 把数据拉走，再调 `release_offload_buffer` 触发 `ReleaseBuffer` 提前释放；不调也行，GC 线程 `ClientBufferGCThreadFunc` 每 `client_buffer_gc_interval_seconds`（默认 1 s）扫一遍，回收租约过期的 batch。同一分配器还被 `ProcessPromotionTasks`（提升路径）复用：`AllocateBatch` 一段新空间，把盘上对象读进来，再经 TE 写进新的内存副本。

## 零碎小池

**PinnedBufferPool**（`include/pinned_buffer_pool.h`，header-only）。进程里有两个实例，`Client` 和 `FileStorage` 各一个。`Acquire` 先在缓存里 first-fit 找一个够大的 pinned buffer，找不到再 `AllocNew`（调 accelerator 的 `AllocatePinnedHost`，失败回退到 `new char[]`）；最多缓存 32 个（`kDefaultMaxPoolSize`）。不注册给 TE。用在三处：offload 对象的设备到主机搬运（`FileStorage::OffloadObjects`）、`PutToLocalFile` 里的设备内存 slice、对象校验和的 D2H 分块缓冲（`ComputeObjectChecksumForSlices`，每块 8 MiB）。

**pinned restore arena**（`FileStorage` 构造函数）。默认 0 即不开，需设置 `MC_STORE_PINNED_RESTORE_ARENA_SIZE_BYTES`；io_uring 模式下禁用，且要求 `CanUseLocalMemcpy(client->GetSegmentEndpoint())` 为真。内存来自 `PinnedBufferPool::AllocatePinned`，上面盖一个外部内存构造的 `ClientBufferAllocator`，不注册给 TE。只在 `LoadBatch(..., prefer_pinned=true)` 时优先使用，`BUFFER_OVERFLOW` 时回退到普通 offload 读缓冲。

**`PutToLocalFile` 的 `std::string`**（`src/client_service.cpp`）。`Client` 持有 `storage_backend_`（由 master 下发的 storage config 创建）时，本地盘副本走这条写路径：`value.reserve(total_size)` 后把各 slice 追加进去（设备内存的 slice 先经 pinned buffer D2H），再交给写线程池落盘。一次整对象的 CPU 拷贝，瞬时存在。

**MmapArena**（`src/utils.cpp`、`src/mmap_arena.cpp`）。进程级的 mmap bump 分配器，gflag 默认 `mmap_arena_pool_size = 8 GiB` 但 `use_mmap_arena_allocator = false`，还要设 `MC_MMAP_ARENA_POOL_SIZE` 才真正启用。池大小向上对齐到 2 MiB（分配本身按 64 字节对齐）、`mmap(MAP_POPULATE)`、`madvise(MADV_DONTFORK)`，分配是 CAS 递增游标，只增不减。启用后所有 `allocate_buffer_mmap_memory` 的调用方（hugepage 路径的全局 segment 和本地 buffer）都从它这里拿内存。

**`cudaHostRegister` pin**（`RealClient::TryPinStoreSegment`）。不分配新内存，只是给全局 segment 的页做 pin，配额 `MC_STORE_PIN_MEMORY_MAX_BYTES`（未设或为 0 即关闭），`USE_CUDA` 构建下用 `cudaHostRegister`；若释放时 `cudaHostUnregister` 失败，这段内存会被故意泄漏不再复用（`setup_segment_memory_must_leak_`）。

## 注册给 transfer engine 时到底发生了什么

上面每一块都绕不开 `registerLocalMemory`，这里统一说清楚。`TransferEngine::registerLocalMemory` 转到 `TransferEngineImpl::registerLocalMemory`（`mooncake-transfer-engine/src/transfer_engine_impl.cpp`）：先做地址区间预留，与已注册区域重叠就返回 `ERR_ADDRESS_OVERLAPPED`，然后扇出到所有 transport。

RDMA transport（`mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp`）对每个 HCA context：

- 访问权限是 `LOCAL_WRITE`，仅当 `remote_accessible` 时再加 `REMOTE_WRITE | REMOTE_READ`（开启 relaxed ordering 时另加 `IBV_ACCESS_RELAXED_ORDERING`）——这就是表里「远端可访问」那一列的实际含义；
- 按 `max_mr_size` 分块注册，默认 1 TiB 所以实际只有一块；长度不小于 4 GiB（且 CPU 核数不少于 4）的区域在注册前会预触摸页；
- 最终调 `ibv_reg_mr(pd_, addr, length, access)`（`mooncake-transfer-engine/src/transport/rdma_transport/rdma_context.cpp`；GPU 构建下 dmabuf 内存走 `ibv_reg_dmabuf_mr`），每个 context 记一份 `BufferDesc`：`lkey` 总是填，`rkey` 只在 `remote_accessible` 时填；
- 每块都会 `addLocalMemoryBuffer` 加进本机 `SegmentDesc`，`update_metadata` 为真时再 `updateLocalSegmentDesc` 发布出去。所以 `remote_accessible=false` 的块并非「不在描述里」，而是「在描述里但没有 rkey」，远端拿到地址也无法 RDMA 访问。

TCP transport 的 `registerLocalMemory` 只记元数据（`mooncake-transfer-engine/src/transport/tcp_transport/tcp_transport.cpp`，`remote_accessible` 参数直接忽略），没有内核对象。至于 PD、CQ（`max_cqe` 默认 4096，`mooncake-transfer-engine/include/config.h`）、QP 这些，是 TE 在 `init` 时按 HCA 创建的，与具体哪块内存无关。

## 配置项速查

| 配置 | 默认 | 说明 |
|---|---|---|
| `--global_segment_size` | `4 GB` | 贡献给集群的 DRAM 大小（`src/real_client_main.cpp`） |
| `--local_buffer_size` | `0` | 本地中转 buffer 大小，0 表示不开启 |
| `--enable_offload` | `false` | 是否构造 `FileStorage` 及其读缓冲 |
| `MC_STORE_USE_HUGEPAGE` | 未设 | 设置后全局 segment / 本地 buffer 走 hugepage mmap |
| `MC_STORE_HUGEPAGE_SIZE` | 2 MB | hugepage 页大小，接受 2MB / 1GB，其他值回退 2MB |
| `MC_STORE_PIN_MEMORY_MAX_BYTES` | 关闭 | `cudaHostRegister` pin 配额 |
| `MC_STORE_LOCAL_HOT_CACHE_SIZE` | 0（关闭） | hot cache 总大小，单位字节 |
| `MC_STORE_LOCAL_HOT_BLOCK_SIZE` | 16 MiB | hot cache block 大小 |
| `MC_STORE_LOCAL_HOT_CACHE_USE_SHM` | 关闭 | `"1"` 时用 memfd，dummy 可映射 |
| `MC_STORE_LOCAL_HOT_ADMISSION_THRESHOLD` | 2 | 准入阈值，范围 1..255 |
| `MC_DUMMY_CLIENT_TTL_SEC` | 10 | dummy 多久不 ping 就解除映射 |
| `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` | 1280 MiB | offload 读缓冲大小 |
| `MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS` | 5000 | batch 租约时长 |
| `MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_INTERVAL_SECONDS` | 1 | GC 线程扫描间隔 |
| `MC_STORE_PINNED_RESTORE_ARENA_SIZE_BYTES` | 0 | pinned restore arena 大小 |
| `MC_MMAP_ARENA_POOL_SIZE` / `MC_DISABLE_MMAP_ARENA` | 关闭 | 启用 / 禁用 MmapArena（`src/utils.cpp`） |
| `MC_STORE_MEMCPY` | 自动：仅 TCP-only 开启 | 是否允许同进程副本走本地 memcpy（`src/transfer_task.cpp`） |

一个容易踩的差异：Python 侧 `MooncakeConfig` 的默认值是全局 segment 3.125 GiB、本地 buffer 1 GiB，和二进制 gflag 的 `4 GB` / `0` 并不相同（部署文档 MooncakeConfig 一节有写）。裸起 `mooncake_client` 二进制时要自己核对。

## 使用中要注意的点

- **`--local_buffer_size` 默认是 0。** 二进制默认不开本地中转 buffer，此时所有依赖它的路径（by-value put/get、GPU 目标读、盘 / DFS 读的中转）都会以 `INVALID_PARAMS` 失败。只有 dummy 路径不受影响。如果你的用法需要 real client 自己中转，必须显式给大小。
- **每个 dummy 一个 local buffer，内存属于 dummy。** 重复注册返回 `OBJECT_ALREADY_EXISTS`；dummy 超过 TTL 不 ping，real client 会 unmap 并销毁分配器，之后任何持有的指针都失效。
- **hot cache 的几条硬约束。** 开启对象校验和时 hot cache 被强制关闭；超过 block 大小的 slice 不会进入；RDMA 协议下（`MC_STORE_MEMCPY` 未设）命中不是 memcpy，而是把 READ 提交给 transfer engine；开启后 GPU 目标读会额外经过本地中转 buffer，`--local_buffer_size` 必须非零。
- **offload 读缓冲是租约制，不是引用计数。** 返回的指针默认只有 5 s 租约，读方要在这个时间内读走并显式 release；读慢了数据可能已被回收复用。单个对象大于缓冲总大小会直接报 `INVALID_PARAMS`。
- **hugepage 开关不负责预留。** `MC_STORE_USE_HUGEPAGE` 只是让 `allocate_buffer_mmap_memory` 走 `mmap` 并按 `MC_STORE_HUGEPAGE_SIZE` 加 `MAP_HUGETLB`；NUMA 分段路径只在 rdma 协议且网卡跨多个 NUMA 节点时生效。
- **全局 segment 不是本地 pool。** offset 由 master 决定，client 不切分；默认分配路径是 16 MiB 对齐的 `aligned_alloc`，小于 16 MiB 的段会被拒绝。
- **MR 注册有重叠检查，大段会预触摸。** 同一区间重复注册返回 `ERR_ADDRESS_OVERLAPPED`；不小于 4 GiB 的区域注册时会预触摸页，启动时那段 CPU 占用是正常现象。
