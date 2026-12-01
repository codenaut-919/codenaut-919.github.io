---
title: Mooncake Transfer Engine RDMA 机制梳理：数据怎么传、怎么拷贝、怎么切分
date: 2026-12-01 16:00:00 +0800
categories: [mooncake系列]
tags: [mooncake系列]
mermaid: true
---

## 简介

Mooncake Store 的一次 put / get，在 RDMA 协议下会穿过三层：Store 的 `Client`、Transfer Engine（下称 TE）的 `MultiTransport` / `RdmaTransport`，最后落到 verbs 的 `ibv_post_send`。网上讲 Mooncake 的文章很多，但「数据到底在哪儿被切、被谁拷贝、WR 长什么样」这三个问题很少有人说清楚。这篇文章沿着代码把这条路走一遍，先给结论：

| 问题 | 结论 |
|---|---|
| 谁在搬数据 | 只有**发起方**（Store client 进程）的 CPU 构造并 post work request；副本所在节点的 CPU 全程不碰 payload |
| RDMA 路径上有几次 CPU 拷贝 | **0 次**。put 用 `IBV_WR_RDMA_WRITE`，get 用 `IBV_WR_RDMA_READ`，HCA 在两端已注册内存之间直接 DMA；没有中转 buffer，经典路径里也没有 `ibv_post_recv` |
| 数据怎么切分 | **两层**。Store 层 `kMaxSliceSize = 16,777,200` 字节（一个 CacheLib slab 减 16）；TE 层每个 slice 默认 65,536 字节，并在内存注册区域边界处截断 |
| 一次 put / get 有几个请求 | 走 TE 时，put 每个 Store slice 一个 `TransferRequest`；get 常见情况下一个 `TransferRequest` 覆盖整个对象 |

代码基于 `kvcache-v0.3.13.post1-stable` 分支。Store 侧路径相对 `mooncake-store/`；TE 侧路径用 `te/` 前缀，指 `mooncake-transfer-engine/`。文中的「RDMA 路径」特指 `te/src/transport/rdma_transport/` 下的经典单边实现（`RdmaTransport` / `RdmaContext` / `RdmaEndPoint` / `WorkerPool`）；仓库里另有 `rdma_twosided`、TENT 等实现，不在本文范围。

## 全链路

```mermaid
flowchart LR
    A["DummyClient<br/>batch_put_from 或 batch_get_into<br/>Unix socket 只传地址和长度"] --> B["RealClient<br/>地址换算 split_into_slices"]
    B --> C["Client::Put / Client::Get<br/>master PutStart / Query"]
    C --> D["TransferSubmitter<br/>selectStrategy 选策略 构造 TransferRequest"]
    D --> E["TE MultiTransport<br/>按目标协议选 transport"]
    E --> F["RdmaTransport::submitTransferTask<br/>切成 64 KiB 的 Slice 绑定 lkey"]
    F --> G["WorkerPool<br/>selectPeerDevice 取 rkey 与对端 NIC 路径"]
    G --> H["RdmaEndPoint::submitPostSend<br/>一个 Slice 一个 WR"]
    H --> I["ibv_post_send"]
    I --> J["本地 HCA 直接读写远端副本内存<br/>对端 CPU 不参与"]
    J --> K["CQ 轮询 markSuccess"]
    K --> L["getTransferStatus 按计数判定完成"]
```

最左边一步值得单独说明。dummy client 的 `batch_put_from` / `batch_get_into` 发给 real client 的 Unix socket RPC 只带 `{key, buffer 地址（转成 uint64）, size}`，put 另带一份 `ReplicateConfig`；real client 用 `dummy_addr + shm_addr_offset + offset` 把地址换算成自己进程内的地址（`RealClient::map_dummy_range_in_shm`），payload 一个字节都不过 socket。这个结论只限于 `*_from` / `*_into` 这类按地址语义的接口；按值传参的 `DummyClient::put` / `put_batch` / `upsert` 会把 value 本身序列化进 RPC，由 real client 拷进共享内存。

## Store 层：对象怎么变成 slice

Store 对外的数据单位是 `Slice`（`include/types.h`）：

```cpp
struct Slice {
    void* ptr{nullptr};
    size_t size{0};
};
const static uint64_t kMinSliceSize = facebook::cachelib::Slab::kMinAllocSize;
const static uint64_t kMaxSliceSize =
    facebook::cachelib::Slab::kSize - 16;  // should be lower than limit
```

`Slab::kSize` 是 `1 << 24`，`Slab::kMinAllocSize` 是 `1 << 6`，所以 `kMaxSliceSize = 16,777,200` 字节、`kMinSliceSize = 64`。切分函数 `split_into_slices`（`src/client_buffer.cpp`）只是循环地生成 `{指针, 长度}` 对，**不拷贝任何数据**。这个上限是硬的：master 的 `PutStart` 和 `UpsertStart` 在 `memory_allocator_type_ == CACHELIB` 时会拒绝 `slice_length > kMaxSliceSize` 的请求（`src/master_service.cpp`）。

副本在远端长什么样由 descriptor 描述（`include/allocator.h`）：

```cpp
struct Descriptor {
    uint64_t size_;
    uintptr_t buffer_address_;
    std::string protocol_;
    std::string transport_endpoint_;
};
```

`AllocatedBuffer::get_descriptor`（`src/allocator.cpp`）把它填出来。master 为每个 memory replica 分配的是**一段连续内存**，分配长度是 `std::max(size, kMinSliceSize)`，也就是最小补齐到 64 字节，所以一个 replica 只有一个基址，client 只需要「基址 + 偏移」就能定位任意字节。

## 发起方编排：Put 与 Get 怎么走

### Put

`RealClient::put_from_internal`（`src/real_client.cpp`）先 `split_into_slices`，再调 `Client::Put`（`src/client_service.cpp`）：

1. 向 master 发 `PutStart`，拿到各 replica 的 descriptor；
2. 如果有 storage backend，先处理 disk replica：`PutToLocalFile`，只写一个；
3. **对每个 memory / NoF replica 顺序**调 `TransferWrite`；
4. 如果分配了 DFS replica 且其余传输都成功，再调 `WriteDfsReplicas`；
5. `DetermineFinalizeDecision` 根据汇总结果决定向 master 发 `PutEnd` 还是 `PutRevoke`。

`TransferWrite` 展开成 `TransferData`：`transfer_submitter_->submit(replica_descriptor, slices, op_code)`，然后阻塞在 `future->get()`。

### Get

`RealClient::get_into` 一路走到 `execute_ranged_read`。对于整对象读、memory replica、目标在主机内存的常见情况，`allocateSlices` 只生成**一个** slice（长度取 `buffer_descriptor.size_`，`src/client_buffer.cpp`），所以 `Client::Get` → `TransferRead` → `TransferData` 只对应一个 `TransferRequest`。

有两类例外会在 get 侧多出一次拷贝（都在 `RealClient::execute_ranged_read` 里）：目标是 GPU 内存，且不能本地 memcpy 或开了 hot cache 时，先从 `client_buffer_allocator_` 分配临时主机 buffer 读进来，再 `scatter_host_to_maybe_device`；replica 在盘上或 DFS 上时，整段读到临时 buffer 再 scatter。

### TransferSubmitter：选策略、构造请求

`TransferSubmitter::submit`（`src/transfer_task.cpp`）对 memory replica 先 `validateTransferParams`（要求 `handle.size_ == sum(slice.size)`），然后 READ 走 `submitMemoryReadOperation`，WRITE 走 `selectStrategy` 后分派。注意 `submitMemoryReadOperation` 内部同样先调 `selectStrategy`，所以 **READ 和 WRITE 都会在 `LOCAL_MEMCPY` 与 `TRANSFER_ENGINE` 之间二选一**，下一节细说。

走 TE 时的请求构造在 `submitTransferEngineOperation`（节选）：

```cpp
SegmentHandle seg = engine_.openSegment(handle.transport_endpoint_);
uint64_t base_address = static_cast<uint64_t>(handle.buffer_address_);
uint64_t offset = src_offset;

for (size_t i = 0; i < slices.size(); ++i) {
    const auto& slice = slices[i];
    if (slice.ptr == nullptr) continue;

    TransferRequest request;
    request.opcode = op_code;
    request.source = static_cast<char*>(slice.ptr);
    request.target_id = seg;
    request.target_offset = base_address + offset;
    request.length = slice.size;

    offset += slice.size;
    requests.emplace_back(request);
}
return submitTransfer(requests);
```

`submitTransfer` 为这批请求 `allocateBatchID`、`engine_.submitTransfer`，并构造一个 `TransferEngineOperationState`，它的析构函数负责 `freeBatchID`（`include/transfer_task.h`）。等待在 `wait_for_completion`：超时 60 秒，从 state 构造时开始计；默认构建下是一个**没有 sleep 的 busy-poll**，反复调 `check_task_status`；只有打开 cmake 选项 `USE_EVENT_DRIVEN_COMPLETION`（默认 OFF，`mooncake-common/common.cmake`）才会改成在 `BatchDesc` 的 `completion_cv` 上等通知。

### READ 与 WRITE 的语义

`TransferRequest`（`te/include/transport/transport.h`）的 `source` 永远是**本地地址**，数据方向由 `opcode` 决定：

| opcode | `request.source`（本地，进 SGE） | `request.target_offset`（远端） | 数据方向 |
|---|---|---|---|
| `WRITE`（put） | 用户源 buffer 的各个 slice | replica 基址 + 累计偏移 | 本地内存 → 远端副本内存 |
| `READ`（get） | 用户目标 buffer | replica 基址 + 偏移 | 远端副本内存 → 本地内存 |

把一次 put 串起来：

```mermaid
sequenceDiagram
    participant R as RealClient
    participant S as TransferSubmitter
    participant T as TE
    participant W as WorkerPool
    participant H as 本地 HCA
    participant M as master
    R->>M: PutStart 带各 slice 长度
    M-->>R: replica descriptor 基址 协议 endpoint
    R->>S: submit WRITE
    S->>S: selectStrategy 选 TRANSFER_ENGINE 每个 Store slice 一个 TransferRequest
    S->>T: allocateBatchID + submitTransfer
    T->>T: 每个 request 切成 64 KiB 的 Slice 绑定 lkey
    T->>W: 按本地 HCA 分组后交给 WorkerPool
    W->>W: selectPeerDevice 取 rkey 与对端 NIC 路径
    W->>H: ibv_post_send RDMA_WRITE
    H->>H: DMA 读本地内存 写远端副本内存
    H-->>W: CQE
    W->>W: markSuccess 计数加一
    R->>R: busy-poll getTransferStatus 直到全部完成
    R->>M: PutEnd
```

## 策略选择：走 TE 还是本地 memcpy

`selectStrategy` 只看一件事：`canUseLocalMemcpy(handle.transport_endpoint_)` 是否为真。它的定义是：

```cpp
bool TransferSubmitter::canUseLocalMemcpy(const std::string& endpoint) const {
    return memcpy_enabled_ &&
           (isSameProcessEndpoint(endpoint, local_hostname_) ||
            isSameProcessEndpoint(endpoint, local_endpoint_));
}
```

`isSameProcessEndpoint` 要求 endpoint 字符串与 `local_hostname_` 或 `local_endpoint_`（构造时取 `engine.getLocalIpAndPort()`）**完全相等**，代码注释写得很直白：「Same host is not enough: two processes on the same host share an IP but have distinct virtual address spaces, so a memcpy on a peer process's address would segfault」。所以同一台机器上的另一个进程不算本地。

`memcpy_enabled_` 在构造函数里解析 `MC_STORE_MEMCPY`：未设置时取 `engine_.isTcpOnly()`，而 `isTcpOnly` 的实现是「`transport_map_` 里只有 `tcp` 这一个 transport」；注释给出的理由是「TCP-only environment: enable memcpy (avoids TCP loopback overhead)」和「RDMA/other transports: disable memcpy (RDMA is more efficient)」。设置了的话，`false` / `0` / `no` / `off` 关闭，`true` / `1` / `yes` / `on` 打开，其他值打一条 warning 后按打开处理。

把这些拼起来：**RDMA 协议下，即使副本就在本进程的 segment 里，默认也走 TE 的 loopback RDMA**，而不是 `memcpy`；READ 也一样，因为 `submitMemoryReadOperation` 走的是同一个 `selectStrategy`。hot cache 命中是同一回事：`RedirectToHotCache` 只把 descriptor 的 `transport_endpoint_` 改写为 `local_hostname_`（P2P 握手模式下是 `GetTransportEndpoint()`）、`buffer_address_` 改写为本机 block 地址，之后的 `TransferRead` 照常经过 `selectStrategy`。想让它走 memcpy，显式设 `MC_STORE_MEMCPY=1`。

真开了 memcpy 时（`appendMemcpyOperations`），READ 是 `slice.ptr ← base_address + offset`，WRITE 反过来，每个 Store slice 一个 `MemcpyOperation`，交给 `MemcpyWorkerPool` 的工作线程执行：两侧都是主机内存就 `std::memcpy`，任一侧是设备内存则改用 accelerator 的 `Copy`。另外 `submit_batch` 只在 WRITE 时才考虑 memcpy，READ 一律走 TE。

## TE 层：64 KiB 的切分规则

TE 默认 `slice_size = 65536`、`fragment_limit = 16384`（`te/include/config.h`）。注意 `MC_FRAGMENT_RATIO` 是个**除数**，`fragment_limit = slice_size / ratio`；值不合法时退回 `slice_size / 4`（`te/src/config.cpp`）。

切分算法在 `SliceLengthCalculator`（`te/src/transport/rdma_transport/rdma_transport.cpp`，节选）：

```cpp
inline size_t calculate(uint64_t offset) {
    const size_t remaining = request.length - offset;
    size_t slice_length =
        remaining <= block_size + fragment_size ? remaining : block_size;

    const uint64_t src_rem = bytesUntilBufferEnd(
        local_desc, reinterpret_cast<uint64_t>(request.source) + offset,
        false, &src_buffer_idx);
    if (src_rem > 0)
        slice_length = std::min<uint64_t>(slice_length, src_rem);

    const uint64_t tgt_rem = bytesUntilBufferEnd(
        target_desc, request.target_offset + offset, true, &tgt_buffer_idx);
    if (tgt_rem > 0)
        slice_length = std::min<uint64_t>(slice_length, tgt_rem);

    return slice_length;
}
```

规则按顺序是：

1. 默认取 `block_size`（64 KiB）；如果剩余不超过 `block_size + fragment_size`（81,920 字节），就一次拿完——这是尾部合并，避免末尾多出一个小 WR；
2. 不能越过本地已注册 buffer 的末端：`bytesUntilBufferEnd` 在本地 `SegmentDesc` 的 `buffers` 里找到包含 `source + offset` 的那块，取到块末尾的剩余字节数做上限；
3. 不能越过远端已注册 buffer 的末端，对 `target_offset + offset` 做同样的事，只是远端只认带 rkey 的 buffer。文件里的注释写的是「avoid multi-MR WRs」。

从 offset 0 顺序切，**不按 MTU 或页对齐**，一个 slice 就是最多 64 KiB 的任意字节区间，它同时也是每个 WR 完成计数的单位。

`RdmaTransport::submitTransferTask` 对每个 `TransferRequest` 执行这套切分：

- `kSubmitWatermark = max_wr * num_qp_per_ep`，默认 512；
- 先用 `selectDevice` 按 `request.source` 和 `request.length` 为**整个 request** 选一次本地 buffer 和 HCA；选不到就留空，后面逐 slice 再选；
- 每个 slice 记下 `source_addr`、`length`、`opcode`、`dest_addr = target_offset + offset`、`retry_cnt`、`max_retry_cnt`；
- 本地 lkey 取 `buffers[buffer_id].lkey[device_id]`；一路都找不到包含源地址的已注册 buffer 或可用 HCA，就直接返回 `AddressNotRegistered`，把这个 task 和后面没开始的 task 都标成失败；
- slice 按本地 HCA（context）分组，累计新分配的 slice 数到达 512 时就把各组的 slice 分别交给对应 context 的 `submitPostSend`，循环结束再交一次剩余的。

以 100 MB（104,857,600 字节）的对象为例，假设两端都不跨注册区域边界：

```mermaid
flowchart TB
    O["对象 100 MB 共 104,857,600 字节"] --> S1["Store 层 split_into_slices<br/>kMaxSliceSize 16,777,200"]
    S1 --> A["6 个 slice 每个 16,777,200 字节"]
    S1 --> B["1 个 slice 4,194,400 字节"]
    A --> T1["TE 层 每个 request<br/>255 个 65,536 + 1 个 65,520 共 256 个 WR"]
    B --> T2["TE 层<br/>63 个 65,536 + 1 个 65,632 共 64 个 WR"]
    T1 --> W["合计每个 replica 1,600 个 WR<br/>RDMA_WRITE 或 RDMA_READ"]
    T2 --> W
```

两个尾部都小于 81,920，所以都被合并成一个 WR。put 时这 1,600 个 WR 分属 7 个 `TransferRequest`，get 时属于同一个 `TransferRequest`。

## 设备与连接：选 HCA、握手、建 QP

**transport 装不装。** `TransferEngineImpl::init`（`te/src/transfer_engine_impl.cpp`）：`hca_list` 非空且没设 `MC_FORCE_TCP`，或者设了 `MC_FORCE_HCA`，就安装 `autoDiscoverTransport()` 返回的 transport——依次判断 barex、efa、`rdma_twosided`，默认是 `rdma`；否则只装 tcp。每个请求由 `MultiTransport::selectTransport` 按目标 segment 公布的 `protocol` 选 transport（`te/src/multi_transport.cpp`）。

**本地 HCA 怎么选。** `RdmaTransport::selectDevice` 找到包含源地址的 buffer，解析出 location，再交给 `Topology::selectDevice(location, retry_count)`（`te/src/topology.cpp`）：

- `retry_count == 0`：在该 location 的 `preferred_hca`（为空则 `avail_hca`）里**随机**选一个，随机数来自 `SimpleRandom::Get().next()`；设了 `MC_PATH_ROUNDROBIN` 则改用 `thread_local` 计数器做线程级轮询；
- `retry_count > 0`：取 `(retry_count - 1) % (preferred_hca.size() + avail_hca.size())`，也就是确定性地遍历 preferred 拼上 avail 的列表，所以重试会换一张卡。

这条路径上没有基于负载的均衡。

**对端信息从哪来。** 每个 segment 在元数据里发布 `SegmentDesc`（`te/include/transfer_metadata.h`），包含 `protocol`、`devices[]` 和 `buffers[]`，每个 `BufferDesc` 带 `addr` / `length` 以及按设备索引的 `lkey[]` / `rkey[]`。`openSegment` 把 segment 名解析成 `SegmentID`。远端 rkey 完全是从对端公布的 `SegmentDesc` 里查出来的，TE 没有「注册远端内存」这种 API。

**握手与 endpoint 状态。** `HandShakeDesc` 带的是 `local_nic_path` / `local_lid` / `local_gid` / `peer_nic_path` / `qp_num[]`，外加 `ready_ack` / `ready_ack_supported`。它不走 RDMA：`TransferMetadata::sendHandshake` 先从元数据里查到对端的 ip 和 rpc 端口（`RpcMetaDesc`），再交给 handshake plugin，默认实现是用 `SOCK_STREAM` 建 TCP 连接把 JSON 发过去（`te/src/transfer_metadata_plugin.cpp`）。endpoint 的状态机是 `INITIALIZING → UNCONNECTED → CONNECTING → CONNECTED_WAIT_READY_ACK → CONNECTED`（外加 `DESTROYING` / `DESTROYED`，`te/include/transport/rdma_transport/rdma_endpoint.h`）。主动方 `setupConnectionsByActive` 填好本地 `HandShakeDesc`、发 RPC、拿对端 gid / lid / qp_num 去建 QP，对端支持 ready ack 时先停在 `CONNECTED_WAIT_READY_ACK`，收到 ack 才置 `CONNECTED`。只有 `CONNECTED` 才能 post（`readyToSend`）。

**QP 长什么样。** endpoint 由 endpoint store 调 `RdmaEndPoint::construct` 创建，参数直接取自配置：`num_qp_per_ep`（默认 2 个 QP）、`max_sge`（4）、`max_wr`（256）、`max_inline`（64）；`qp_type = IBV_QPT_RC`，`sq_sig_all = false`。`doSetupConnection`（`te/src/transport/rdma_transport/rdma_endpoint.cpp`）里 QP 从 RESET → INIT（`qp_access_flags = LOCAL_WRITE | REMOTE_READ | REMOTE_WRITE | REMOTE_ATOMIC`）→ RTR（`path_mtu` 取本地端口 `activeMTU()` 与 `MC_MTU` 中较小者，不看对端；`hop_limit = 16`，`max_dest_rd_atomic = 16`，`min_rnr_timer = 12`）→ RTS（`timeout = 14`，`retry_cnt = 7`，`rnr_retry = 7`，`max_rd_atomic = 16`）。每个 HCA 在初始化时 `ibv_alloc_pd`、`ibv_create_cq`（`max_cqe` 默认 4096）并建一个 `WorkerPool`（`te/src/transport/rdma_transport/rdma_context.cpp`）。

内存注册时的访问权限在 `RdmaTransport::registerLocalMemory`：基础是 `IBV_ACCESS_LOCAL_WRITE`，`remote_accessible` 为真时再加上 `REMOTE_WRITE | REMOTE_READ`。

## Post 路径：从 Slice 到 Work Request

每个 HCA 有 `workers_per_ctx` 个工作线程（默认 2，`te/src/transport/rdma_transport/worker_pool.cpp`）。角色是写死的：`workerCanPoll` 要求「只有 1 个线程，或者是 0 号线程」，`workerCanPost` 要求「只有 1 个线程，或者不是 0 号线程」。所以默认 2 个线程时，0 号**只轮询 CQ**，1 号**只 post**；配成 1 个线程时它两样都干。`transferWorker` 发现没有待处理 slice 也没有在途 WR 时，空闲超过 100 ms 就 `cond_var_.wait_for` 1 秒，否则自旋。

post 分三步：

1. **`WorkerPool::submitPostSend`**：对每个 slice 调 `selectPeerDevice`，在对端 `SegmentDesc` 里按 `dest_addr` 选出对端 HCA 和 buffer；第一次失败会强制刷新一次 segment 描述再试，还不行就 `markFailed`。然后取 `dest_rkey = buffers[buffer_id].rkey[device_id]`，拼出对端 NIC 路径 `MakeNicPath(nicPathServerName, devices[device_id].name)`；如果这条 rail 正处于暂停状态，就换一张可用的对端卡，都没有则 `markFailed`；最后按 `shard_id = (target_id * 10007 + device_id) % kShardCount`（`kShardCount = 8`）入队。
2. **`performPostSend`**：`context_.endpoint(peer_nic_path)` → 没连上就 `setupConnectionsByActive` → 等 `readyToSend`（ready ack 超时则标记 rail 失败、删 endpoint）→ 把 endpoint 写进 slice → `endpoint->submitPostSend`。
3. **`RdmaEndPoint::submitPostSend`**：先算节流额度，`cq_remaining = max_cqe - cq_outstanding`，每个 QP `qp_avail = max_wr_depth - wr_depth`，把 slice 列表平均分摊到各个 QP 上；然后每个 slice 生成一个 WR（节选，省略了 `memset`、`wr.next` 串联和 slice 状态更新）：

```cpp
auto &sge = sge_list[i];
sge.addr = (uint64_t)slice->source_addr;
sge.length = slice->length;
sge.lkey = slice->rdma.source_lkey;

auto &wr = wr_list[i];
wr.wr_id = (uint64_t)slice;
wr.opcode = slice->opcode == Transport::TransferRequest::READ
                ? IBV_WR_RDMA_READ
                : IBV_WR_RDMA_WRITE;
wr.num_sge = 1;
wr.sg_list = &sge;
wr.send_flags = IBV_SEND_SIGNALED;
wr.wr.rdma.remote_addr = slice->rdma.dest_addr;
wr.wr.rdma.rkey = slice->rdma.dest_rkey;
```

最后每个 QP 调一次 `ibv_post_send`，从 `bad_wr` 开始的 slice 进失败列表重试。要点：**一个 slice 一个 WR、一个 SGE、总是 signaled**，`wr_id` 直接存 slice 指针。整个 `te/src/transport/rdma_transport/` 目录里只有这一处 `ibv_post_send`，而且没有任何 `ibv_post_recv`；`rdma_twosided` 和 TENT 是另外的实现，有各自的 post recv / send。

节流上限由此而来：每个对端 endpoint 在每张本地 HCA 上最多 512 个在途 WR（2 QP × 256），同时受每 HCA 4096 个 CQE 的约束，这个 CQ 额度由该 HCA 上所有 endpoint 共用。

## 完成与重试

**完成。** `RdmaContext::poll` 一次最多 `ibv_poll_cq` 64 个 CQE（`kPollCount`）。`performPollCq` 用 `wr_id` 找回 slice，`IBV_WC_SUCCESS` 时 `finalize_slice(slice, true)` → `markSuccess`（`te/include/transport/transport.h`）：`transferred_bytes += length`、`success_slice_count++`；失败则 `markFailed` 让 `failed_slice_count++`。同一轮里还会递减 CQ 的 `cq_outstanding` 和各 QP 的 `wr_depth`。`RdmaTransport::getTransferStatus`（节选）：

```cpp
if (success_slice_count + failed_slice_count == task.slice_count) {
    if (failed_slice_count)
        status.s = TransferStatusEnum::FAILED;
    else
        status.s = TransferStatusEnum::COMPLETED;
    task.is_finished = true;
} else {
    status.s = TransferStatusEnum::WAITING;
}
```

Store 侧 `check_task_status` 对每个 task 调一次 `getTransferStatus`，注释写明要等**全部** task 到终态才设结果，即使中间有的已经失败。

**重试。** `shouldRetrySlice` 是 `++retry_cnt; return retry_cnt < max_retry_cnt`，`max_retry_cnt` 默认 9（`MC_RETRY_CNT`）。失败分类在 `performPollCq` 里：

- `IBV_WC_WR_FLUSH_ERR` 单独处理：注释说明它是 QP 进入 ERR 态时硬件丢弃 WR 的产物，不算真正的网络错误，不触发 rail 失败处理，只在重试额度内重新分发；
- 本地错误用 `isLocalWcFailure` 判断（`LOC_LEN_ERR` / `LOC_QP_OP_ERR` / `LOC_PROT_ERR` 等）。本地错误的 slice 进 `local_failed_slice_list`，交给 `tryHandoffToAnotherLocalWorker`：注释写明「Local failover changes only the source RNIC. Keep target_id, peer_nic_path, dest_addr, and dest_rkey intact; only replace source_lkey」——换一张本地 HCA，替换 `source_lkey`，把 `endpoint` 置空、`ts` 清零，交给另一个 context 的 worker pool；没有其他可用本地 HCA 就直接 `markFailed`；
- 远端侧错误保持本地 context 不变、换对端 rail：有可用替代 rail 时 `markRailFailed(path, true)` 立即暂停这条 rail，然后 `redispatch`。`redispatch` 重新走一遍 `selectPeerDevice`，并把 `slice->rdma.retry_cnt` 当 `retry_count` 传进去，所以会按上面说的确定性规则选到列表里的下一张卡。

`markRailFailed` 的暂停不是一次就触发：`immediate_pause` 为真时直接把错误计数拉到阈值 `kRailErrorThreshold`（5）；否则累加计数，5 秒窗口（`kRailErrorWindowNs`）内累计到 5 次才暂停，暂停时长 `MC_RDMA_RAIL_PAUSE_SECONDS` 默认 30 秒。重试耗尽则 `markFailed`，task 变成 `FAILED`，整个 batch 失败。

## TCP 与本地拷贝，顺带一说

TCP transport 的切分简单得多（`te/src/transport/tcp_transport/`）：`prepareTransfer` 给每个 `TransferRequest` 生成**一个** slice，长度就是 `request.length`；一个 asio 线程（`TcpTransport::worker` 跑 `io_context.run()`）；每个 peer 默认 4 条连接 lane（`MC_TCP_LANES_PER_PEER`，上限 16）。数据按 `MC_TCP_SLICE_SIZE`（默认 64 KiB）的 chunk 传输：地址是主机内存时，asio 直接在用户 buffer 上 `async_write` / `async_read`，没有用户态中转 buffer；地址是设备内存时，先 `new char[buffer_size]` 开一块临时 buffer，再用 `cudaMemcpy` 在设备和临时 buffer 之间倒一手（`tcp_transport_session_impl.h`）。

Store 的 `protocol` 默认是 `"tcp"`（`include/types.h` 的 `DEFAULT_PROTOCOL`）；要用 RDMA 得显式指定，并且 TE 装上了 RDMA transport。

## 配置项速查

TE 侧大部分环境变量在 `te/src/config.cpp` 解析；`MC_TE_FILTERS`、`MC_PATH_ROUNDROBIN` 在 `te/src/topology.cpp`，`MC_FORCE_TCP` / `MC_FORCE_HCA` / `MC_CUSTOM_TOPO_JSON` 在 `te/src/transfer_engine_impl.cpp` 里直接读，`MC_TCP_LANES_PER_PEER` / `MC_TCP_SLICE_SIZE` 在 TCP transport 内部解析。下面是和数据路径直接相关的子集：

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `MC_SLICE_SIZE` | 65536 | TE slice 即 WR 的大小 |
| `MC_FRAGMENT_RATIO` | 未设，`fragment_limit` 为 16384 | 尾部合并窗口，`fragment_limit = slice_size / ratio` |
| `MC_NUM_QP_PER_EP` | 2 | 每个 endpoint 的 QP 数 |
| `MC_MAX_WR` | 256 | 每个 QP 的发送队列深度 |
| `MC_MAX_SGE` | 4 | 每个 WR 的最大 SGE（实际只用 1） |
| `MC_MAX_INLINE` | 64 | 内联数据上限 |
| `MC_MAX_CQE_PER_CTX` | 4096 | 每个 HCA 的 CQ 大小 |
| `MC_WORKERS_PER_CTX` | 2（1 到 8） | 每个 HCA 的工作线程数 |
| `MC_RETRY_CNT` | 9 | slice 重试次数 |
| `MC_MAX_MR_SIZE` | 1 TiB | 注册分块大小 |
| `MC_MTU` | 4096 | 路径 MTU 上限，只接受 512 / 1024 / 2048 / 4096 |
| `MC_HANDSHAKE_PORT` | 12001 | 握手守护进程的默认端口 |
| `MC_RDMA_RAIL_PAUSE_SECONDS` | 30 | rail 失败后的暂停时长 |
| `MC_SLICE_TIMEOUT` | -1，关闭 | 单 slice 超时 |
| `MC_PATH_ROUNDROBIN` | 随机 | 设为 1 或 true 时按线程轮询选 HCA |
| `MC_TE_FILTERS` | 全部 | HCA 白名单 |
| `MC_CUSTOM_TOPO_JSON` | 自动发现 | 拓扑文件 |
| `MC_FORCE_TCP` / `MC_FORCE_HCA` | 未设 | 强制 TCP / 强制装 RDMA |
| `MC_DISABLE_METACACHE` | 缓存开启 | 关闭 segment 描述缓存 |
| `MC_ENDPOINT_STORE_TYPE` | SIEVE | endpoint 缓存淘汰策略 |
| `MC_TCP_LANES_PER_PEER` | 4 | TCP 每 peer 连接数 |
| `MC_TCP_SLICE_SIZE` | 65536 | TCP chunk 大小 |
| `MC_STORE_MEMCPY`（Store 侧） | `isTcpOnly()` | 是否允许同进程副本走本地 memcpy |

## 使用中要注意的点

- **零拷贝有前提。** 源和目标都必须是已注册的内存。目标是 GPU 内存且不能本地 memcpy、replica 在盘上或 DFS 上、或者开了 hot cache 后的 GPU 读，都会在 `RealClient::execute_ranged_read` 里多一次主机侧中转。
- **WR 粒度固定 64 KiB，不合并。** `num_sge` 永远是 1，100 MB 就是 1,600 个 WR。想减少 WR 数量只能调大 `MC_SLICE_SIZE`，同时要留意 `MC_MAX_WR × MC_NUM_QP_PER_EP` 这个 512 的在途上限。
- **完成靠 busy-poll。** 默认构建下 Store 侧等待完成是没有 sleep 的自旋（最多 60 秒），HCA 侧还有两个线程在轮询和 post。高并发下这是实实在在的 CPU 开销。
- **同进程副本默认也不走 memcpy。** `isSameProcessEndpoint` 要求 endpoint 完全相等，而且 RDMA 下 `MC_STORE_MEMCPY` 默认关闭，READ 和 WRITE 一视同仁。hot cache 命中后同样经过 `selectStrategy`：默认是 READ 提交给 TE、目标 segment 是本进程自己；设了 `MC_STORE_MEMCPY=1` 才是 memcpy。
- **对端必须以远端可访问的方式注册。** 经典路径没有 `ibv_post_recv`，远端 CPU 对这次传输毫无感知，全靠对端 segment 注册时带上 `REMOTE_READ | REMOTE_WRITE` 并公布 rkey。
- **本地 HCA 是随机选的。** 没有负载感知，多卡环境下的流量分布靠概率；重试时才会按 `retry_cnt` 确定性地换卡。
- **一个 slice 失败，整个请求就失败。** `getTransferStatus` 里只要有失败的 slice，task 就是 `FAILED`；Store 侧等所有 task 终态后，这次 put / get 以失败收场。重试是 TE 在 slice 级别内部做的，耗尽之后才向上报失败。
- **`path_mtu` 不看对端。** RTR 阶段只用本地端口 `activeMTU()` 和 `MC_MTU`，两端端口 MTU 不一致时这里不会自动取小。
