---
title: Mooncake Store Dummy Client 与 Real Client 架构梳理：挂载、心跳、数据通路与多实例共存
date: 2026-12-01 10:00:00 +0800
categories: [mooncake系列]
tags: [mooncake系列]
---

## 简介

Mooncake Store 的常规用法是让推理引擎（vLLM / SGLang）进程自己内嵌一个完整的 `Client`：自己持有 mount 到集群的内存段、自己跑 transfer engine、自己管 RDMA。这套路径成熟，但代价是每个引擎进程都要背上一整套「重装备」——RDMA 上下文、元数据连接、mount 流、心跳线程，而且引擎一崩，这个进程贡献的 segment 和注册的内存也跟着没了。

Dummy / Real 模式把这两件事拆开了：推理引擎里只留一个轻薄的 **DummyClient**，真正的存储资源（`Client` + transfer engine）搬进一个独立的常驻进程 **RealClient**（二进制名 `mooncake_client`），一台机器跑一个。引擎进程通过本机 RPC 把请求交给它，数据则通过 **memfd 共享内存**直接进出引擎进程的地址空间，中间不需要把 KV 搬进 RealClient 自己的缓冲区。部署文档里这叫「Method C — Resource-owning Real Client」（`docs/source/deployment/mooncake-store-deployment-guide.md:1070-1099`），SGLang 那边叫 `standalone_storage`。

两种模式的差别一眼看清：

| 维度 | 内嵌模式 | Dummy / Real 模式 |
|---|---|---|
| 存储资源归属 | 每个推理进程自己持有 segment、transfer engine | `mooncake_client` 进程持有，推理进程零 RDMA |
| 到 master 的连接 | 每个推理进程一条 | 每台机器一条 |
| 引擎重启 | segment / mount / 注册内存随之销毁重建 | real 不受影响，热缓存与 MR 都保留 |
| 数据进出引擎 | transfer engine 直接读写引擎的显存 / 内存 | 经共享 memfd 页 + 指针翻译，仍然零拷贝 |
| 多进程共享一台机器 | 各自为政 | 多个 dummy 挂到同一个 real，共享一份热缓存 |
| 代价 | — | 多一跳本机 RPC；多一套心跳 TTL；共享锁与单线程 UDS 的争用 |

整篇文章围绕三个问题展开：dummy 是怎么「挂」到 real 上的；两边的心跳和生命周期怎么管；推理引擎的读写到底传的是地址还是数据。最后专门讲**多个 dummy 挂到一个 real 上会发生什么**——哪些是每个 dummy 独占的、哪些是大家共享的、会在哪里互相踩脚。

文中代码位置均相对 `mooncake-store/`，行号以写作时的 `kvcache-v0.3.13.post1-stable` 分支为准。

## 整体结构：两条通道 + 一块共享内存

先把全局画出来：

```text
推理引擎进程（DummyClient）                          mooncake_client 进程（RealClient）
┌───────────────────────────────┐                  ┌──────────────────────────────────┐
│ DummyClient : PyClient        │  coro_rpc / TCP  │ RealClient                       │
│  client_id_ = 随机 UUID        │ ───────────────▶ │  *_dummy_helper / ping / ...     │
│                               │  KV 请求 + 心跳   │  shm_contexts_[client_id]         │
│ ShmHelper（memfd 段）          │                  │   ├─ mapped_shms[]（mmap 同一 fd）│
│  ├─ KV 池段（mem pool）        │  UDS（只传 fd）   │   ├─ client_buffer_allocator     │
│  └─ local buffer 段（中转区）   │ ◀──────────────▶ │   └─ active_handles              │
│                               │                  │                                  │
│ hot_cache_base_（只读 mmap）   │                  │ Client（StoreClient）──▶ master   │
│ ping_thread_（每 1s）          │                  │   └─ transfer engine ──▶ peers   │
└──────────────┬────────────────┘                  └───────────────┬──────────────────┘
               │         数据真正走的路：同一份 memfd 物理页          │
               └───────────────────────────────────────────────────┘
```

三个通道各司其职，**职责边界非常清楚：TCP 走请求，UDS 走文件描述符，数据走共享内存**。

### TCP：所有 KV 请求和心跳

DummyClient 自己不实现任何存储逻辑，所有 API 最终都收敛到模板函数 `invoke_rpc` / `invoke_batch_rpc`（`src/dummy_client.cpp:196-270`）：从一个进程级的 coro_rpc 客户端连接池里拿连接，`send_request` 到 real，`syncAwait` 结果。real 侧的全部 RPC 入口在 `src/real_client_main.cpp:43-112` 的 `RegisterClientRpcService` 里一次性注册，命名很有规律：给 dummy 用的都带 `_dummy_helper` 或 `_internal` 后缀。

服务端是 `coro_rpc::coro_rpc_server server(FLAGS_threads, FLAGS_port, rpc_bind_host)`（`real_client_main.cpp:160`），端口默认 50052，**线程数默认 1**——这个默认值在后文讲多 dummy 时会反复出现。

一个细节：`invoke_rpc` 在 `connected_ == false` 时会直接拒绝请求返回 `RPC_FAIL`（`dummy_client.cpp:200-205`），只有白名单里的几个方法例外（`can_invoke_when_disconnected`，177-194）：`ping`、`service_ready_internal`、`is_shm_mapped_internal` 和 Ascend 的两个 shm 方法。也就是说断连期间**只有心跳和重注册能发出去**，业务请求一律快速失败，不会堆积在连接池里。

### UDS：只传 fd，不传数据

Unix domain socket 上只有两种请求（`include/pyclient.h:26-27`）：

- `IPC_SHM_REGISTER`：dummy 把自己的 memfd 段的 fd 交给 real（SCM_RIGHTS），附带 `ShmRegisterRequest{client_id, dummy_base_addr, shm_size, device_id, is_local_buffer}`（`pyclient.h:119-127`）；
- `IPC_SHM_FD_REQUEST`：dummy 向 real 要一个 fd，目前**只支持** `SHM_SEG_HOT_CACHE`（`pyclient.h:30-32`），也就是 real 的热缓存段。

socket 名字的解析顺序（`src/uds_transport.cpp:173-179`）：显式参数 → 环境变量 `MOONCAKE_IPC_SOCKET_PATH` → 默认 `@mooncake_client_<port>.sock`。注意默认值以 `@` 开头，是 **abstract socket**，只在同一个 network namespace 内可见；dummy 和 real 跑在不同 pod 里时必须传一个以 `/` 开头的文件系统路径（`real_client_main.cpp:23-28`、`mooncake-integration/store/store_py.cpp:2291-2295`），real 会把它 `chmod 0666`，访问控制交给父目录权限（`uds_transport.cpp:376-387`）。

acceptor 的实现要记住两个数字：`listen(fd, 5)`（`uds_transport.cpp:390`）和**单线程 accept 循环、一次只同步处理一个连接**（`acceptLoop`，423-445）。注册内存是个慢操作，而所有 dummy 的注册都排这一条队。

### 共享内存：数据真正走的路

`ShmHelper` 用 `memfd_create` 创建匿名段并 `mmap` 到自己进程（`include/shm_helper.h:12-20`）。fd 经 UDS 交给 real 后，real 也 `mmap` 同一个 fd——两个进程的虚拟地址不同，背后是**同一份物理页**。于是 dummy 进程里 KV 池的地址，在 real 进程里只差一个常量偏移：

```text
shm_addr_offset = real 侧映射地址 − dummy 侧映射地址
real_ptr        = dummy_ptr + shm_addr_offset
```

这个偏移在注册时算好存在 `MappedShm::shm_addr_offset` 里（`include/real_client.h:950-963`），之后所有地址翻译都是一次加法。transfer engine 之所以能直接对这块内存做 RDMA / 本地 memcpy，是因为 real 注册时顺手对它调了 `RegisterLocalMemory`。

## 挂载：setup_dummy 做了什么

Python 侧的入口是 `store.setup_dummy(mem_pool_size, local_buffer_size, server_address, ipc_socket_path)`（`store_py.cpp:2273-2295`），C++ 侧是 `DummyClient::setup_dummy`（`dummy_client.cpp:478-562`）。按顺序做了六件事。

### 第一步：建立 RPC 连接

`connect(server_address)`（`dummy_client.cpp:307-326`）创建（或复用）到 real 的客户端连接池，然后调一次 `service_ready_internal`——这是个空实现，直接 `return {}`（`real_client.h:577`），存在的意义就是「pool 没有原生的连通性检查，拿一次 RPC 当探活」。成功后 `connected_ = true`。

### 第二步：分配 local buffer

`shm_helper_->allocate(local_buffer_size)`（`dummy_client.cpp:517`）创建一个 memfd 段作为 **local buffer**。它是 real 替这个 dummy 中转数据的地方：按值写时 real 把 RPC 载荷拷进来，`get_buffer` 时 real 在里面替你分配。每个 dummy 一块，大小由 dummy 自己定。

### 第三步：把 fd 交给 real

`register_shm_via_ipc(seg, is_local=true)`（`dummy_client.cpp:422-476`）：连 UDS → 发请求类型 → `sendFd(fd, &req)` 把 fd 和 `ShmRegisterRequest` 一起发出去 → 阻塞等一个 int 状态码。

real 侧 `handle_ipc_shm_register`（`src/real_client.cpp:6853-6868`）收下后调 `map_shm_internal_with_device`（`real_client.cpp:2440-2530`），这是挂载的核心：

1. **拿 `dummy_client_mutex_` 的独占锁**（2449）——注意是独占，后面会讲它意味着什么；
2. 幂等检查：同一 `client_id` 下已有相同 `dummy_base_addr` 的映射，直接关掉新 fd 返回成功（2452-2462），所以重连时重复注册是安全的；
3. `mmap(nullptr, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)`（2479-2480），然后关 fd；
4. 算出 `shm_addr_offset = shm_buffer − dummy_base_addr`（2495-2496）；
5. 取出 `shm_contexts_[client_id]`（2501）——**每个 dummy 一个 context**；
6. `client_->RegisterLocalMemory(shm_buffer, shm_size, kWildcardLocation, false, true)`（2504-2505），把这块内存注册进 transfer engine。这一步对大段内存是**秒级慢操作**，而且全程持着第 1 步的独占锁；
7. 如果 `is_local_buffer`，在这块内存上建一个 `ClientBufferAllocator`（2513-2522，`include/client_buffer.h:35-37` 的共享内存版 `create`），一个 dummy 只允许一个，再来一个报 `OBJECT_ALREADY_EXISTS`；
8. 塞进 `context.mapped_shms`，清掉这个 client 的过期标记 `clear_expired_dummy_marker`（2524-2525）。

### 第四步：顺手要一份热缓存

`request_hot_cache_fd()`（`dummy_client.cpp:1690-1741`）是 best-effort 的：走 UDS 发 `IPC_SHM_FD_REQUEST`，real 校验 `client_id` 确实已注册（`real_client.cpp:6883-6891`）、热缓存已开启，然后把它自己 `LocalHotCache` 的 memfd fd 发回来（6906-6907）。dummy 收到后 `mmap(nullptr, shm_size, PROT_READ, MAP_SHARED, fd, 0)`（1728）——**只读映射**，`hot_cache_base_` 就指向它。real 没开热缓存时这一步失败只打一条 INFO，不影响挂载。

### 第五步：KV 池怎么进来

`setup_dummy` 的 `mem_pool_size` 参数并不在这里注册。引擎通过 `alloc_from_mem_pool(size)`（`dummy_client.cpp:831`）从 `ShmHelper` 里分配 KV 池段，这同样是 memfd。它到 real 的注册是**惰性**的：引擎调 `register_buffer(buffer, size)`（`dummy_client.cpp:730-790`）时，要求 `buffer` 恰好是某个段的基地址、`size` 恰好等于整段大小（hugepage 模式下向上对齐，766-778），如果该段还没注册（`!shm->registered`）就调 `register_shm_via_ipc(shm, shm->is_local)`——这里 `is_local=false`，所以 real 不会为它建 allocator，只做 mmap + 注册 MR（781-787）。

换句话说，**整段注册、整段使用**：dummy 不会把 KV 池的子区间一块块报给 real，real 也不关心引擎在段内怎么切页。

### 第六步：起心跳线程

`ping_thread_ = std::thread(...)`（`dummy_client.cpp:559-560`），细节下一节。

### 挂完之后的世界

```text
dummy 进程 VA                     同一份 memfd 物理页              real 进程 VA
0x7f20_0000_0000 ──┬────────────▶ ┌────────────────────┐ ◀────────────┬── 0x7f3a_0000_0000
   KV 池段          │              │  memfd: kv_pool    │              │    mapped_shms[0]
                   │              └────────────────────┘              │    offset = +0x1a0_0000_0000
0x7f18_0000_0000 ──┼────────────▶ ┌────────────────────┐ ◀────────────┼── 0x7f38_0000_0000
   local buffer    │              │  memfd: local_buf  │              │    mapped_shms[1] + allocator
                   │              └────────────────────┘              │
hot_cache_base_ ───┼── 只读 ────▶ ┌────────────────────┐ ◀── real 创建 ─┘   LocalHotCache
                   └───────────── │  memfd: hot cache  │
                                  └────────────────────┘
```

地址翻译的代码很短：`map_dummy_range_in_shm`（`real_client.cpp:449-467`）先做一遍严格的区间检查（`dummy_addr` 必须落在 `[dummy_base_addr, dummy_base_addr + shm_size)` 内，`offset`、`size` 不能越界，还要防加法溢出），然后 `out_real = dummy_addr + shm_addr_offset + offset`。`map_dummy_buffer_to_real`（469-493）在外面套了一个 `last_hit_shm` 缓存——批量请求里的地址往往集中在同一段，先试上次命中的段。`map_dummy_addrs_to_real_ptrs`（508-541）对一批地址循环翻译，**任何一个落在所有已映射段之外，整批返回 `DUMMY_BUFFER_NOT_MAPPED`**（531-535）。

> Ascend 走的是另一套变体 `register_ascend_shm`（`dummy_client.cpp:328-420`）：设备内存用 `aclrtIpcMemGetExportKey` 导出 IPC key 交给 real（`ascend_ipc_shm_internal`）；主机内存在非 fabric 模式下和 CUDA 路径一样走 memfd，fabric 模式下导出 VMM handle（`ascend_shm_internal`）。翻译逻辑相同，这里不展开。

## 心跳与生命周期：两级心跳 + TTL 自愈

这套架构里有两级完全独立的心跳，而且共用同一个枚举 `ClientStatus{UNDEFINED, OK, NEED_REMOUNT}`（`include/types.h:482-485`），读代码时要注意 `NEED_REMOUNT` 在两级里含义不同。

### 第一级：dummy → real，每秒一次

`ping_thread_main`（`dummy_client.cpp:1578-1681`）是个极简状态机：

- 每 1000ms 发一次 `RealClient::ping(client_id_)`；返回 `OK` 就继续睡；
- **任何一次非 OK**（RPC 失败、`UNDEFINED`、`NEED_REMOUNT`）都算失败，`max_ping_fail_count = 1`，立刻 `connected_ = false`，进入重连循环；
- 重连循环做的事很直接：**把 `shm_helper_->get_shms()` 里所有 `registered` 的段全部重新 `register_shm_via_ipc` 一遍**（1613-1634，Ascend 模式还包括注册过的设备 buffer），然后再 ping 一次，`OK` 则 `connected_ = true` 跳出；否则睡 2000ms 再来。

real 侧的 `ping`（`real_client.cpp:6663-6695`）只有三步：持 `dummy_client_mutex_` **共享锁**；把 `client_->is_ping_healthy()` 翻译成 `OK` / `UNDEFINED`；如果本 client 没有任何 shm context 但在 `expired_dummy_clients_` 里，改返回 `NEED_REMOUNT`（6679-6685）。最后把 `client_id` push 进一个 128K 容量的 lockfree 队列（6687-6693，队列定义在 `real_client.h:1062-1065`），返回 `PingResponse{view_version_, client_status}`。

### 第二级：real → master，每秒一次

`Client::StorageHeartbeatThreadMain`（`src/client_service.cpp:5061+`）：每 1000ms ping master，连续 3 次失败后按模式重连——HA 模式读最新 view 切 leader（5207-5237），非 HA 直接 `Connect` 原地址（5239-5257）。master 回 `NEED_REMOUNT` 时异步跑一次 `ReMountSegment` 并重新发布 segment 描述（5147-5151）。

它对 dummy 的唯一影响是 `is_ping_healthy()`（`client_service.h:733`）——就是读一下 `last_ping_success_`。所以 **master 挂了，所有 dummy 的 ping 都会拿到 `UNDEFINED`，集体进入重连循环**，尽管 dummy 和 real 之间的链路完全正常。这是设计上的「级联」：real 不健康，dummy 就不该继续发请求。

### TTL 监控线程：按 client_id 分别计账

`dummy_client_monitor_func`（`real_client.cpp:6709-6788`）在所有模式下都会启动（`start_dummy_client_monitor`，6790-6804，注释写明「Start client monitor thread in all modes so TTL/heartbeat works」）。每 1000ms（`kDummyClientMonitorSleepMs`）做四件事：

1. 把 ping 队列里的 id 全部取出，`client_ttl[id] = now + TTL`（6717-6722）。TTL 默认 10 秒（`DEFAULT_CLIENT_LIVE_TTL_SEC`，`types.h:96`），可用 `MC_DUMMY_CLIENT_TTL_SEC` 覆盖（`real_client.h:1072-1084`）；
2. 扫出已过期的 id（6726-6740），打一条 WARNING：`action=dummy_client_expired ... note=unmapping shm, dummy will be asked to re-register on its next ping`；
3. 对每个过期 id 调 `unmap_shm_internal(client_id)`（6755-6764）——**只动这一个 dummy 的 context**：reset 它的 allocator，对它每一段 `client_->unregisterLocalMemory(shm_buffer, true)` 再 `munmap`，最后从 `shm_contexts_` 里擦掉（`real_client.cpp:2532-2563`）；
4. 把它记进 `expired_dummy_clients_[id] = now`（6766-6770）。这个标记会一直留到同一个 id 再次映射或显式注销；只有永远不再回来的 dummy 才会在 `kExpiredDummyMarkerMaxAge = 24h` 后被清理（6774-6782，`real_client.h:1052-1054`）。

同时更新三个指标（`include/client_metric.h:1313-1325`）：`mooncake_client_dummy_clients`（存活 dummy 数）、`mooncake_client_dummy_expired_total`、`mooncake_client_shm_not_mapped_total`。

### 自愈闭环

把上面几段串起来，一个 dummy 被判定过期后的恢复路径是：

```text
monitor: TTL 到期 ──▶ unmap_shm_internal(id) ──▶ expired_dummy_clients_[id]=now
                                                      │
dummy:  业务请求 ──▶ shm_contexts_ 查不到 ──▶ DUMMY_BUFFER_NOT_MAPPED（记 shm_not_mapped_total）
dummy:  下一次 ping ──▶ 无 context 且在 expired 集合 ──▶ NEED_REMOUNT
dummy:  ping_thread 把非 OK 当失败 ──▶ connected_=false ──▶ 重注册所有段（UDS）
real:   map_shm_internal_with_device ──▶ clear_expired_dummy_marker ──▶ 下一次 ping OK
```

还有一个 dummy 侧的小补丁值得知道（`mark_shms_unregistered`，`dummy_client.cpp:698-728`）：批量操作失败拿到 `DUMMY_BUFFER_NOT_MAPPED` 时，把本地 `shm->registered` 标志清掉。原因是 monitor 的 TTL 驱逐对 dummy 是「看不见」的——它本地的标志还写着已注册，下一次 `register_buffer` 会变成静默 no-op（`dummy_client.cpp:781`）。清掉之后，下一次 `register_buffer` 才会真正重发 fd。

对外暴露的健康状态 `health_check()`（`dummy_client.cpp:1683-1688`）只有三档：没起心跳线程 → `HC_NOT_INITIALIZED`；`connected_` 或 `last_ping_healthy_` 任一为假 → `HC_MASTER_UNREACHABLE`；否则 `HC_HEALTHY`（`pyclient.h:38-41`）。

## 数据面：传地址还是传数据

这是最常被问到的问题。答案取决于走哪个 API：**写有两套，读只有一套**。

### 写路径一：按值，RPC 里是数据

`put(key, span)` / `put_batch` / `put_parts`（`dummy_client.cpp:841-877`）的参数是 `std::span<const char>`，字节直接序列化进 coro_rpc 的请求体走 TCP。real 侧 `put_dummy_helper`（`real_client.cpp:2003-2016`）持共享锁、按 `client_id` 找到 context，然后调 `put_internal`（1957-2001）：

```cpp
auto alloc_result = client_buffer_allocator->allocate(value.size_bytes());   // 在这个 dummy 的 local buffer 里分配
auto scatter_result = gather_maybe_device_to_host(
    buffer_handle.ptr(), value.data(), value.size_bytes(), "put:" + key);   // 唯一一次拷贝
std::vector<Slice> slices = split_into_slices(buffer_handle);
auto put_result = client_->Put(key, slices, config);                        // 零拷贝交给 transfer engine
```

注意 `client_buffer_allocator` 是**这个 dummy 的** local buffer 的 allocator（挂载时第七步建的那个），不是 real 的私有内存。所以按值写的完整代价是：TCP 一跳（引擎 → real）+ 一次 memcpy（RPC 收包缓冲区 → 共享 memfd 页）+ 之后的 RDMA / 落盘。另外这段 memcpy 是在 RPC 处理线程上同步执行的，没有像 `batch_get_into` 那样被 post 到工作池。

### 写路径二：按地址，RPC 里是 `uint64_t`

`upsert_from`（`dummy_client.cpp:888`）、`batch_put_from`（1274-1316）、`put_from`（1318）的 RPC 载荷只有 `reinterpret_cast<uint64_t>(buffer)` 和 `size`。real 侧 `batch_put_from_dummy_helper`（`real_client.cpp:4236-4269`）持共享锁 → `map_dummy_addrs_to_real_ptrs` 翻译 → `batch_put_from_internal(keys, real_ptrs, sizes, config)` → `client_->BatchPutFrom`。**real 侧没有任何数据拷贝**，transfer engine 直接从共享页读。前提是 buffer 落在已注册的段里，否则整批 `DUMMY_BUFFER_NOT_MAPPED`。

### 读路径：只有地址语义

`DummyClient` 根本没有按值的 `get`，所有读 API 都是「把数据放到我给的 / 我拿到的地址上」：

- **`get_buffer(key)`**（`dummy_client.cpp:1033-1076`）先试热缓存：RPC `acquire_hot_cache(key)` 拿到 `(offset, size)`，直接 `hot_cache_base_ + offset` 包成 `BufferHandle`，析构时 RPC `release_hot_cache`（1047-1056）。**命中热缓存时连数据的 RPC 都没有**，就是一次本进程内存读。未命中则 RPC `acquire_buffer_dummy`（`real_client.cpp:3071-3101`）：real 用**这个 dummy 的** allocator 调 `get_buffer_internal`，数据传进 local buffer，再把 real 地址减去 `shm_addr_offset` 换算回 dummy 地址返回；句柄存进 `context.active_handles[dummy_addr]`（`real_client.h:965-973`）保活，直到 dummy 的 `BufferHandle` 析构触发 `release_buffer_dummy`（3103-3113）把句柄擦掉、内存归还 allocator。
- **`get_into(key, buffer, size)`**（`dummy_client.cpp:1171-1208）/ **`batch_get_into`**（1324-1373）：用户给 buffer，RPC 带 `buf_addr`。real 侧 `batch_get_into_dummy_helper`（`real_client.cpp:4828-4889`）先持共享锁翻译地址，然后把 `batch_get_into_internal` **`coro_io::post` 到工作线程池**，锁用 `shared_ptr<shared_lock>` 带进 worker 持有到最后——注释写得很直白：「may block on offload RPC + SSD I/O ... so the coro_rpc IO thread stays free for ping」（4854-4855）。

### 传输层怎么用这个指针

`src/transfer_task.cpp` 里 `submitTransferEngineOperation`（1275-1312）把 slice 指针原样交给 transfer engine：`request.source = static_cast<char*>(slice.ptr)`（1303），opcode 是 READ 还是 WRITE 都一样——`source` 永远是本地地址。`selectStrategy`（1481-1487）决定走哪条：目标 endpoint 是本进程且开了 memcpy → `LOCAL_MEMCPY`（`canUseLocalMemcpy`，1489-1493），否则 `TRANSFER_ENGINE`。盘副本走 `submitFileReadOperation`（1464-1479），直接读进 slice。

GPU 显存有一条旁路：`batch_put_from` 和 `get_into` 开头都先 `try_export_cuda_ipc_buffers`（`dummy_client.cpp:1175`、1274+），命中就改发 `CudaIpcReadRequest / CudaIpcWriteRequest`，RPC 载荷是 IPC handle 而不是指针；real 用 `CudaIpcBufferMapping::Open` 把显存映射进自己进程（`real_client.cpp:4978`），同样零拷贝、不经 shm 翻译。

### 一张表总结

| 调用 | RPC 载荷 | real 侧拷贝 | 数据落点 |
|---|---|---|---|
| `put(key, bytes)` | 数据 | 1 次 memcpy，进该 dummy 的 local buffer | 共享 memfd 页 → RDMA / 盘 |
| `*_from(key, buffer)` | 地址 | 无 | transfer engine 直接读共享页 / GPU 显存 |
| `get_buffer(key)` | key | 无 | 热缓存只读页，或 dummy 自己的 local buffer |
| `get_into(key, buffer)` | 地址 | 无 | 直接写进用户 buffer |

给推理引擎的选型建议就一句：KV 已经在 `alloc_from_mem_pool` 分配的池里，就用 `*_from` / `get_into`；只有零散的小 metadata 才值得走按值 `put`。

## 多 dummy 对一 real client

这是 Dummy / Real 模式最有意思的部分。官方文档的拓扑是**每台机器一个 real client**（`docs/source/deployment/ssd/ssd-offload.md:371`：「Each machine requires its own real client process」），而一台机器上跑多个引擎进程是常态——llm-d 把它部署成 DaemonSet 的 `standalone-store` 模式，「vLLM ranks are pure requesters」（`docs/source/deployment/kubernetes-deployment-guide/llm-d-integration.md:26-33`）；SGLang 的 `standalone_storage` 同样是连到本机的 real client（`docs/source/deployment/integrations/sglang/hicache-integration-v1.md:242-323`，「Must be running locally」）。所以这不是「能不能」的问题，而是**设计目标**。仓库里也有专门的测试 `mooncake-wheel/tests/test_multi_dummy_clients.py`：两个进程各自 `setup_dummy` 到同一个 `127.0.0.1:50052`，client1 写 key1，client2 轮询看到后读、重写、删，再写 key2 让 client1 做同样的事——断言的是**跨 dummy 的对象可见性和数据正确性**。

```text
             ┌──────────────┐  TCP+UDS   ┌──────────────┐  TCP+UDS   ┌──────────────┐
             │ Dummy A      │ ─────────▶ │              │ ◀───────── │ Dummy B      │
             │ id=UUID_A    │            │  RealClient  │            │ id=UUID_B    │
             │ KV池A + 中转A │            │  一个 Client  │            │ KV池B + 中转B │
             └──────────────┘            │  一个 TE      │            └──────────────┘
             ┌──────────────┐            │  一个热缓存   │            ┌──────────────┐
             │ Dummy C      │ ─────────▶ │  一把全局锁   │ ◀───────── │ Dummy D      │
             │ id=UUID_C    │            │  一个 UDS 线程│            │ ...          │
             └──────────────┘            └──────┬───────┘            └──────────────┘
                                                ▼
                                              master
```

### 代码里所有状态都按 client_id 分桶

`DummyClient` 构造时 `client_id_(generate_uuid())`（`dummy_client.cpp:272-279`），每个实例一个随机 UUID，real 侧**所有**跟 dummy 相关的状态都以它为 key：

- `shm_contexts_ : unordered_map<UUID, ShmContext>`（`real_client.h:974-975`）——每个 dummy 一个 `ShmContext{mapped_shms, client_buffer_allocator, active_handles}`（965-973）；
- `client_ttl : unordered_map<UUID, time_point>`（`real_client.cpp:6710-6712`）——每个 dummy 一个独立的 TTL 截止时间；
- `expired_dummy_clients_`（`real_client.h:1049-1051`）——每个 dummy 一个过期标记；
- RPC 载荷里每个 `*_dummy_helper` 都带 `client_id` 参数，第一个动作就是 `shm_contexts_.find(client_id)`。

### 每个 dummy 独占什么

| 资源 | 归属 | 说明 |
|---|---|---|
| `client_id` | 每 dummy | 构造时随机 UUID |
| `ShmContext` | 每 dummy | 映射表、allocator、句柄表都在里面 |
| memfd 段（KV 池 + local buffer） | 每 dummy | real 侧各自 mmap + 注册 MR，互不可见 |
| 按值写的中转区 | 每 dummy | 从自己的 `client_buffer_allocator` 分配，A 的按值写不会挤占 B 的 local buffer |
| `get_buffer` 句柄 | 每 dummy | `active_handles` 按 dummy 地址索引，释放只找自己的 context |
| TTL 与过期标记 | 每 dummy | 一个 dummy 过期只 unmap 它自己的 context，其他 dummy 的映射原封不动 |
| `register_buffer` 注册的显存 | 每 dummy | 重连时各自重注册 |

所以**单个引擎进程崩溃或被杀，对其他 dummy 是透明的**：real 在 TTL 到期后 unmap 它的 context（`unmap_shm_internal` 只按 `client_id` 索引），它的 memfd 物理页随进程退出释放；其余 dummy 的请求路径不经过任何被改动的状态。引擎正常退出时 `~DummyClient → tearDownAll → unregister_shm`（`dummy_client.cpp:281`、564-600、619-630）会主动 RPC `unmap_shm_internal(client_id)`，不等 TTL。

### 所有 dummy 共享什么

- **一个 `Client`（StoreClient）。** 一条到 master 的连接、一条 mount 流、一个 key 空间和副本视图。这是「A 写 B 读」天然可见的原因——它们本来就是同一个 client。反过来，**任何一个 dummy 的 `remove` / `remove_all` / `remove_by_regex` 对所有 dummy 生效**，key 空间没有按 dummy 隔离。
- **一个 transfer engine。** RDMA QP、全部 MR、以及 `--global_segment_size` 定义的这台机器对集群的贡献额度，与 dummy 数量无关。
- **一个热缓存，这是多 dummy 最实在的收益。** `LocalHotCache` 由 real 的 `Client` 创建（`client_service.cpp:5395-5454`），`MC_STORE_LOCAL_HOT_CACHE_SIZE` 开启，`MC_STORE_LOCAL_HOT_CACHE_USE_SHM=1` 时用 memfd 分配。所有 dummy 通过 `handle_ipc_shm_fd_request` 拿到的是**同一个 fd**（`real_client.cpp:6906-6907`），各自只读 mmap。任一 dummy 写入的热 key，经 real 的 `Client` 填充后，其他 dummy 的 `get_buffer` 命中时就是一次本进程内存读——没有 RPC 载荷、没有 RDMA。块由 `HotMemBlock::ref_count` 钉住直到 `release_hot_cache`（`include/local_hot_cache.h:35-42`、96、103），准入靠 CountMinSketch 计数（`MC_STORE_LOCAL_HOT_ADMISSION_THRESHOLD`，默认 2，`client_service.cpp:5454-5460`），「热」是**全机口径**而不是单进程口径。N 个引擎共享一份热 KV，比各自内嵌模式各存一份省得多。
- **一把 `dummy_client_mutex_`、一个 UDS acceptor 线程、一个 coro_rpc 服务（`--threads` 默认 1）、一个 `coro_io` 工作池、一个监控线程、一个 ping 队列。** 这些是下一节的主角。

### 会咋样：争用点与故障域

**1. 全局锁 + 大段注册 = 心跳饥饿，这是已经被实测验证过的坑。**

`map_shm_internal_with_device` 在 2449 行拿的是 `dummy_client_mutex_` 的**独占锁**，并且一直持有到 `RegisterLocalMemory` 返回（2504）。而 `ping()` 在 6664 行要的是**共享锁**。`std::shared_mutex` 下这两者互斥，于是：dummy A 注册一个大段期间，**所有** dummy 的 ping 都被卡住；一旦卡的时间超过 TTL（默认 10s），监控线程把它们全部判过期。源码注释把这件事记录得很清楚（`real_client.h:1066-1071`）：

> registering a large pool segment (~20s per 192GB) monopolizes the single-threaded UDS channel and starves other clients' pings past the hardcoded 10s TTL, so the monitor silently evicts their segments.

注释给的两个因素要分开理解：真正卡住 ping 的是独占锁；单线程 UDS 则让多个 dummy 的注册排成一条队、首尾相接，把锁被持有的窗口拉得更长。注释给的解法是 `MC_DUMMY_CLIENT_TTL_SEC` 调大 TTL——这是治标，让被卡的 ping 在 TTL 内等到锁释放；治本要让注册不持全局锁，当前分支还没做。`unmap_shm_internal`（2534）和 `unregister_shm_buffer_internal`（2840）同样在独占锁内调 `unregisterLocalMemory`，过期清理时也会短暂卡住所有人。

**2. UDS 单线程串行，backlog 只有 5。**

所有 dummy 的段注册和热缓存 fd 请求都走 `acceptLoop` 这一个线程，一次只处理一个连接（`uds_transport.cpp:423-445`）。N 个 dummy × 每个若干段 + 一次热缓存请求，严格串行；整机引擎重启时最后一个 dummy 要等前面全部完成。`listen(fd, 5)`（390）意味着排队中的连接超过 backlog 后新的 `connect()` 可能被拒，dummy 侧表现为 `register_shm_via_ipc` 失败、`setup_dummy` 返回 -1 或重连循环多转几圈。

**3. RPC 处理线程默认 1，按值写的 memcpy 在这根线程上。**

`coro_rpc_server(FLAGS_threads, ...)` 默认 1 个线程（`real_client_main.cpp:31`、160），所有 dummy 的 RPC handler 共享它。按值写的 `put_internal` 在 handler 里同步做 memcpy；只有 `batch_get_into` 和 offload 读被 post 到工作池（4854-4855、7025-7027）。一个 dummy 发大对象按值写，其他 dummy 的请求（包括 ping）都排在它后面——再叠加 TTL，就是第 1 条的翻版。

**4. 监控线程每秒 O(N) 扫描，过期清理也持独占锁。**

`client_ttl` 全表扫描本身不贵，但过期后的 `unmap_shm_internal` 要对那个 dummy 的每一段调 `unregisterLocalMemory`，全程独占锁。第 1 条触发时往往是一批 dummy 同时过期，unmap 一个接一个，全局停顿被拉长。

**5. 故障域：real 是整机单点，恢复时有二次风暴的风险。**

real 进程崩了，所有 dummy 的 ping 同时失败、同时进入 2s 重连循环；real 回来后 N 个 dummy 同时涌向那一个 UDS 线程重注册所有段，每次注册又持独占锁——先注册完的 dummy 开始 ping，被后面还在注册的 dummy 的独占锁卡住，**可能**再来一波 TTL 过期。反过来对 master 而言只看到一台机器的 client 掉线，而不是 N 个，这是共享带来的好处。单个 dummy 崩溃则完全不影响别人（见上一小节）。

**6. 内存和注册开销随 N 线性增长。**

每个 dummy 的 KV 池 + local buffer 都要在 real 里 mmap 并 `RegisterLocalMemory`，real 的地址空间、MR 数量和锁页数都是 Σ(所有 dummy 的段)。`global_segment_size` 是这台机器贡献给集群的额度，跟 N 无关，但 real 自己的注册负担跟 N 成正比。

**7. 没有配额，也没有隔离。**

同一个 real 下的 dummy 是同一个信任域：共享 key 空间、共享 transfer engine 带宽、共享 RPC 线程、共享热缓存 LRU。一个 dummy 的 `remove_all` 能清掉所有人的 key；一个 dummy 的高频大对象读写能挤占其他人的传输和 RPC；一个 dummy 的工作集能把别人的热 key 从 LRU 里挤出去。多租户隔离要在 real 之上做（不同 tenant 各起一个 real），而不是在一个 real 里做。

**8. 跨 pod 要换文件系统 socket。**

默认的 `@mooncake_client_<port>.sock` 是 abstract socket，只在同一个 network namespace 可见。dummy 和 real 分属不同 pod 时必须显式传 `/path` 形式的 `ipc_socket_path`（`real_client_main.cpp:23-28`、`store_py.cpp:2294-2295`），real 侧 `chmod 0666` 后靠父目录权限控制谁能连（`uds_transport.cpp:376-387`）。

### 多 dummy 部署建议

- **大 KV 池先调 `MC_DUMMY_CLIENT_TTL_SEC`**，按「最大段注册耗时 + 余量」设，别让注册期间其他 dummy 被误杀。这个变量只存在于源码，文档里没有，值得记一下。
- **错峰启动**：引擎进程分批 `setup_dummy`，或者先完成 `register_buffer` 再放流量，别让 N 个大段注册排在同一条 UDS 队列里。
- **`--threads` 按 dummy 数量调大**；大对象一律走 `*_from` / `get_into`，别让按值 memcpy 占住 RPC 线程。
- **开 `--enable_http_server`**，盯三个指标：`mooncake_client_dummy_clients` 应等于 dummy 数、`mooncake_client_dummy_expired_total` 不应增长、`mooncake_client_shm_not_mapped_total` 不应增长。后两个动说明已经发生了误驱逐。
- 同一 real 下的 dummy 视为同一信任域，需要隔离的业务分开部署 real。

## 配置项速查

| 配置 | 默认 | 说明 |
|---|---|---|
| `mooncake_client --port` | `50052` | dummy↔real 的 RPC 端口，也是默认 socket 名的组成部分 |
| `--threads` | `1` | coro_rpc 处理线程数，多 dummy 时按需调大 |
| `--ipc_socket_path` | 空 | 空 → `$MOONCAKE_IPC_SOCKET_PATH` → `@mooncake_client_<port>.sock`；跨 pod 用 `/path` |
| SGLang 侧 `MOONCAKE_STANDALONE_STORAGE=1` + `MOONCAKE_CLIENT=<real 地址>` | — | 由 SGLang 的 connector 读取，不是 Mooncake 自己的变量（`hicache-integration-v1.md:316-318`） |
| `--global_segment_size` | `4 GB` | real 贡献给集群的 segment，与 dummy 数无关 |
| `--enable_http_server` / `--http_port` | `false` / `9300` | 暴露 real 侧 `/health`、`/metrics` |
| `MC_DUMMY_CLIENT_TTL_SEC` | `10` | dummy 心跳 TTL，大段注册场景调大（`real_client.h:1072-1084`） |
| `MC_STORE_LOCAL_HOT_CACHE_SIZE` | 关闭 | 热缓存总大小，不设则热缓存关闭 |
| `MC_STORE_LOCAL_HOT_BLOCK_SIZE` | `16MB` | 热缓存块大小 |
| `MC_STORE_LOCAL_HOT_CACHE_USE_SHM` | `0` | `1` 时用 memfd，可被 dummy 只读共享 |
| `MC_STORE_LOCAL_HOT_ADMISSION_THRESHOLD` | `2` | key 被 CountMinSketch 计数达到阈值才准入热缓存 |
| `setup_dummy(mem_pool_size, ...)` | — | KV 池大小，经 `alloc_from_mem_pool` 分配、`register_buffer` 整段注册 |
| `setup_dummy(..., local_buffer_size, ...)` | — | 中转区大小，按值写和 `get_buffer` 落在这里 |

## 使用中要注意的点

1. **`NEED_REMOUNT` 有两种含义。** dummy→real 的 ping 里是「你的 shm 被我 unmap 了，去重注册」；real→master 的 ping 里是「master 重启或首次连接，去 `ReMountSegment`」。看日志时先分清是哪一级。
2. **TTL 驱逐对 dummy 是静默的。** 被驱逐的 dummy 本地仍认为段已注册，只有业务请求报 `DUMMY_BUFFER_NOT_MAPPED` 才知道；`mark_shms_unregistered` 会清本地标志让下一次 `register_buffer` 真正重发，但如果引擎从不重试 `register_buffer`，恢复就只能靠 ping 线程的重连循环。
3. **`ping()` 失败不等于网络断。** master 不可达时 real 返回 `UNDEFINED`，dummy 同样进重连循环、`connected_=false`、业务请求快速失败。排查时先看 real 的 `is_ping_healthy`，再看 real 本身活不活。
4. **按值 `put` 的落点是 dummy 自己的 local buffer。** local buffer 太小时，并发按值写会分配失败返回 `INVALID_PARAMS`（`put_internal`，1975-1980）；大对象请走 `*_from`。
5. **`register_buffer` 是整段语义。** 必须是段的基地址和整段大小，传子区间直接报错（`dummy_client.cpp:770-778`）。
6. **热缓存对 dummy 只读。** 想写热缓存只能通过 real 的 `put` 路径由 `Client` 填充；dummy 不能改 `hot_cache_base_` 指向的页。
7. **多 dummy 之间没有隔离。** 共享 key 空间、带宽、RPC 线程和热缓存 LRU；需要隔离请分 real。

## 附：关键代码位置索引

| 关注点 | 位置 |
|---|---|
| Dummy 构造 / client_id 生成 | `src/dummy_client.cpp:272-279` |
| RPC 调用封装与断连白名单 | `src/dummy_client.cpp:177-270` |
| 挂载入口 `setup_dummy` | `src/dummy_client.cpp:478-562` |
| UDS 注册 `register_shm_via_ipc` | `src/dummy_client.cpp:422-476` |
| 热缓存 fd 请求 `request_hot_cache_fd` | `src/dummy_client.cpp:1690-1741` |
| 整段注册 `register_buffer` | `src/dummy_client.cpp:730-790` |
| 心跳线程 `ping_thread_main` | `src/dummy_client.cpp:1578-1681` |
| 按值写 / 按地址写 / 读 | `src/dummy_client.cpp:841-877`、888、1171-1208、1274-1322 |
| real 侧 RPC 注册表 | `src/real_client_main.cpp:43-112` |
| real 启动参数 | `src/real_client_main.cpp:15-40` |
| 挂载核心 `map_shm_internal_with_device` | `src/real_client.cpp:2440-2530` |
| 卸载 `unmap_shm_internal` | `src/real_client.cpp:2532-2563` |
| 地址翻译 | `src/real_client.cpp:449-541` |
| `ping` | `src/real_client.cpp:6663-6695` |
| TTL 监控线程 | `src/real_client.cpp:6709-6804` |
| UDS 服务与两种请求处理 | `src/real_client.cpp:6813-6914` |
| 按值写落点 `put_internal` | `src/real_client.cpp:1957-2016` |
| `get_buffer` 的 real 侧 | `src/real_client.cpp:3040-3147` |
| 读路径 post 到工作池 | `src/real_client.cpp:4828-4889` |
| `ShmContext` / `MappedShm` / 监控成员 | `include/real_client.h:950-1085` |
| UDS socket 名解析 / acceptor | `src/uds_transport.cpp:173-179`、338-445 |
| real→master 心跳 | `src/client_service.cpp:5061-5259` |
| 热缓存初始化 | `src/client_service.cpp:5395-5454` |
| 热缓存数据结构 | `include/local_hot_cache.h` |
| 传输提交 | `src/transfer_task.cpp:1240-1345`、`1464-1493` |
| dummy 相关指标 | `include/client_metric.h:1313-1325` |
| Python 绑定 `setup_dummy` | `mooncake-integration/store/store_py.cpp:2273-2295` |
| 多 dummy 测试 | `mooncake-wheel/tests/test_multi_dummy_clients.py` |
