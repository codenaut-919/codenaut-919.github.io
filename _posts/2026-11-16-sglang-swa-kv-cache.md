---
title: SGLang SWA KV Cache 设计详解：与 Full KV Cache 的对比
date: 2026-11-16 10:00:00 +0800
categories: [大模型相关杂记]
tags: [大模型相关杂记]
---

## 简介

越来越多的模型采用 **全局注意力（Full Attention）+ 滑动窗口注意力（Sliding Window Attention, SWA）** 的混合结构，例如 Gemma2/3/4、GPT-OSS、Llama4（chunked attention）、MiMo-V2、Step3.5、DeepSeek-V4 等。SWA 层只看最近 `window` 个 token，理论上它的 KV 只需保留一个窗口。但如果直接复用 Full Attention 的 KV Cache 设计，每个 SWA 层仍会为整条序列保存 KV，显存浪费很大。

SGLang 为此实现了一套 **Hybrid SWA KV Cache**：Full 层和 SWA 层各用一个独立的 KV 池，用一张索引映射表把两者串起来，再在分配器、调度器、Radix Cache、Attention 后端和 HiCache 各环节加入"窗口"语义。本文基于 SGLang 源码（`python/sglang/srt/` 下），先对比 Full KV Cache 与 SWA KV Cache，再逐层拆解 SWA 的设计细节。

文中代码位置均相对 `python/sglang/srt/`，行号以写作时的 main 分支为准。

## 背景：Full Attention 与 SWA

对第 `t` 个 token：

- **Full Attention**：attend 到 `[0, t]` 的全部 token，KV 必须完整保留，显存随序列长度线性增长。
- **SWA**：只 attend 到 `[t - window, t]`，更早的 KV 不会再被读，可以释放。

混合模型通常按固定模式交错。以 Gemma3 为例，每 6 层中 5 层 SWA、1 层 Full；Llama4 是每 4 层中 3 层 chunked（`(i+1) % 4 != 0` 视为 SWA）、1 层 Full。SWA 层占多数，因此 **SWA 层的 KV 能否只保留一个窗口，决定了这类模型能撑多长的上下文、多大的并发**。

窗口语义有一个细节：HF config 的 `sliding_window` 是包含当前 token 的长度，SGLang 的模型实现里通常传 `config.sliding_window - 1` 给 `RadixAttention.sliding_window_size`（如 `models/gemma3_causal.py:62-65`、`models/gpt_oss.py:129-132`）。Full 层的 `sliding_window_size = -1`，后端据此区分层类型。

## 一张表看懂对比

| 维度 | Full KV Cache | SWA KV Cache（Hybrid） |
| --- | --- | --- |
| KV 池 | 单个 `MHATokenToKVPool`（或 MLA 等），所有层同一个容量 | `SWAKVPool` 组合两个子池：`full_kv_pool`（容量 `size`）+ `swa_kv_pool`（容量 `size_swa`） |
| 层到 buffer 的路由 | `layer_id` 直接索引 | `layers_mapping[layer_id] -> (local_idx, is_swa)` |
| token 索引 | `req_to_token` 中的 id 即 KV 槽位 | `req_to_token` 存 Full id；SWA id 经 `full_to_swa_index_mapping` 翻译 |
| 分配器 | `TokenToKVPoolAllocator` / `PagedTokenToKVPoolAllocator` | `SWATokenToKVPoolAllocator`，内部两个子分配器同步分配 |
| 可用容量 | 空闲槽数 | `min(full_available, swa_available)` |
| 释放 | 一次释放 | 先 `free_swa`（要读映射）再 `free_full`；还可以只释放 SWA |
| 运行中的回收 | 无，请求结束才释放 | 调度器周期性释放窗口外的 SWA 槽（默认每 128 token） |
| 容量规划 | `可用显存 / (每 token 字节 × 层数)` | `swa_full_tokens_ratio`（默认 0.8）决定 SWA 池相对 Full 池的大小 |
| Prefill 预算 | 按 extend + max_new 估算 | SWA 侧只估算一个窗口：`min(extend + max_new, window)` |
| Radix Cache | 节点 value 全有或全无，路径锁到根 | Full + SWA 两个 component；SWA 可以变成 tombstone；窗口锁只锁一个窗口 |
| 前缀匹配有效性 | 任意长度前缀可复用 | 末尾连续的非 tombstone 长度必须 ≥ window |
| Attention 读 | 读 `[0, seq_len)` | SWA 层只读 `[seq_len - window, seq_len)`，并翻译到 SWA 索引空间 |
| HiCache | 一个 host 池 | 两个 host 池（`HostPoolGroup`），LOAD_BACK 时 SWA 只取一个窗口 |

## 基线：Full KV Cache 怎么工作

先回顾普通模型的 KV Cache，后面 SWA 的每个改动都是在这个基线上加东西。

**两级索引。** SGLang 用两张表管理 KV：

1. `ReqToTokenPool.req_to_token[req_pool_idx, pos]`：请求第 `pos` 个 token 对应的 KV 槽位 id。
2. `TokenToKVPool`：每层一个 `k_buffer[layer]` / `v_buffer[layer]`，形状 `[size + page_size, heads, dim]`，用槽位 id 索引（`mem_cache/memory_pool.py:2546-2617`）。多出的一个 page 用来接收 padding 的 dummy 写入，槽位 0 是 dummy 槽。

**分配器。** `TokenToKVPoolAllocator`（page_size=1）或 `PagedTokenToKVPoolAllocator`（`mem_cache/allocator/paged.py:136+`）维护空闲页列表，`alloc_extend` / `alloc_decode` 用 CUDA kernel 在 `last_loc` 所在页尾部续写或开新页。所有层共享同一组槽位 id，一个 token 分配一次。

**生命周期。** 请求运行期间，KV 只增不减；请求结束后，KV 交给 Radix Cache 作为前缀缓存，或直接释放。

**Radix Cache。** 树节点的 value 是一段槽位 id。匹配时任意长度的公共前缀都能复用。正在被请求使用的路径会做 path-lock：从节点一路到根 `lock_ref += 1`，防止被驱逐。驱逐只从叶子开始，按 LRU 进行。

**Attention 读。** 后端拿到 `req_to_token[req, 0:seq_len]` 作为 KV 索引，每一层读同样的槽位。

这个设计对 SWA 层的浪费很直接：SWA 层只需最近 `window` 个 token，却和 Full 层一样占着 `seq_len` 个槽位，而且请求不结束就不释放。

## SWA KV Cache 的整体结构

SGLang 的解法可以归纳为一句话：**Full 层和 SWA 层各用一个 KV 池，Full 池的槽位 id 作为"主 id"，SWA 池通过映射表挂在 Full id 上，SWA 槽位可以在请求运行中提前释放。**

```
req_to_token[req, pos] ──> full_id ──┬──> full_kv_pool[full_layer][full_id]
                                     │
                                     └──> full_to_swa_index_mapping[full_id] = swa_id
                                                    │
                                                    └──> swa_kv_pool[swa_layer][swa_id]
```

涉及的主要组件：

| 组件 | 位置 | 职责 |
| --- | --- | --- |
| `SWAKVPool` | `mem_cache/swa_memory_pool.py` | 组合两个子池，按层路由读写 |
| `SWATokenToKVPoolAllocator` | `mem_cache/allocator/swa.py` | 双池同步分配、映射维护、单独释放 SWA |
| `HybridSWAPoolConfigurator` | `model_executor/pool_configurator.py` | 按显存和 ratio 计算两个池的容量 |
| `SWAPrefillBudget` | `mem_cache/prefill_budget.py` | 调度时估算 SWA 侧需要多少槽位 |
| `ScheduleBatch.maybe_evict_swa` | `managers/schedule_batch.py` | 运行中释放窗口外的 SWA 槽 |
| `SWAComponent` | `mem_cache/unified_cache/components/swa.py` | Radix 树上的 SWA 语义：tombstone、窗口锁 |
| `PureSWARadixCache` / `PureSWATokenToKVPoolAllocator` | `mem_cache/pure_swa_radix_cache.py` 等 | 所有层都是 SWA 的模型 |

下面逐个拆开。

## 设计细节一：双池与 `layers_mapping`

`SWAKVPool`（`mem_cache/swa_memory_pool.py`）构造时创建两个子池（128-139 行）：

- `full_kv_pool`：容量 `size`，层数 = Full 层数；
- `swa_kv_pool`：容量 `size_swa`，层数 = SWA 层数。

两个子池默认都是 MHA 池，也可以通过 `full_kv_pool_class` / `swa_kv_pool_class` 换成 MLA、DSA 等实现，所以 SWA 层和 Full 层的 head 数、head_dim 甚至 KV 格式可以不同。MiMo-V2、Gemma4、Inkling 的 config 里就有单独的 `swa_num_key_value_heads` / `swa_head_dim`。

每个子池只有自己那部分层，所以全局 layer_id 要翻译成子池内的局部下标。`layers_mapping`（154-159 行）就是这张表：

```python
# {global_layer_id: (local_idx, is_swa)}
# 例：pattern [S, S, S, F, S, S, S, F]
{0: (0, True), 1: (1, True), 2: (2, True), 3: (0, False),
 4: (3, True), 5: (4, True), 6: (5, True), 7: (1, False)}
```

`get_key_buffer` / `get_value_buffer` / `set_kv_buffer` 都先查这张表，再转给对应子池。写 KV 时（`set_kv_buffer`，299-335 行），如果是 SWA 层，就把写入位置换成 `swa_loc`：

```python
local_idx, is_swa = self.layers_mapping[layer_id]
if is_swa:
    loc = swa_loc          # 已翻译到 SWA 索引空间
    pool = self.swa_kv_pool
else:
    pool = self.full_kv_pool
pool.set_kv_buffer(local_idx, loc, k, v, ...)
```

写入位置由 `KVWriteLoc(loc, swa_loc, full_loc)` 携带。`swa_out_cache_loc` 在每次 forward 前统一翻译一次，所有 SWA 层共用，避免每层重复查表；SWA 层上 `swa_loc` 为 None 会直接 assert 失败。

## 设计细节二：`full_to_swa_index_mapping`

映射表定义在 `SWATokenToKVPoolAllocator.__init__`（`mem_cache/allocator/swa.py:114-125`）：

```python
# Trailing -1: a last_loc of -1 (no prefix) indexes it, so alloc_extend and
# alloc_decode see -1 on the SWA side as well.
self.full_to_swa_index_mapping = torch.cat([
    torch.zeros(size + self.page_size, dtype=torch.int64, device=device),
    torch.tensor([-1], dtype=torch.int64, device=device),
])
```

这张表有三个约定：

1. **下标是 Full id，值是 SWA id。** 长度 `size + page_size` 覆盖 Full 池的全部槽位（含 padding 页）。
2. **值为 0 表示"没有 SWA 对端"。** 槽位 0 本身是 dummy 槽，所以 0 可以安全地兼作"未映射"。SWA 槽被提前释放后，映射被清回 0，读到它的 attention 会落到 dummy 槽，不会越界。
3. **末尾的 -1 哨兵。** 没有前缀的请求 `last_loc = -1`，Python/torch 的负下标 `mapping[-1]` 正好读到这个哨兵，返回 -1。这样 `translate_loc_from_full_to_swa(last_loc)` 对"无前缀"的情况也自然得到 -1，SWA 子分配器的 `alloc_extend` 不需要特判。

`req_to_token` 只存 Full id。这是整个设计最关键的选择：调度器、Radix 树、`req_to_token` 都只认一套 id，SWA 只是挂在 Full id 上的附属资源。代价是每次访问 SWA 层都要多查一次表，后端会在 forward 前批量翻译（见后文"Attention 后端"）。

翻译函数很简单（`mem_cache/swa_memory_pool.py:294-297`）：

```python
def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor):
    assert self.full_to_swa_index_mapping is not None
    return self.full_to_swa_index_mapping[kv_indices].to(torch.int32)
```

## 设计细节三：分配器

### 同步分配

`SWATokenToKVPoolAllocator` 内部持有 `full_attn_allocator` 和 `swa_attn_allocator` 两个子分配器（page_size=1 时为 Token 分配器，否则为 Paged 分配器）。每次分配都在两个池上同时进行，然后写映射。以 paged `alloc_extend` 为例（316-370 行）：

```python
num_new_pages = get_num_new_pages(seq_lens=seq_lens_cpu, page_size=self.page_size,
                                  prefix_lens=prefix_lens_cpu)
if not self.new_pages_available(num_new_pages, num_new_pages):
    return None

swa_last_loc = self.translate_loc_from_full_to_swa(last_loc)
alloc_full_indices = self.full_attn_allocator.alloc_extend(..., last_loc, ...)
alloc_swa_indices  = self.swa_attn_allocator.alloc_extend(..., swa_last_loc, ...)
self.set_full_to_swa_mapping(alloc_full_indices, alloc_swa_indices)
return alloc_full_indices
```

几个要点：

- **两边页数相同。** 两个子分配器用同一组 `prefix_lens / seq_lens` 驱动，所以 Full 侧第 k 页和 SWA 侧第 k 页一一对应，页内偏移也一致。释放时只要拿每页的一个代表 token 就能找到整页 SWA 对端。
- **SWA 侧也要续写 last page。** `swa_last_loc` 是 Full `last_loc` 翻译后的 SWA 位置，SWA 分配器据此判断能否在当前 SWA 页尾部继续写。
- **返回 Full id。** 调用方拿到的仍然是 Full id，写进 `req_to_token`。
- **容量取最小值。** `available_size()` 返回 `min(full, swa)`（169-177 行），`size` 同理。调度器看到的是两池中更紧张的那个。

`alloc_decode`（446-481 行）逻辑相同，每个请求各分配一个 token。

### 只分配 SWA 尾部：`alloc_extend_swa_tail`

PD 分离的 decode 侧接收 prefill 传来的 KV 时，SWA 层其实只需要最后一个窗口。`alloc_extend_swa_tail`（372-444 行，目前只支持 bs=1）为整个 extend 分配 Full KV，但只为最后 `swa_tail_len` 个 token 分配 SWA：

```python
self.set_full_to_swa_mapping(alloc_full_indices[-swa_tail_len:], alloc_swa_indices)
if swa_tail_len < extend_num_tokens:
    self.clear_full_to_swa_mapping(alloc_full_indices[:-swa_tail_len])
```

前面那部分 Full id 的映射保持为 0，等价于"一出生就已被驱逐"。decode 侧会相应地设置 `req.swa_evicted_seqlen = fill_len - swa_tail_len`，让后续逻辑知道前面的 SWA 已经没有了。

### 释放：先 SWA 后 Full

完整释放一段 token 的入口是 `free`（483-491 行）：

```python
def free(self, free_index: torch.Tensor):
    # SWA first: it reads the mapping, and a cache action later in this group
    # can re-point free_index at a different SWA slot.
    self.free_swa(free_index)
    self.free_full(free_index)
```

顺序不能反。`free_swa` 要通过映射找到 SWA 槽并把映射清 0；如果先释放 Full 槽，这个 Full id 可能马上被别的请求重新分配并写入新映射，SWA 侧就会释放错对象。

`free_full`（625-639 行）在释放前检查不变式 `_SWA_PEER_RELEASED`：这些 Full id 的映射必须已经是 0。调用方要么已经 `free_swa` 过，要么这些 token 的 SWA 早已被提前驱逐。

SWA 侧有两条释放路径：

- **`free_swa(free_index)`**：任意集合形状的 Full id。page_size > 1 时先用 `_expand_to_full_pages` 把每个 id 扩展成所在整页的全部 id，读出 SWA id、清映射，最后在 `_release_swa` 里过滤掉值为 0 的 padding 项（`swa_indices[swa_indices > 0]`）。扩展结果保留重复项，因为 `torch.unique` 的输出形状依赖数据，会让调度流同步。
- **`free_swa_segment(free_index, start_pos=...)`**：一段起点页对齐的连续 kv-row，比如 `req_to_token[req, a:b]`。`_free_swa_pages`（548-569 行）每页只取一个代表 `free_index[::ps]`，在 CUDA 上调用 `get_and_clear_swa_pages` kernel，一次完成"读 SWA 页号 + 清整页映射"，输出形状固定，不需要同步。

### Free group

调度器一个 step 里可能有很多零散的释放。`free_group_begin()` / `free_group_end()`（659-681 行）把它们攒起来一次性归还：

- `swa_free_group` 收集 `free_swa` 的 SWA token id；
- `swa_page_ids_group` 收集 `_free_swa_pages` 的 SWA 页号；
- Full 侧交给子分配器自己的 free group。

注意 SWA 侧在入组时就**立刻读出并清掉映射**（"Resolve ownership now"），只推迟归还给空闲列表。原因同上：同一组里后续的 cache action 可能给同一个 Full id 安装新映射，必须在那之前确定旧 SWA 槽的归属。

### Per-request SWA ring

DeepSeek-V4 这类模型的 SWA KV 用另一种布局：每个请求槽位预留一个固定大小的环形缓冲（`swa_req_ring_size`）。这时：

- SWA 容量按请求槽数计算：`size_swa = req_slots × ring_cost`，`ring_cost` 是 ring_size 向上对齐到页；
- `alloc_extend` / `alloc_decode` 只分配 Full KV，映射表不写；
- `available_size()` 只看 Full 池，因为 ring 被 decode 复用，不会限制 token 增长；
- `free_swa` / `free_swa_segment` 都是 no-op。

### 所有层都是 SWA：`PureSWATokenToKVPoolAllocator`

如果模型没有 Full 层，就用 `PureSWATokenToKVPoolAllocator`（743-891 行）。它只有一个池，映射是恒等的 `arange`，目前只支持 page_size=1。对应的 Radix Cache 是 `PureSWARadixCache`，后文再说。

## 设计细节四：池容量怎么算

容量规划在 `HybridSWAPoolConfigurator`（`model_executor/pool_configurator.py:656-921`）。

### 每 token 字节数

```
full_per_token = kv_heads_full × (head_dim + v_head_dim) × dtype_bytes
swa_per_token  = kv_heads_swa  × (swa_head_dim + swa_v_head_dim) × dtype_bytes
```

MLA 类模型用 latent 维度替代 head 维度。

### Cell size 与求解

`_recompute_cell_size`（786-803 行）把"1 个 Full token + ratio 个 SWA token"看成一个单元：

```
cell_size = full_per_token × full_layers + ratio × swa_per_token × swa_layers
            (+ 投机解码 draft 模型对应的项)
```

`_solve_pool_sizes`（859-893 行）：

```
max_total   = avail_bytes // cell_size
full_tokens = page_align(max_total)
swa_tokens  = page_align(full_tokens × ratio)
```

`ratio` 就是 `--swa-full-tokens-ratio`。全 SWA 模型不用 ratio，整块显存都给 SWA 池。

**为什么 ratio 默认 0.8 而不是更小？** SWA 池不只装"正在运行请求的一个窗口"，还要装 Radix Cache 里缓存的前缀 SWA KV，以及 chunked prefill 过程中尚未驱逐的部分。ratio 太小，SWA 池先满，`available_size = min(full, swa)` 会把 Full 池的容量也卡住。DeepSeek-V4、Inkling 等模型默认 0.1，因为它们窗口很小、或使用 per-request ring。

### 算一个例子

假设一个 Gemma3 风格模型：48 层，其中 40 层 SWA、8 层 Full；每层 8 个 KV head，head_dim=128，bf16（2 字节）；可用 KV 显存 40 GiB；ratio=0.8。

```
per_token (每层)  = 8 × (128 + 128) × 2 = 4096 B
cell_size         = 4096 × 8 + 0.8 × 4096 × 40 = 32768 + 131072 = 163840 B
max_total         = 40 GiB / 163840 B ≈ 262144
full_tokens       ≈ 262144
swa_tokens        ≈ 209715
```

作为对比，关闭 hybrid SWA（`--disable-hybrid-swa-memory`）时，所有 48 层都按 Full 存：

```
cell_size = 4096 × 48 = 196608 B
max_total = 40 GiB / 196608 B ≈ 218453
```

开启后 Full 侧能容纳的 token 数从约 21.8 万增加到约 26.2 万，多了约 20%。更重要的是 SWA 侧的 21 万个槽位只需要装"每请求一个窗口 + 缓存"，所以实际能支撑的长上下文和并发远高于这个数字所显示的。ratio 越小，Full 侧的 token 数越多，但 SWA 侧越容易成为瓶颈。

### 校验与按请求数定容

- `validate_swa_pool_size`（198-216 行）：如果 `window + page_size >= swa_tokens`，直接报错，因为连一个请求的窗口都放不下。
- `SWARequestCapPoolConfigurator`（971 行起）：关闭 radix cache 并设置了 `max_running_requests` 时启用。此时 SWA 池不需要装缓存，可以按请求数精确定容（`compute_swa_request_cap`，924-968 行）：

```
per_req = window + eviction_interval × draft_tokens + page_size + decode_alloc
swa_cap = per_req × num_reqs + chunks_in_flight × chunked_prefill_size + page_size
```

PD 分离的 decode 侧没有 chunked prefill，把后一项换成 `(window + page_size) × disaggregation_decode_extra_slots`。公式里的 `eviction_interval × draft_tokens` 对应下一节说的"攒够一批再驱逐"带来的超额占用。

## 设计细节五：调度器的 Prefill 预算

调度器决定能否接纳一个新请求时，要估计它会占用多少 KV。Full 层按 `extend + max_new_tokens` 估算即可；SWA 层不一样，请求结束前大部分 SWA 已被驱逐，按全长估算会过度保守。

`estimate_swa_kv_tokens`（`mem_cache/prefill_budget.py:28-60`）的估算是：

```
swa_need = max(allocated - window, 0)            # 已分配但还未驱逐的部分（保守上界）
         + min(extend + max_new_tokens, window)   # 新增部分最多占一个窗口
         + page_size                              # 页对齐余量
         (+ HiCache 命中、需要从 host 载回的部分)
```

`SWAPrefillBudget`（182-334 行）在 Full 预算之外维护 SWA 预算：

```
remaining_swa = swa_available + swa_evictable - swa_offset
```

`swa_evictable` 是 Radix 树里可驱逐的 SWA 槽数，`swa_offset` 是本轮已经承诺给其他请求的量。`check_prefill` 只在**永久性短缺**时才把 chunk 缩小（`_chunk_cap`），暂时性的不足交给驱逐处理，避免把 chunk 切得过碎。

## 设计细节六：运行中驱逐窗口外的 SWA

这是 SWA KV Cache 省显存的核心机制。Full KV Cache 中请求的 KV 只增不减；SWA 层窗口外的 KV 在请求运行中就会被释放。

### 触发时机

入口是 `ScheduleBatch.maybe_evict_swa()`（`managers/schedule_batch.py:4076-4131`），在为 batch 分配 KV 之前调用：extend 路径在 `allocation.py:334`，decode 路径在 `allocation.py:570`，投机解码路径也有对应调用。整个循环包在 `free_group_begin()` / `free_group_end()` 里，批量归还。

**Decode 批次**：对每个请求，满足以下条件时驱逐：

- `req.decode_batch_idx >= 1`：overlap 调度下，第 0 个 decode batch 调度时上一个 extend batch 可能还在 GPU 上跑，不能动它的 KV；
- `req.kv.holds_kv`；
- 触发条件 `_swa_eviction_trigger`（4055-4074 行）成立：

```python
req.seqlen - 1 - sliding_window_size >= evicted_seqlen + eviction_interval
```

也就是说，窗口外累计了至少 `eviction_interval` 个 token 才驱逐一次。`eviction_interval` 由 `SGLANG_SWA_EVICTION_INTERVAL` 控制，默认 128（`environ.py:756`）。这样每次驱逐至少释放 128 个 token，摊薄了驱逐开销，代价是每个请求最多多占约 128 × draft_tokens 个 SWA 槽，这正是前面容量公式里那一项。

AMD 上开启 `SGLANG_AMD_USE_FLYDSL_MEGA_MOE` 的 DSV4 是例外，按 forward 次数取模触发。代码注释解释：按 token 门控会让各 DP rank 的 SWA 压力同步，高并发时引发 retract / 重新 prefill 风暴。

**Extend 批次**：只在 tree cache **不支持前缀共享**时做（比如关闭 radix cache）。chunked prefill 的中间 chunk 也能驱逐之前 chunk 的 SWA：

- 非 overlap：`_evict_swa(req, pre_len)`；
- overlap：前两个 extend batch 跳过（第二个调度时第一个还在跑），之后用 `pre_len - chunked_prefill_size` 作为边界，留出一个 chunk 的余量。

支持前缀共享时 extend 阶段不驱逐，因为这些 KV 稍后要插入 Radix 树，窗口内外的界定交给树来管理。

### 驱逐多少

调用链为 `_evict_swa` → `retire_window` → `storage.advance` → `free_swa_out_of_window_slots`（`mem_cache/common.py:76-139`）。核心逻辑：

```python
evicted_seqlen = max(req.kv.get_evicted_seqlen(SWA), req.kv.swa_dead_lo(page_size))

if not supports_prefix_sharing:
    evict_threshold = pre_len - sliding_window_size
else:
    evict_threshold = pre_len - ceil_align(max(sliding_window_size, page_size), page_size)
if retain_floor is not None and supports_prefix_sharing:
    evict_threshold = min(evict_threshold, retain_floor)

new_evicted_seqlen = max(evicted_seqlen, evict_threshold)
new_evicted_seqlen = page_floor(new_evicted_seqlen)

free_slots = req_to_token[req_pool_idx, evicted_seqlen:new_evicted_seqlen]
allocator.free_swa_segment(free_slots, start_pos=evicted_seqlen)
req.kv.set_evicted_seqlen(SWA, new_evicted_seqlen)
```

逐条解释：

1. **游标 `swa_evicted_seqlen`。** 每个请求记录"SWA 已驱逐到第几个 token"，`[0, swa_evicted_seqlen)` 的 SWA 都已释放（或从未分配）。驱逐只向前推进这个游标。
2. **下界 `swa_dead_lo`。** 前缀来自 Radix 树的部分（`cache_protected_len`）由树负责，请求不能释放。游标从 `max(游标, swa_dead_lo)` 开始。
3. **上界取决于是否共享前缀。** 不共享时直接驱逐到窗口边界；共享时多保留一些，保留量是 `max(window, page_size)` 向上取整到页。注释解释了原因：插入树时 key 会在 `page_floor(pre_len)` 处截断，要保证截断后仍有完整一个窗口的活 SWA，并且最后一个叶子不会整段都是 tombstone。
4. **`retain_floor`。** 有些组合需要保留更早的 SWA，例如 SWA + Mamba 混合模型要求 `mamba_last_track_seqlen - window` 之后的 SWA 都在，这样 Mamba checkpoint 处的前缀仍能匹配。
5. **页对齐。** 新游标向下取整到页，保证一次释放的都是整页，`free_swa_segment` 可以只用每页代表。
6. **只释放 SWA。** `free_swa_segment` 只释放 SWA 槽并把映射清 0。Full KV 和 `req_to_token` 中的 Full id 都保留，Full 层照常读。

### 请求结束时

请求结束、把 KV 交还时，`free_kv_row_segments`（153-191 行）把 kv-row 切成两类：

- `[swa_dead_lo, swa_evicted_seqlen)`：SWA 已经释放，只调用 `free_full_segments`；
- 其余部分：调用 `free_segments`，SWA 和 Full 一起释放。

如果两类同时存在，代码会 assert `swa_evicted_seqlen` 页对齐，否则同一页会被两次调用分别处理。

## 设计细节七：Radix Cache 中的 SWA

前缀缓存是 SWA 设计里最复杂的部分。Full KV Cache 的 Radix 树里，一个节点要么有完整的 KV，要么被删掉。SWA 模型里，一段前缀可能 Full KV 还在、SWA KV 已经释放。SGLang 用 `UnifiedRadixCache` 处理这种情况：树只管 key，每个节点为每种 component（Full、SWA、Mamba）各存一份 `ComponentData`（`value`、`lock_ref`、`metadata`），物理资源由各 component 通过 hook 管理（见 `mem_cache/unified_cache/components/README.md`）。

### Tombstone

`SWAComponent`（`mem_cache/unified_cache/components/swa.py`）的核心概念是 **tombstone**：内部节点的 SWA `value = None`，但 Full value 还在，节点结构保留。

```
root ── [0, 4096)      Full: ✓   SWA: tombstone
          └── [4096, 6144)  Full: ✓   SWA: tombstone
                └── [6144, 8192)  Full: ✓   SWA: ✓    <- 最后一个窗口（window=2048）
```

上图是一个 8K 前缀，窗口 2048。只有最后一段需要 SWA，前面的 SWA 可以全部释放，Full 必须保留。之后一个新请求匹配到 8192 时，SWA 层只读 `[6144, 8192)`，正好都在。

### 匹配：末尾必须有一整个窗口

Full 的 validator 只要求节点有 Full 数据。SWA 的 validator（277-297 行）维护一个累计长度：

```python
def validator(node):
    cd = node.component_data[SWA]
    if cd.value is None and (match_device_only or cd.host_value is None):
        state["len"] = 0          # 遇到 tombstone，累计清零
        ...
        return False
    state["len"] += len(node.key)
    return state["len"] >= sliding_window_size
```

匹配沿树向下走，validator 返回 True 的最深节点才是合法的匹配终点。含义是：**匹配终点之前必须有连续至少 `window` 个 token 的活 SWA**。一旦遇到 tombstone，累计清零，必须在后面重新攒够一个窗口。HiCache 场景下，host 上有备份的 tombstone 也算有效，之后由 load_back 拷回。

因此 SWA 模型的前缀命中长度可能比 Full 命中短。`finalize_match_result_in_tree_core`（299-341 行）会记下 `swa_branching_seqlen`：Full 命中长度向下页对齐后，如果它超过 SWA 有效边界，就记为分叉点。请求从 SWA 有效边界之后重新 prefill，而 `[SWA 边界, 分叉点)` 这段的 Full KV 在树里其实已经存在。插入时 `commit_insert_component_data` 用这个分叉点判断本次插入是否越过了它（`swa_branch_inserted`）。

### 窗口锁

请求使用某个前缀时要加锁，防止被驱逐。Full 用**路径锁**：从节点到根每个节点 `lock_ref += 1`。SWA 如果也锁到根，长前缀的全部 SWA 都无法回收，就失去了意义。所以 SWA 用**窗口锁**（`acquire_component_lock`，772-825 行）：

```python
cur, covered = node, 0
while cur != root and covered < sliding_window_size:
    comp = cur.component_data[SWA]
    comp.lock_ref += 1             # tombstone 也计数
    covered += len(cur.key)
    if covered >= sliding_window_size:
        comp.metadata["uuid"] = comp.metadata.get("uuid") or next_component_uuid(SWA)
        swa_uuid = comp.metadata["uuid"]
    cur = cur.parent
result.set_lock_uuid(SWA, swa_uuid)
```

从节点向上走，覆盖满一个窗口就停，并在边界节点上打一个 uuid，写进锁的回执。tombstone 节点也计数，这样释放时能走同一段连续节点，不需要额外记录跳过了哪些节点。

释放（`release_component_lock`，827-873 行）同样向上走，每个节点 `lock_ref -= 1`，碰到 metadata 里 uuid 等于回执 uuid 的节点就停。回执 uuid 为 None 说明加锁时一路走到了根。

### 提前释放窗口锁

请求 decode 一段时间后，已经不再读 prefill 阶段那段前缀的 SWA 了，但窗口锁要到请求结束才释放。打开 `SGLANG_OPT_RELEASE_PREFILL_SWA`（默认关闭，`environ.py:770`，旧名 `SGLANG_OPT_SWA_RELEASE_LEAF_LOCK_AFTER_WINDOW`）后，`maybe_evict_swa` 在 `req.decode_batch_idx >= retain_window` 时调用 `release_swa_prefix_lock`，最终到 `release_window_lock`（875-920 行）：

- 只释放 SWA 窗口锁和更低优先级的同节点锁（如 Mamba），Full 锁保留，前缀仍受保护；
- `lock_ref` 降到 0 的节点变为可驱逐；如果它还是 device 叶子，直接驱逐；
- 每个 (node, uuid) 只能调用一次，之后的完整释放要带 `skip_swa=True`。

### 驱逐与级联

每个 component 有自己的驱逐驱动：

- Full：从可驱逐的 device 叶子集合中按 `last_access_time` 选，叶子整体删除；
- SWA：从 SWA LRU 尾部扫描，**内部节点变成 tombstone**，**叶子节点整体删除**。

删除时按 `eviction_priority` 级联（README "Cascade eviction rules"）：

| 节点 | Full | SWA | Mamba |
| --- | --- | --- | --- |
| 叶子 | 0 | 0 | 0 |
| 内部 | 2 | 1 | 0 |

驱逐某个 component 时，同一节点上优先级 ≤ 它的 component 一起驱逐。叶子全为 0，驱逐任何一个都会删掉整个节点；内部节点驱逐 Full 会连带 SWA 和 Mamba，驱逐 SWA 只连带 Mamba，SWA tombstone 不影响 Full。叶子删除后，`_iteratively_delete_tombstone_leaf` 向上清理已经变成全空的祖先。

`evict_component`（617-660 行）有一个细节：释放 SWA 时传的是节点的 **Full value**，再由 `free_swa` 通过映射找 SWA 槽，而不是直接释放 SWA value。注释解释：有些 Full 槽没有 SWA 对端，它们都映射到同一个哨兵槽（0），直接释放 SWA value 会把哨兵槽重复释放。

### LRU 只刷新窗口内

Full 的匹配会把路径上所有节点刷新为 MRU。SWA 如果照做，所有祖先的 SWA 都会变"热"，窗口外的 SWA 就很难被回收。`refresh_lru`（252-275 行）在 WALKDOWN 阶段什么都不做，只在 MATCH_END / INSERT_END 时调用 `reset_node_and_window_ancestors_mru`，从终点向上刷新覆盖 `window + page_size` 个 token 的祖先。

### 插入：复活 tombstone 与切分叶子

请求结束（或 chunked prefill 中途缓存）时，KV 插入树。`prepare_for_caching_req`（922-951 行）把请求的 `swa_evicted_seqlen` 传给插入参数：游标之前的部分插入后就是 tombstone，之后的部分带活 SWA。

插入路径和已有节点重叠时，`update_component_on_insert_overlap`（391-436 行）处理"树里是 tombstone、请求手里有活 SWA"的情况：

- 窗口起点 `window_start = max(swa_evicted_seqlen, prev_prefix_len)`，不会低于请求自己的受保护前缀；
- `_clip_to_window` 如果节点跨越窗口起点，先在起点处 split，只处理窗口内的部分；
- `_recover_from_incoming` 用请求带来的 KV 复活这个 tombstone：
  - 节点 Full 未被锁：把节点的 Full value 换成请求带来的 Full id，旧 Full 槽通过 `FreeDeviceKVFullOnly` 释放（它们的 SWA 早已不在），再发出 `SWARebuild` 根据新 Full id 的映射重建 SWA value；
  - 节点 Full 被锁（别的请求正在用）：不能替换 Full id，发出 `RecoverSWAWithLockedFull`，保留被锁的旧 Full id，把请求带来的 Full id 对应的 SWA 映射挪到旧 Full id 上，只释放请求带来的那批 Full 槽。

这些 cache action（定义在 `mem_cache/unified_cache/cache_action.py:85-117`）在 free group 内执行，所以前面分配器"入组时立即解析 SWA 归属"的约定在这里起作用。

新建叶子时，`commit_insert_component_data` 调用 `_maybe_split_leaf_for_swa_lock`（516-547 行）：如果新叶子比"窗口向上页对齐"更长，就把它切成两段，只有尾部那段带活 SWA。原因是 chunked prefill 会产生很长的叶子，后续请求窗口锁一旦锁住这个叶子，整段 SWA 都会被钉住；切分后锁只钉住一个窗口。

### 节点分裂

`redistribute_on_node_split`（549-615 行）处理通用的 split：

- SWA value（以及 host_value）按 split 位置切成两半；
- `lock_ref` 复制到新父节点；
- 窗口边界 uuid 标记的是节点较旧的那一端，split 后这一端属于新父节点，所以 uuid 从子节点移到父节点。这样已有锁回执的释放仍然停在正确位置。

### 全 SWA 模型：`PureSWARadixCache`

`mem_cache/registry.py:83-151` 在 `is_hybrid_swa and full_tokens_per_layer == 0` 时选择 `PureSWARadixCache`（`mem_cache/pure_swa_radix_cache.py`），否则用 `UnifiedRadixCache`。

`PureSWARadixCache` 继承普通 `RadixCache`，没有 tombstone 机制。请求结束时只缓存 `[0, evict_floor)` 的 prefill 部分，窗口范围的 KV 直接释放。`evict` 用 `max(num_tokens, swa_num_tokens)`，因为调用方对全 SWA 模型传的是 `swa_num_tokens`。

## 设计细节八：Attention 后端怎么读

后端要解决两个问题：SWA 层只读窗口内的 token；读之前把 Full id 翻译成 SWA id。几个主要后端的做法不同。

### FlashInfer

FlashInfer 后端为两类层各建一个 wrapper，`_get_wrapper_idx` 返回 `layer.sliding_window_size == -1`，因此 0 号是 SWA、1 号是 Full（`layers/attention/flashinfer_backend.py:1583`）。

Decode 时 SWA wrapper 只取最近一个窗口（1693-1698 行）：

```python
paged_kernel_lens = torch.clamp(seq_lens, max=self.sliding_window_size + 1)
kv_start_idx = seq_lens - paged_kernel_lens
```

然后从 `req_to_token[req, kv_start_idx : seq_lens]` 取出 Full id，经 `_swa_space.ids` 翻译到 SWA 空间，构造 kv_indices。窗口长度是 `sliding_window_size + 1`，因为 `sliding_window_size` 是 HF 值减 1，加上当前 token 正好是 HF 定义的窗口。

Prefill 用 id space 的 `window_read`（`mem_cache/kv/alloc/id_space.py:297-320`）：ragged 路径下 paged 部分只读 `[prefix - window, prefix)`，再由 kernel 的 `window_left` 参数在 extend 部分内部做窗口 mask。

### Triton

`update_sliding_window_buffer`（`layers/attention/triton_backend.py:2786-2844`）：

```
window_kv_lens      = min(seq_lens, window)
window_kv_start_idx = seq_lens - window_kv_lens
```

kv indices 由 `pack_read_stream` 生成，传入 `token_mapping = full_to_swa_index_mapping`，在 kernel 内一边读 `req_to_token` 一边翻译，不需要额外的翻译 pass。

### FlashAttention-3

FA3 后端（`layers/attention/flashattention_backend.py:1266-1322`、`1552-1589`）的做法不同：保留完整长度的 page table，逐元素翻译成 `swa_page_table`，靠 kernel 参数 `window_size = (sliding_window_size, 0)` 限制只读窗口内。窗口外的映射可能已经是 0（指向 dummy 页），但 kernel 不会读到。SWA 层不走 cascade attention。

### 写入

所有后端写 KV 都通过 `KVWriteLoc`，见前面"双池与 `layers_mapping`"一节。

## 设计细节九：HiCache 与 PD 分离

### HiCache

开启分层缓存后，host 侧同样拆成两个池，组成 `HostPoolGroup`：Full KV 池作为 anchor，另加一个 SWA host 池。`_split_hicache_size` 按两个 device 池的字节数比例划分 host 容量，传输策略为 `_SwaStrategy`。

- **BACKUP（D→H）**：Full 和 SWA 各自备份。device 上已经是 tombstone 的节点没有 SWA 可备份。
- **LOAD_BACK（H→D）**：SWA 只拷回一个窗口。`prepare_prefetch`（994-1017 行）按 `full_window_pages` 计算需要拷回多少页，host 上更早的 SWA 不会拷回 device。
- **匹配**：前面说过，host 上有 SWA 备份的 tombstone 在匹配时仍算有效，`finalize_match_result_in_tree_core` 统计 `swa_host_hit_length` 交给 prefill 预算。代码里有一个 TODO：load_back 目前可能拷回超过一个窗口的 host tombstone 段，预算估计与实际占用可能不一致。

`SWAKVPool.get_cpu_copy`（`mem_cache/swa_memory_pool.py:385-441`，把 device KV 拷到 CPU）也只拷贝有映射的 SWA 槽：`swa_mask = swa_indices > 0`。

### PD 分离

Decode 侧接收 KV 时用前面介绍的 `alloc_extend_swa_tail`：Full KV 全量接收，SWA 只为最后 `swa_tail_len` 个 token 分配，`req.swa_evicted_seqlen = fill_len - swa_tail_len`。对长 prompt，这能显著减少 decode 侧的 SWA 占用和传输量。

## 什么时候启用 Hybrid SWA

判断逻辑在 `configs/model_config.py`：`_derive_hybrid_model`（1222-1272 行）和 `is_hybrid_swa_model`（2705-2725 行）。满足以下任一条件即视为 hybrid SWA 模型：

1. 架构在白名单里：Llama4、DeepseekV4、GptOss / GraniteSWA / IQuest（`SWA_SINK_ARCHS`）、MiMoV2、Step3p5 / Step3p7、Gemma4、EmbeddingGemma2、Laguna、Mellum、Inkling 等；
2. config 的 `layer_types` 恰好由 `{sliding_attention, full_attention}` 两种组成。Gemma2/3 走这条路径。

每层是否 SWA 由 `get_hybrid_layer_ids`（2777-2910 行）给出：Llama4 用 `(i + 1) % 4 != 0`，MiMoV2 用 `hybrid_layer_pattern`，其余用 `layer_types`。

有些组合会强制关闭 hybrid SWA，回退到所有层按 Full 存：

- Gemma3n；
- Gemma3 + fa3 后端；
- Step3p5 + HiCache（同时把 ratio 设为 1.0）；
- 只靠 `layer_types` 判定的模型使用 aiter / wave / flex 后端；
- Exaone 配置了 `sliding_window_pattern`。

相关参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--swa-full-tokens-ratio` | None，解析为 0.8（DSV4、Inkling 为 0.1） | SWA 池容量 / Full 池容量，要求 0 < r ≤ 1 |
| `--disable-hybrid-swa-memory` | False | 关闭双池，所有层按 Full 存 |
| `SGLANG_SWA_EVICTION_INTERVAL` | 128 | 窗口外累计多少 token 驱逐一次 |
| `SGLANG_OPT_RELEASE_PREFILL_SWA` | False | decode 越过窗口后提前释放 prefill 前缀的 SWA 窗口锁 |

## 使用中要注意的点

1. **SWA 池可能先满。** `available_size = min(full, swa)`。如果日志里 SWA available 长期接近 0 而 Full 还有余量，说明 ratio 偏小，或者 Radix 树里缓存的 SWA 太多，可以调大 `--swa-full-tokens-ratio`。反过来，短上下文、高并发场景 Full 侧先满时可以调小。
2. **前缀命中可能比 Full 模型短。** 匹配终点前必须有一整个窗口的活 SWA，tombstone 之后的前缀要重新攒够窗口。多轮对话中如果前一轮的 SWA 已被驱逐，命中长度会回退到最后一个完整窗口。
3. **驱逐有 128 token 的颗粒度。** 每个请求最多多占约 `eviction_interval × draft_tokens` 个 SWA 槽。投机解码 draft token 多时这部分不可忽略。
4. **页对齐贯穿始终。** 游标、窗口保留量、叶子切分都按页对齐，大 page_size 会让每个请求多保留接近一页的 SWA。
5. **后端组合有限制。** 部分模型和后端组合会关闭 hybrid SWA，部署前先看对应模型的 cookbook 页面和启动日志。

## 总结

Full KV Cache 的前提是"每层都要整条序列的 KV"，所以一个 id 空间、一次分配、请求结束才释放就够了。SWA 打破了这个前提，SGLang 的设计围绕"SWA 层只需一个窗口"展开：

- **存储**：Full 层和 SWA 层分两个池，容量按 `swa_full_tokens_ratio` 分配；
- **索引**：只有 Full id 是主 id，SWA id 通过 `full_to_swa_index_mapping` 挂在 Full id 上，用 0 表示已释放、-1 哨兵处理无前缀；
- **生命周期**：调度器每攒够 128 个窗口外 token 就释放一次 SWA，Full KV 保留；释放顺序先 SWA 后 Full；
- **前缀缓存**：Radix 树允许节点 SWA 为 tombstone，匹配要求末尾有一整个窗口，加锁只锁一个窗口，LRU 只刷新窗口内的节点，插入时能用新 KV 复活 tombstone；
- **计算**：各 attention 后端只读窗口内的 token，并在读之前或 kernel 内把 Full id 翻译成 SWA id；
- **外围**：Prefill 预算、HiCache、PD 分离都只为 SWA 侧预留或传输一个窗口。

这些改动加起来，让混合模型的 SWA 层 KV 占用基本只和窗口大小、并发数有关，与上下文长度无关。代价是分配器、调度器和 Radix 树都多了一层窗口语义和映射维护，以及前面列出的几点使用限制。

