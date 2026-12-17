# LogKV 论文写作（Ulysses）

Method 先介绍语义簇的建立与维护，再介绍簇内层级压缩，最后介绍 Alpha 精确池。启用 Alpha 时，精确池在分簇与压缩之前决定哪些片段需要保留。

## Logarithmic-Space Intra-Cluster Compression

英文初稿，正文 529 词（不计标题与数学表达式），保留六组公式。主文档需加载 `amsmath` 并定义 `\method`。

```latex
\subsubsection{Logarithmic-Space Intra-Cluster Compression.}

We next describe how \method{} compresses each cluster's KV pairs in logarithmic space.

\paragraph{Private cache levels.}
Each KV group supports up to $K$ clusters, each with $L$ private levels of $B\geq 2$ slots. KV pairs enter level~$0$ in position order. On overflow at level $\ell<L-1$, we compact the shortest even-length prefix that restores capacity. Each successive block of four yields two summaries for level $\ell+1$, and any trailing pair yields one. Level $L-1$ forwards overflow unchanged to the shared top level. Nominal coverage doubles with each promotion, so recent arrivals typically retain finer detail.

\paragraph{Adaptive merging.}
Entries with similar pre-RoPE keys can differ sharply in the post-RoPE keys or values used by attention. We therefore split each block adaptively. Four is the smallest block size allowing multiple contiguous splits at a $2{:}1$ ratio. A $1{\mid}3$ or $3{\mid}1$ split can isolate an outlier at either end.

Entry $i$ represents $w_i$ tokens. Splitting a block after entry $t$ gives the partition $\mathcal{P}_t$. For each part $S\in\mathcal{P}_t$, we compute its mass and weighted means
\begin{equation}
 w_S=\sum_{i\in S}w_i,\qquad
 \bar{\mathbf{x}}_S=\frac{1}{w_S}\sum_{i\in S}w_i\mathbf{x}_i,
\end{equation}
where $\mathbf{x}_i$ denotes the post-RoPE key $\mathbf{k}_i$ or the value $\mathbf{v}_i$. We retain the minimum, maximum, and sum of the original token positions. Before softmax, we add $\log w_S$ to the summary's attention logit to account for its token multiplicity.

To balance key and value scales, we score splits by normalized reconstruction error
\begin{equation}
 \mathcal{D}(t)=
 \sum_{x\in\{k,v\}}\frac{1}{E_x}
 \sum_{S\in\mathcal{P}_t}\sum_{i\in S}
 w_i\|\mathbf{x}_i-\bar{\mathbf{x}}_S\|_2^2.
\end{equation}
Here $E_x$ is the mass-weighted mean squared norm of the four inputs of type $x$, floored at $10^{-12}$.

Level~$0$ entries have unit mass. At each private level $\ell$, we enforce $w_i\leq 2^{\ell+1}$. Any pair then has mass at most $2^{\ell+2}$, the limit at level $\ell+1$. We minimize distortion over feasible splits,
\begin{equation}
 t^\star=\arg\min_{\substack{t\in\{1,2,3\}\\
 \max_{S\in\mathcal{P}_t}w_S\leq 2^{\ell+2}}}
 \mathcal{D}(t).
\end{equation}
Fixed pairwise merging ($2{\mid}2$) is always feasible, so $\mathcal{D}(t^\star)\leq\mathcal{D}(2)$ for each four-entry block. Local optimality guarantees neither a globally optimal partition nor lower attention error for every future query. We break ties in the order $t=2,1,3$ and merge any trailing pair directly. By induction, each entry at level $L-1$ represents at most $2^L$ tokens.

\paragraph{Shared top level.}
To accommodate uneven cluster growth, all clusters in a KV group share $KB$ slots. Entries retain their cluster identities. When the pool fills, we order each cluster's $n_c$ entries by their earliest token position. Let $w_{c,j}$ denote the mass at rank $j$ in cluster $c$. Across all clusters, we select the adjacent same-cluster pair of least combined mass,
\begin{equation}
 (c^\star,j^\star)=
 \arg\min_{\substack{1\leq c\leq K\\1\leq j<n_c}}
 \bigl(w_{c,j}+w_{c,j+1}\bigr).
\end{equation}
Since $KB>K$, a pair always exists. Ties favor the earliest pair. We replace the pair with its mass-weighted summary and reuse the freed slot for an entry from any cluster. Shared-level merges preserve total mass without capping individual summaries.

\paragraph{Storage bound.}
We fix $L$ before inference for a context limit $N$. With $W$ recent-window slots and $P$ exact-pool slots, the logical budget per layer and KV group is
\begin{equation}
 M(N)=W+P+KB(L+1).
\end{equation}
Private compaction preserves mass and halves the entry count, doubling the mean mass. We therefore budget $2^\ell$ tokens per slot at level $\ell$, where $1\leq w_i\leq 2^{\ell+1}$. The shared level uses the same estimate as level $L-1$, yielding nominal coverage
\begin{equation}
\begin{aligned}
 C(L) &= KB\sum_{\ell=0}^{L-1}2^\ell + KB\,2^{L-1}\\
      &= KB\bigl(3\cdot 2^{L-1}-1\bigr).
\end{aligned}
\end{equation}
We choose the smallest integer $L\geq1$ satisfying $C(L)\geq N-W-P$. Since $C(L+1)=2C(L)+KB$, doubling the target requires at most one additional level. Thus $L$ and $M(N)$ are $O(\log N)$ when $K,B,W,P$ are bounded independently of $N$.

In practice, we cap $L$ at six, limiting private summaries to 64 tokens. Shared-level merges absorb further overflow without additional slots.

\paragraph{Implementation.}
On CUDA, one Triton kernel fuses split selection and merging at each private level. Another parallelizes shared-level updates across KV groups, with one program per group per sequence. Within a group, insertions proceed sequentially because each can change the minimum-mass pair. Each search scans $KB$ slots in parallel.
```

### 正文与实现的对应关系

| 正文 | 修改时需保持的约定 | 源码 |
| --- | --- | --- |
| Private cache levels | $B$ 是每簇每私有层的有效槽数 `B_prime`。$L$ 只计私有层，`L_alloc` 还包含一层共享槽。最高私有层溢出时原样转入共享层。 | [append_shared](../litgpt/log_kv_shared.py) |
| Adaptive merging | 路由和中心用 pre-RoPE key。启用 `post_rope_mean` 时，压缩与读出用 post-RoPE key。$\log w$ 补偿一个摘要代表的 token 数。 | [键的写入与读出](../litgpt/log_kv_cache.py) · [注意力打包](../litgpt/log_kv_pack.py) |
| 局部误差保证 | 质量上限使固定两两合并始终可行。误差比较限于同一四元组的可行切分，不外推到全局切分或未来查询。 | [select_cuts / apply_cuts](../litgpt/beta_log_kv.py) |
| Shared top level | 从整个 KV 组的同簇相邻对中选出质量和最小的一对。腾出的槽可给另一簇。共享层不限制单条摘要的质量。 | [_tier_plan](../litgpt/log_kv_shared.py) |
| Storage bound | $M(N)$ 计算每层每组的逻辑槽数。$C(L)$ 用于推理前定容，不保证实际覆盖量。先按未截断规则推导对数界，再说明实现限制 $L\leq 6$。常驻字节与临时工作区另计。 | [shared_tier_levels](../litgpt/log_kv_int8.py) · [v2 预算](logkv-v2.md) |
| Implementation | 私有层融合切分与合并。共享层跨组并行，组内依次插入，每次需要合并时并行搜索候选。开销数字需引用同配置的实测结果。 | [Triton 更新](../litgpt/log_kv_updates_triton.py) |

## 下一节 · Dynamic Exact Span Pool（待写）

从合并后无法还原单个 token 的 K/V 引出精确池。沿用上节的 $P$ 表示精确池的 token 预算。

1. **划分片段**时说明自然边界和长度上限，交代跨 flush 的未闭合尾段及启用的固定前缀如何占用 $P$。
2. **片段评分**按主实验配置选用 `cache` 或 `novelty_tok`，说明如何比较新旧片段。当前实现只用其中一种评分。
3. **维护与替换**按 token 计费、按整段置换。说明旧段保留偏好和换出成本。选中片段逐 token 存入精确池，未选中的新片段和被换出的旧片段才参与归档。Alpha 保持每个 token 的唯一归属，`copy_pool` 则在合并时额外保留副本。

从 [Alpha 算法说明](alpha-logkv.md) 核对策略，在 [cut_spans、score_spans、choose_spans](../litgpt/alpha_log_kv.py) 查看分段、评分与置换，在 [_alpha_route_flush](../litgpt/log_kv_cache.py) 核对分流顺序。
