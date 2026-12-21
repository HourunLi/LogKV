# LogKV 论文写作（Ulysses）

Method 先介绍语义簇的建立与维护，再介绍簇内层级压缩，最后介绍 Alpha 精确池。启用 Alpha 时，精确池在分簇与压缩之前决定哪些片段需要保留。

## Online Semantic Clustering

正文保留旧簇匹配和最远点采样两组公式。审稿时按[写作规则](paper-writing-rules.md) W19、W20 核对候选选择、直接接纳和满簇后的更新。

```latex
\subsubsection{Online Semantic Clustering.}

Averaging unrelated KV pairs can obscure distinctions that matter to future queries. \method{} therefore clusters tokens by semantic similarity before compression. Since rotary position encoding (RoPE) can separate identical keys at different positions, we estimate similarity from pre-RoPE key distances. At each flush, we cluster the tokens selected for compression independently within each layer and KV group.

\paragraph{Matching existing clusters.}
Nearby tokens often share context, so we favor recent clusters when ranking candidates with comparable key distances. Since topics can recur after long gaps, we keep the acceptance radius $R$ independent of position.

We hold each active cluster's centroid $\boldsymbol{\mu}_c$ and latest member position $p_c^{\max}$ fixed throughout the flush. For token $i$ at position $p_i$ with pre-RoPE key $\mathbf{u}_i$, let $d_{ic}=\|\mathbf{u}_i-\boldsymbol{\mu}_c\|_2^2$ and $\delta_{ic}=\max(p_i-p_c^{\max},0)$. If $a>0$ clusters are active, we select
\begin{equation}
 c_i^\star=\arg\min_{1\leq c\leq a}
 \left(d_{ic}+\eta\frac{\delta_{ic}}{\delta_{ic}+\tau}\right).
\end{equation}
Here $\eta$ bounds the position penalty and $\tau$ sets the gap scale (Appendix~\ref{app:implementation}). We test only the selected cluster $c_i^\star$ and assign $i$ directly when $d_{i c_i^\star}\leq R^2$.

\paragraph{Opening new clusters.}
Tokens far from their candidate centroids may still be close to one another. To reduce redundancy among the $K$ clusters available per group, we select seeds by farthest-point sampling.

Let $\mathcal{U}$ denote the unassigned tokens (all tokens submitted for compression if $a=0$). We select $m=\min(K-a,|\mathcal{U}|)$ seeds from $\mathcal{U}$, each starting a new cluster. If $m>0$, the first seed maximizes the squared distance $d_{i c_i^\star}$ to its candidate centroid, or the squared key norm $\|\mathbf{u}_i\|_2^2$ when $a=0$.

For the current seed set $\mathcal{S}$, with $1\leq|\mathcal{S}|<m$, we select
\begin{equation}
 i^\star=\arg\max_{i\in\mathcal{U}\setminus\mathcal{S}}
 \min_{j\in\mathcal{S}}\|\mathbf{u}_i-\mathbf{u}_j\|_2^2.
\end{equation}
Once all $K$ clusters are active, each remaining token joins the nearest centroid or new seed without a position penalty or radius test. The cluster count remains fixed thereafter.

At the end of every flush, we update $p_c^{\max}$ and maintain each centroid as the running mean of its members' pre-RoPE keys. Newly assigned KV pairs enter each cluster's compression hierarchy in position order.
```

### 正文与实现的对应关系

| 正文 | 修改时需保持的约定 | 源码 |
| --- | --- | --- |
| Matching existing clusters | 每个样本、层和 KV 组独立路由。一次 flush 内固定旧簇中心与最大位置。位置间隔影响候选排序，直接接纳只检验所选中心的 pre-RoPE 键距离。 | [候选与接纳](../litgpt/log_kv_cache.py#L3170) · [满簇路由](../litgpt/log_kv_route_triton.py#L882) |
| Opening new clusters | 首个种子取候选中心距离最大的未分配 token，冷启动时取键范数最大者。后续仅与本次已选种子比较。当前关闭 `semantic_seed_stop`，可用簇位和未分配 token 数共同决定开簇数。 | [选种与分配](../litgpt/log_kv_cache.py#L5558) · [相同键的冷启动测试](../tests/test_log_kv_orphans.py#L205) |
| Online updates | 簇位用满后，未直接接纳的 token 按键距离分给最近的旧中心或新种子。簇数固定，成员均值和最大位置继续更新。每簇按原位置顺序写入新成员。 | [按簇提交](../litgpt/log_kv_cache.py#L5644) · [增量均值](../litgpt/log_kv_cache.py#L5180) · [延迟归档](../litgpt/log_kv_cache.py#L4309) |

## Logarithmic-Space Intra-Cluster Compression

正文保留六组公式，分层定容与合并实现见附录。主文档需加载 `amsmath` 并定义 `\method`。

```latex
\subsubsection{Logarithmic-Space Intra-Cluster Compression.}

We next describe how \method{} compresses each cluster's KV pairs in logarithmic space.

\paragraph{Private cache levels.}
Each KV group supports up to $K$ clusters, each with $L$ private levels of $B\geq 2$ slots. KV pairs enter level~$0$ in position order. On overflow at level $\ell<L-1$, we compact the shortest even-length prefix that restores capacity. Each successive block of four yields two summaries for level $\ell+1$, and any trailing pair yields one. Level $L-1$ forwards overflow unchanged to the shared top level. Nominal coverage doubles with each promotion, so recent arrivals typically retain finer detail. At readout, each entry $i$ contributes a single attention logit. We add $\log w_i$ to this logit before softmax to account for the $w_i$ tokens it represents.

\paragraph{Adaptive merging.}
Entries with similar pre-RoPE keys can differ sharply in the post-RoPE keys or values used by attention. We therefore split each block adaptively. Four is the smallest block size allowing multiple contiguous splits at a $2{:}1$ ratio. A $1{\mid}3$ or $3{\mid}1$ split can isolate an outlier at either end.

Splitting a block after entry $t$ gives the partition $\mathcal{P}_t$. For each part $S\in\mathcal{P}_t$, we compute its mass and weighted means
\begin{equation}
 w_S=\sum_{i\in S}w_i,\qquad
 \bar{\mathbf{x}}_S=\frac{1}{w_S}\sum_{i\in S}w_i\mathbf{x}_i,
\end{equation}
where $\mathbf{x}_i$ denotes the post-RoPE key $\mathbf{k}_i$ or the value $\mathbf{v}_i$.

To balance key and value scales, we score splits by normalized reconstruction error
\begin{equation}
 \mathcal{D}(t)=
 \sum_{x\in\{k,v\}}\frac{1}{E_x}
 \sum_{S\in\mathcal{P}_t}\sum_{i\in S}
 w_i\|\mathbf{x}_i-\bar{\mathbf{x}}_S\|_2^2.
\end{equation}
Here $E_x$ is the mass-weighted mean squared norm of the four inputs of type $x$, with a small positive floor $\varepsilon$.

Level~$0$ entries have unit mass. At each private level $\ell$, we enforce $w_i\leq 2^{\ell+1}$. Any pair then has mass at most $2^{\ell+2}$, the limit at level $\ell+1$. We minimize distortion over feasible splits,
\begin{equation}
 t^\star=\arg\min_{\substack{t\in\{1,2,3\}\\
 \max_{S\in\mathcal{P}_t}w_S\leq 2^{\ell+2}}}
 \mathcal{D}(t).
\end{equation}
Fixed pairwise merging ($2{\mid}2$) is always feasible, so $\mathcal{D}(t^\star)\leq\mathcal{D}(2)$ for each four-entry block. Local optimality guarantees neither a globally optimal partition nor lower attention error for every future query. By induction, each entry at level $L-1$ represents at most $2^L$ tokens.

\paragraph{Shared top level.}
To accommodate uneven cluster growth, all clusters in a KV group share $KB$ slots. Entries retain their cluster identities. When the pool fills, we order each cluster's $n_c$ entries by their earliest token position. Let $w_{c,j}$ denote the mass at rank $j$ in cluster $c$. Across all clusters, we select the adjacent same-cluster pair of least combined mass,
\begin{equation}
 (c^\star,j^\star)=
 \arg\min_{\substack{1\leq c\leq K\\1\leq j<n_c}}
 \bigl(w_{c,j}+w_{c,j+1}\bigr).
\end{equation}
Since $KB>K$, a pair always exists. We replace the pair with its mass-weighted summary and reuse the freed slot even when the incoming entry belongs to a different cluster. Shared-level merges preserve total mass without capping individual summaries.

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

The nominal coverage $C(L)$ guides allocation. If the required depth exceeds the implementation cap, shared-level merges absorb further overflow without additional slots. Appendix~\ref{app:budget} reports the resulting allocations.
```

### 正文与实现的对应关系

| 正文 | 修改时需保持的约定 | 源码 |
| --- | --- | --- |
| Private cache levels | $B$ 是每簇每私有层的有效槽数 `B_prime`。$L$ 只计私有层，`L_alloc` 还包含一层共享槽。最高私有层溢出时原样转入共享层。 | [append_shared](../litgpt/log_kv_shared.py) |
| Adaptive merging | 路由和中心用 pre-RoPE key。Alpha F 用 `post_rope_mean`，以 post-RoPE key 合并和读出。每条摘要读出一次，补偿 $\log w_i$。兼容路径 `multi` 的每个锚点补偿为 $\log w_i-\log M_i$。 | [键的写入与读出](../litgpt/log_kv_cache.py) · [注意力打包](../litgpt/log_kv_pack.py) · [多锚点补偿](../litgpt/log_kv_position.py) |
| 局部误差保证 | 质量上限使固定两两合并始终可行。误差比较限于同一四元组的可行切分，不外推到全局切分或未来查询。 | [select_cuts / apply_cuts](../litgpt/beta_log_kv.py) |
| Shared top level | 从整个 KV 组的同簇相邻对中选出质量和最小的一对。腾出的槽可给另一簇。共享层不限制单条摘要的质量。 | [_tier_plan](../litgpt/log_kv_shared.py) |
| Storage bound | $M(N)$ 计算每层每组的逻辑槽数。$C(L)$ 用于推理前定容，不保证实际覆盖量。正文按未截断规则推导对数界，附录说明 $L\leq 6$ 的实现上限。 | [shared_tier_levels](../litgpt/log_kv_int8.py) |

## Dynamic Exact Pool

正文保留三组公式，采用 [P3](../exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml) 的 `novelty_tok` 评分与 `p3` 消耗容量计价。每层共享选位，$P=2{,}048$，片段最长 32 个 token，无固定前缀。
[Alpha F](../exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml) 的 `full` 整段计价写成同一公式中 $\lambda=0$ 的置换策略消融。
$\lambda=0$ 下每次接受的置换使 $U$ 严格增加；$\lambda=1$ 只保证单步有界退化，两个界都紧。

```latex
\subsubsection{Dynamic Exact Pool.}

Although adaptive merging minimizes local mass-weighted distortion, compression can irreversibly
discard token-level distinctions essential for the exact
retrieval of names, identifiers, and numerical values. Therefore, \method{} retains selected spans in a dynamic exact pool before semantic routing and compression.

\paragraph{Span formation and scoring.}
To preserve local context, we retain contiguous spans. At each flush, we split tokens leaving the recent window at natural boundaries, position gaps, or a fixed length limit.

To decide which spans to retain in the exact pool, we estimate the \emph{incompressibility} of both new and resident spans.

For each KV group $g$, let $\mathcal{C}_g$ denote the set of centroids active at the start of the flush. We skip groups with $\mathcal{C}_g=\emptyset$.
For a $d$-dimensional pre-RoPE key $\mathbf{u}_{ig}$, let $E_{ig}=\max(\|\mathbf{u}_{ig}\|_2^2,d\varepsilon)$. We score token $i$ by its normalized squared distance to the nearest centroid,
\begin{equation}
 \nu_{ig}=\min_{\mathbf{c}\in\mathcal{C}_g}
 \frac{[E_{ig}-2\mathbf{u}_{ig}^{\top}\mathbf{c}+\|\mathbf{c}\|_2^2]_+}{E_{ig}},
\end{equation}
where $[x]_+=\max(x,0)$ guards against roundoff.

Within each group, we average the top quarter of token scores to emphasize hard-to-compress tokens while reducing reliance on a single maximum in longer spans. Since all KV groups in a layer retain the same positions, we average the two highest group scores to capture spans that are difficult to compress in only a few groups. Let $T_m$ average the $m$ largest scores, or all scores if fewer are available. With $m_s=\max(1,\lfloor |s|/4\rfloor)$, we compute the span's incompressibility score
\begin{equation}
\begin{aligned}
 q_g(s)&=T_{m_s}\bigl(\nu_{ig}:i\in s\bigr),\\
 q(s)&=T_2\bigl(q_g(s):\mathcal{C}_g\ne\emptyset\bigr).
\end{aligned}
\end{equation}
Without active centroids, $q(s)=0$.

\paragraph{Pool maintenance.}
At inference, each layer allocates $P$ token slots to the exact pool (Appendix~\ref{app:setup}). A span $s$ occupies $|s|$ slots, and we use its incompressibility score $q(s)$ as its estimated value per slot. To reduce turnover as centroids shift, we set $\rho(s)=\gamma q(s)$ with $\gamma>1$ for resident spans that were already closed at the start of the flush. We use $\rho(s)=q(s)$ for all others, including newly completed spans.

We keep any unfinished span in the pool until the next flush, evicting the lowest-scoring closed spans as needed. We then consider each unselected span $s$ once in descending order of $\rho$. Let $f$ be the free capacity when $s$ is considered. If $f\geq|s|$, we admit $s$ outright. Otherwise we collect closed residents $\mathcal{R}=(r_1,\dots,r_k)$ in ascending order of $\rho$, stopping at the first $k$ for which $f+\sum_{j\leq k}|r_j|\geq|s|$, so that $\rho(r_k)=\max_{r\in\mathcal{R}}\rho(r)$.

Each span $s$ contributes $|s|\rho(s)$ to the pool's estimated value $U$. Because eviction is whole-span, $\mathcal{R}$ together with the free slots generally releases more capacity than $s$ consumes. We call the excess the surplus,
\begin{equation}
 \sigma=f+\sum_{r\in\mathcal{R}}|r|-|s|,
 \qquad 0\leq\sigma<|r_k|,
\end{equation}
where the strict bound follows from the minimality of $k$ and holds for any $f$: the surplus is always smaller than the marginal evicted span, hence at most 31 slots under our 32-token span cap. We charge $s$ only for the capacity it consumes, crediting the surplus back at the marginal span's density, and replace $\mathcal{R}$ with $s$ exactly when
\begin{equation}
 |s|\rho(s)>\sum_{r\in\mathcal{R}}|r|\rho(r)-\lambda\,\sigma\rho(r_k).
\end{equation}
With $\lambda=0$ the incoming span is charged for the whole evicted set, and every accepted swap strictly increases $U$; we report this variant as a replacement-policy ablation. \method{} uses $\lambda=1$, so a swap is accepted exactly when $s$ outvalues the $|s|$ slots it displaces, with the marginal span priced per slot. This admits swaps that lower $U$, but by a bounded amount:
\begin{equation}
 \Delta U=|s|\rho(s)-\sum_{r\in\mathcal{R}}|r|\rho(r)>-\lambda\,\sigma\rho(r_k).
\end{equation}
Both this inequality and the surplus bound are tight. The surplus returns to the free capacity of the same flush, so the decrease is recovered whenever a later candidate of density at least $\rho(r_k)$ occupies those slots. Neither setting guarantees global optimality, and the bound covers accepted replacements only: making room for a mandatory unfinished span evicts the weakest closed residents unconditionally.

Only rejected and displaced spans enter the hierarchy. Each group stores its own KV pairs for retained tokens at cache precision. These tokens participate in attention with unit mass and RoPE applied at their original positions. Appendix~\ref{app:implementation} specifies the boundary rules, scoring parameters, and reinsertion procedure.
```

### 正文与实现的对应关系

| 正文 | 修改时需保持的约定 | 源码 |
| --- | --- | --- |
| 压缩前分流 | 每层独立决定保留位置。池中每个 token 在缓存精度下保留独立的 K/V，按原位置读出。仅其余 token 进入语义路由，避免重复计入摘要。 | [_alpha_route_flush](../litgpt/log_kv_cache.py) · [read_exact_attention](../litgpt/log_kv_int8.py) |
| Span formation | 边界包括 `.!?;。！？；`、换行和 EOS。冒号、连字符和 `．` 不触发切分。位置中断、长度上限也会闭合片段。未闭合尾段占用同一个 $P$。 | [边界表](../litgpt/tokenizer.py) · [cut_spans](../litgpt/alpha_log_kv.py) |
| Span scoring | 用 flush 开始时的活跃簇中心估计新旧片段的不可压缩性。各组以 pre-RoPE key 到最近中心的归一化平方距离为 token 得分，取片段内最高四分之一的均值，再对得分最高的两个有效组求均值。无有效组时得分为零。 | [novelty_tok_scores](../litgpt/alpha_log_kv.py) |
| Pool maintenance | 仅此前已闭合的池内片段享受 1.1 倍加成。按单位得分排序，按整段严格比较。$\lambda$ 对应 `log_kv_alpha_swap_policy`：`full` 为 $\lambda=0$（Alpha F，换出不折价，$U$ 严格增加），`p3` 为 $\lambda=1$（正文配置，只折价最后一个换出段多腾出的槽位）。$\sigma$ 取空位与整段换出共同多腾出的容量，$\sigma<\lvert r_k\rvert$ 由收集的最小性给出。`p3_guard`（D11）只在新段密度严格高于所有换出段时折价，仍不恢复 $U$ 单调。 | [choose_spans](../litgpt/alpha_log_kv.py) · [consumed_swap_cost](../litgpt/alpha_log_kv.py) · [界的回归测试](../tests/test_alpha_log_kv.py) · [策略对照](alpha-logkv.md) |

## Appendix

附录包含实验设置、六档缓存分配表和实现细节。下文已含 `\appendix`，合入主文档时只保留一次声明，并保留正文引用的标签。

```latex
\appendix
\section{Appendix}
\label{app:details}

\subsection{Experimental Setup}
\label{app:setup}

\paragraph{Continued pretraining.}
We adapt Qwen3-8B-Base to the compressed cache with $K=12$, $B=740$, and no exact pool ($P=0$). We use packed 256K-token sequences from ProLong with a YaRN scaling factor of eight. Each sequence has a $0.3$ probability of receiving synthetic facts and retrieval questions.

We train for $2{,}000$ AdamW steps with weight decay $0.1$. Each step processes eight sequences, one per eight-GPU Ulysses group. The learning rate increases linearly to $5\times10^{-6}$ over 100 steps, then follows a cosine schedule with a minimum of $3\times10^{-6}$.

\paragraph{Inference.}
With the adapted weights frozen, we raise the cluster limit to $K=24$ and enable the exact pool with $P=2{,}048$ slots per layer. Both stages use a recent window of $W=2{,}048$ tokens and flush every $2{,}048$ tokens. In the default evaluation schedule, we disable YaRN at 32K. For longer contexts, we set the scaling factor to the target length divided by 32K, excluding the $1{,}024$ positions reserved for generation.

\subsection{Cache Allocation}
\label{app:budget}

At each evaluation length, a reference cache with $K=24$, $P=1{,}024$, and $B=364$ sets the resident KV byte limit. We double the pool size and choose the largest integer width $B$ that fits this limit (Table~\ref{tab:cache-allocation}). We recompute the depth for each candidate width because narrower levels can increase the required depth.

\begin{table}[!ht]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrr@{}}
\hline
Length & $N$ & $B$ & $L_{\mathrm{req}}$ & $L$ & $C(L)$ \\
\hline
32K  &    33,792 & 350 & 2 & 2 &  42,000 \\
64K  &    66,560 & 354 & 3 & 3 &  93,456 \\
128K &   132,096 & 356 & 4 & 4 & 196,512 \\
256K &   263,168 & 357 & 5 & 5 & 402,696 \\
512K &   525,312 & 358 & 6 & 6 & 816,240 \\
1M   & 1,049,600 & 358 & 7 & 6 & 816,240 \\
\hline
\end{tabular}
\caption{Cache allocation and nominal coverage for $K=24$ and $W=P=2{,}048$. The context limit $N$ includes the generation margin. $L_{\mathrm{req}}$ is the smallest depth satisfying $C(L)\geq N-W-P$. We allocate $L=\min(L_{\mathrm{req}},6)$ private levels and one shared level.}
\label{tab:cache-allocation}
\end{table}

The six-level cap limits each private summary to $2^6=64$ tokens. Only at 1M does the target $N-W-P=1{,}045{,}504$ exceed the allocated hierarchy's nominal coverage of $816{,}240$ tokens. The shared level accommodates this excess by merging entries while preserving total mass.

\paragraph{Byte accounting.}
We simulate INT8 quantization during training. At inference, we store 128-dimensional keys and values in both the hierarchy and the pool using one INT8 code per component and one BF16 scale per 32 components. Each KV pair thus occupies 272 bytes per group. Exact retention preserves individual pairs at this precision. The recent window stays at activation precision.

For one sequence and one layer with $G=8$ KV groups, the resident byte counts are
\[
\begin{aligned}
 A_{\mathrm{hier}} &= GK\big[(L+1)(297B+2)+2B\big],\\
 A_{\mathrm{pool}} &= P(272G+9).
\end{aligned}
\]
The 297 bytes per hierarchy entry include 25 bytes of metadata. Each cluster has a two-byte count per level, and each shared slot has a two-byte cluster tag. All groups share an eight-byte position and a validity byte per pool slot. Fixed buffers cancel in the comparison. Temporary workspaces contribute separately to peak memory.

\subsection{Implementation Details}
\label{app:implementation}

\paragraph{Semantic clustering.}
We set the maximum position penalty $\eta=1$, the gap scale $\tau=2{,}048$ tokens, and the direct assignment radius $R=1$. Ties favor the earliest token when selecting seeds and the lowest cluster index when assigning tokens.

\paragraph{Hierarchical merging.}
We set $\varepsilon=10^{-12}$ for both error normalization and span scoring. We break ties between splits in the order $t=2,1,3$. At the shared level, ties favor the pair with the earliest starting position. Each summary stores the minimum, maximum, and sum of its original token positions.

One Triton kernel fuses split selection and merging, with one program per block. A second kernel parallelizes shared-level updates across KV groups, with one program per group per sequence. Insertions within a group proceed sequentially because each update can change the lightest pair. Each search scans the $KB$ slots in parallel.

\paragraph{Exact span retention.}
We cap spans at 32 tokens and split before position gaps. Newlines and end-of-sequence markers close a span, as do ASCII periods, the ideographic full stop, and both ASCII and fullwidth exclamation marks, question marks, and semicolons. Colons and hyphens do not trigger a split. We precompute boundary token IDs after stripping trailing spaces, tabs, carriage returns, quotation marks, and closing brackets from each decoded token. No slots are reserved for a fixed prefix.

We set the retention multiplier to $\gamma=1.1$ and the surplus credit to $\lambda=1$. Only the last collected resident supplies surplus slots, so the credit uses a single density rather than a pro-rata share of $\mathcal{R}$. A rejected candidate leaves the eviction order unchanged. Ties in $\rho$ favor earlier spans for admission and later spans for eviction. When all scores are zero, candidates can only fill free slots. Displaced tokens can predate entries already in their destination cluster. We restore position order at level~$0$ of each affected cluster and update higher levels only through ordinary promotions.
```

### 附录与实现的对应关系

| 附录 | 修改时需保持的约定 | 配置与源码 |
| --- | --- | --- |
| Experimental Setup | 继续预训练用 $K=12$、$B=740$、$P=0$。正文 P3 在冻结权重上启用 $K=24$、$P=2{,}048$、$\lambda=1$，逐档 $B'$ 为 350、354、356、357、358、358。$\lambda=0$ 的 Alpha F 共用同一组 $B'$。 | [继续预训练](../exp/qwen8b-32k/arc_ulysses_256k_k12_gb8_2k.yaml) · [P3](../exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml) · [Alpha F](../exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml) |
| YaRN | 默认 `per_length` 在 32K 保留 `rope_adjustments: null`，64K 至 1M 依次使用 2、4、8、16、32 倍缩放，计算时不含生成余量。 | [评测入口](../eval.sh) · [overrides_for](../long_eval_plan.py) |
| Cache Allocation | $N$ 包含 1,024 个生成位置。每档以同长度 $P=1{,}024$、$B=364$ 的常驻字节数为上限，重算深度后取能容纳的最大整数宽度。 | [评测长度](../long_eval_plan.py) · [参考预算](../exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p1024_alpha_cache.yaml) · [逐档宽度](../exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_cache.yaml) |
| Byte accounting | 按单序列、单层计算层级缓存和精确池的常驻字节。固定缓冲区在比较中抵消，临时工作区另计入峰值。 | [shared_ladder_bytes](../litgpt/log_kv_int8.py) · [缓存分配](../litgpt/log_kv_cache.py) · [INT8 存储布局](logkv-v2.md) |
| Semantic clustering | $\eta=1$，$\tau=2{,}048$，$R=1$。选种同分时取位置最早的 token，分配同分时取编号最小的候选簇。 | [基础配置](../exp/qwen8b-32k/arc_gamma_k12_b128_p1024_2k.yaml#L39) · [位置排序](../litgpt/log_kv_cache.py#L5443) · [距离比较](../litgpt/log_kv_cache.py#L5589) |
| Hierarchical merging | 私有层融合切分与合并。共享层跨组并行，组内依次插入，每次需要合并时并行搜索候选。开销数字需引用同配置的实测结果。 | [Triton 更新](../litgpt/log_kv_updates_triton.py) |
| Exact span retention | 同分时优先接纳较早片段、换出较晚片段。延迟归档时仅重排受影响簇的第 0 层，上层按正常进位更新。 | [choose_spans](../litgpt/alpha_log_kv.py) · [_alpha_commit_joins](../litgpt/log_kv_cache.py) |
