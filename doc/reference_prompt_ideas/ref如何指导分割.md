# Reference 到底应该如何指导分割

## 核心判断

现有 reference prompt 论文大多不是把 reference feature 直接加到 query feature 上，而是先把 reference 转换成某种更明确的中间表示：

```text
memory
prompt token
prototype
task embedding
coarse mask / point / box
similarity prior
```

这说明一个关键问题：

```text
Reference 需要先被解释成“本次任务的目标提示”，再进入分割模型。
```

如果只是：

```text
reference token -> cross-attention -> query res5
```

模型可能知道有 reference 参与，但不一定知道 reference 代表当前文本目标。

## 现有方法的抽象归类

| 类别 | Reference 最终变成什么 | 代表方向 | 对 BiomedParse 的启发 |
|---|---|---|---|
| Memory | 记忆 token | Retrieval-Augmented SAM2、SAM2 memory 方法 | 可借鉴“只读参考记忆”，但 BiomedParse 没有原生 memory |
| Prompt token | decoder prompt | VRP-SAM、VLP-SAM | 更适合接入 decoder，不直接破坏 image feature |
| Prototype | 目标模板 | FCP、prototype matching | 适合做 query-reference 空间对应 |
| Task embedding | 任务说明 | Iris / Show and Segment | 适合医学 in-context segmentation |
| Coarse prompt | 点、框、粗 mask | SAM-MPA、SAM2-SGP | 适合把 reference 先转成空间明确提示 |
| Similarity prior | 热力图 / attention bias | similarity memory / few-shot matching | 适合 BiomedParse 的 dense prompt |

## 对当前 BiomedParse 的问题诊断

目前直接 dense cross-attention 的弱点：

```text
1. reference 修改 query feature，但没有显式空间对应。
2. correct reference 与 wrong reference 差距小。
3. reference 影响是无条件注入，容易提高召回但降低 Dice。
4. res5 分辨率低，不适合边界和小病灶。
5. 没有强制 reference 与 text prompt 对齐。
```

因此，不建议继续只堆 cross-attention 层。下一版应该把 reference 转成更可解释的分割提示。

## 推荐路线：Text-guided Reference Similarity Prior

把 reference 转成文本约束下的空间热力图，再交给 BiomedParse decoder。

流程：

```text
Reference image + mask
        ↓
foreground / boundary / background prototypes

Text prompt
        ↓
text embedding

Query image
        ↓
multi-scale query features

Reference prototypes + text embedding
        ↓
text-conditioned visual prototypes
        ↓
query-reference dense similarity maps
        ↓
dense spatial prompt / logit bias / decoder attention bias
        ↓
BiomedParse decoder
```

关键转变：

```text
从“reference 直接改 feature”
变成“reference 生成空间明确的目标提示”
```

## 三方约束

Reference 的有效性应同时满足三种一致性：

```text
1. Ref ↔ Query: 参考目标和 query 局部区域外观相似。
2. Ref ↔ Text: reference mask 内目标与文本语义一致。
3. Query ↔ Text: query 响应区域与文本语义一致。
```

一个简单融合分数：

```text
S_final(x) =
    S_ref_query(x)
  * S_query_text(x)
  * Q_ref_text
```

这样可以抑制：

- 同设备但 wrong class reference；
- 灰度相似但语义不对的区域；
- reference 质量差导致的全图误激活。

## 接入 BiomedParse 的三种方式

### 方式 A：Logit Bias

```text
L_final = L_text + γ * S_final
```

优点：

- 实现最快；
- 对原模型破坏最小；
- 适合作为第一版验证。

缺点：

- 对边界帮助有限；
- 主要提升召回。

### 方式 B：Decoder Attention Bias

```text
Attention = softmax(QK + B_ref)
```

其中 `B_ref` 来自 reference similarity map。

优点：

- 让 decoder 更关注 reference 匹配区域；
- 比 logit bias 更深入。

缺点：

- 需要改 decoder attention。

### 方式 C：Prompt Token + Dense Map

```text
reference prototypes -> prompt tokens
similarity map -> dense spatial prompt
prompt tokens + dense prompt -> decoder
```

优点：

- 同时保留全局任务信息和局部空间信息；
- 更接近论文主方法。

缺点：

- 实现复杂，需要更完整消融。

## 推荐第一版

先做：

```text
foreground prototype
background prototype
boundary prototype
text-conditioned projection
multi-scale similarity maps
logit-level fusion
```

原因：

```text
这版足以验证 reference 是否能提供空间明确的目标提示。
如果 logit-level similarity prior 都没有正收益，再做复杂 decoder fusion 意义不大。
```

## 必须对比的 baseline

```text
1. Text-only BiomedParse
2. Direct dense cross-attention
3. Reference similarity map only
4. Text-conditioned reference similarity map
5. Foreground-background contrast
6. Full method
```

还要做：

```text
correct reference
wrong reference
random reference
no reference
```

理想结果：

```text
correct ref > no ref ≈ text-only > wrong/random ref
```

如果 wrong/random 也明显提升，说明方法仍只是 recall trigger，不是语义 reference。

## 讨论点

1. Reference 应该先生成 `prompt token`，还是先生成 `similarity map`？
2. BiomedParse decoder 是否方便加入 attention bias？
3. text-conditioned prototype 是用 text embedding 做加法、concat MLP，还是 cross-attention？
4. similarity prior 是作为训练模块，还是可训练很少参数的后处理模块？

## 当前结论

Reference 指导分割的最合理路径不是继续直接注入 query res5，而是：

```text
reference image-mask
→ text-conditioned target representation
→ query 上的空间相似度 / dense prompt
→ BiomedParse decoder 验证和细化
```

这条路更符合已有成功方法，也更容易解释 correct/wrong reference 的差异。
