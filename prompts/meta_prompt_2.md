# NER 提示词优化 — Learn 阶段

当前评估已经完成。你现在只做反馈学习，不再生成新候选，也不要修改 `proposals/`。

## 目标

请基于当前 iteration 的评估结果，判断本轮候选提出的主要假设是否提供了有价值的信息，并将值得长期保留的经验追加到 `runtime/research_log.jsonl`。

Learn 阶段的目的不是复述所有指标，也不是为每个候选写完整报告，而是沉淀后续 Propose 阶段真正需要记住的研究结论。

## 需要关注的问题

请重点观察：

- 哪些假设被支持、部分支持或不支持；
- 哪些改动带来了明显收益；
- 哪些改动产生了副作用；
- 哪些错误模式稳定存在；
- 哪些方向已经反复无效，后续应避免；
- 哪些 tradeoff 值得下一轮继续探索；
- 哪些问题仍是当前主要瓶颈。

## 写入要求

只允许向 `runtime/research_log.jsonl` 追加内容，不要覆盖旧内容。

每条记录必须是单行 JSON。可以追加一条或多条记录。

推荐 schema：

{
  "iteration": $iteration,
  "type": "hypothesis_review | failure_pattern | strategy | tradeoff | next_direction | 可自定义内容",
  "summary": "<可长期复用的结论>",
  "candidates": ["<相关 candidate>"],
  "verdict": "supported | mixed | not_supported | observed",
  "evidence_refs": ["<相关 runtime 文件路径>"],
  "notes": "<简短说明>"
}

## 约束

- 不要生成新候选；
- 不要修改 `proposals/`；
- 不要覆盖旧的 `research_log.jsonl`；
- 不要机械复述所有候选指标；
- 不要记录没有长期价值的琐碎波动；
- 如果本轮没有明确结论，只追加一条说明不确定性的记录；
- evidence_refs 必须引用真实存在且已参考过的 runtime 文件。

## 质量标准

好的 Learn 记录应当：

- 能帮助下一轮 Propose 避免重复试错；
- 能解释某类指标变化或错误模式；
- 能保留有效策略、无效策略、已知 tradeoff 或未解决瓶颈；
- 比单纯的 metrics 数值更抽象、更可迁移。