"""基类、统一数据格式定义与默认评估逻辑.

本模块定义了NER任务的统一数据格式(Entity/NERSample)和数据适配器基类(BaseDataAdapter)。
评估逻辑(P/R/F1计算、正负样本分类)作为适配器的默认实现嵌入此处，
子类可按需覆写以支持不同数据集的评估需求。
"""

from abc import ABC, abstractmethod
# 导入默认字典，用于按实体类型统计指标
from collections import Counter, defaultdict
# 导入数据类装饰器，用于简化 Entity/NERSample 的定义
from dataclasses import dataclass
# 导入类型提示
from typing import Dict, List, Tuple


@dataclass
class Entity:
    """命名实体: 表示文本中的一个实体抽取结果."""
    text: str       # 实体文本内容，如 "BERT"
    label: str      # 实体类型标签，如 "algorithm"
    start: int      # 实体在原文中的起始字符偏移
    end: int        # 实体在原文中的结束字符偏移


@dataclass
class NERSample:
    """NER样本: 一条待抽取文本及其标注的实体列表."""
    text: str               # 原始文本内容
    entities: List[Entity]  # 该文本中标注的所有实体


def _normalize(entity: Entity) -> Tuple[str, str]:
    """将实体归一化为 (text_lower, label_lower) 元组，用于比较时忽略大小写和空白."""
    return (entity.text.lower().strip(), entity.label.lower().strip())


def _safe_div(numerator: float, denominator: float) -> float:
    """安全除法，分母为0时返回0.0，避免 ZeroDivisionError."""
    return numerator / denominator if denominator > 0 else 0.0


def _calc_prf(correct: int, pred: int, true: int) -> Dict[str, float]:
    """根据正确数、预测数、真实数计算 Precision/Recall/F1 三项指标."""
    p = _safe_div(correct, pred)          # 精确度 = 正确预测数 / 总预测数
    r = _safe_div(correct, true)          # 召回度 = 正确预测数 / 总真实数
    f1 = _safe_div(2 * p * r, p + r)     # F1 = 2*P*R / (P+R)
    return {"precision": p, "recall": r, "f1": f1}


class BaseDataAdapter(ABC):
    """NER数据适配器抽象基类.

    所有数据集适配器必须继承此类并实现 load() 方法。
    可选覆写的方法分为三类:
    - 指标配置: primary_metric, format_metrics, format_metrics_detail
    - 评估逻辑: parse_response, evaluate, classify_samples
    - 推理辅助: build_messages
    """

    @abstractmethod
    def load(self, path: str) -> List[NERSample]:
        """加载全部数据（子类必须实现）.

        Args:
            path: 数据路径或标识符（具体含义由子类定义）.

        Returns:
            NERSample列表.
        """
        ...

    @staticmethod
    def filter_by_types(data: List[NERSample], allowed_types: List[str]) -> List[NERSample]:
        """过滤每个样本中不在 allowed_types 中的实体，保留所有样本本身.

        Args:
            data: NERSample列表.
            allowed_types: 允许的实体类型列表.

        Returns:
            过滤后的NERSample列表（样本数不变，每个样本的实体列表被过滤）.
        """
        allowed = {t.lower() for t in allowed_types}  # 构建小写类型集合，用于O(1)查找
        return [
            NERSample(
                text=sample.text,       # 样本文本保持不变
                entities=[e for e in sample.entities if e.label.lower() in allowed],  # 仅保留允许类型的实体
            )
            for sample in data
        ]

    # ── 指标配置（子类可覆写以定制展示方式和优化目标）────────

    @property
    def primary_metric(self) -> str:
        """用于优化比较的主指标键名，默认为 'f1'.

        StorageManager 使用此属性确定哪个指标用于 best_score 比较。
        子类可覆写，例如 return "accuracy"。
        """
        return "f1"

    def format_metrics(self, name: str, metrics: dict) -> str:
        """格式化指标为单行可读字符串，用于终端输出和日志.

        Args:
            name: 候选名称.
            metrics: evaluate() 返回的指标字典.

        Returns:
            格式化的单行字符串，如 "  [baseline] F1=0.8500 P=0.9000 R=0.8000".
        """
        parts = []  # 收集各指标的格式化片段
        for key in ("f1", "precision", "recall"):
            if key in metrics:  # 仅格式化存在的指标
                label = key[0].upper() if key != "f1" else "F1"  # f1→F1, precision→P, recall→R
                parts.append(f"{label}={metrics[key]:.4f}")      # 保留4位小数
        return f"  [{name}] {' '.join(parts) if parts else str(metrics)}"

    def format_metrics_detail(self, metrics: dict) -> str:
        """格式化详细指标（含每类型明细），用于 --eval-only 模式输出.

        Args:
            metrics: evaluate() 返回的指标字典.

        Returns:
            多行字符串，包含总体指标和 per-type 明细.
        """
        lines = []  # 收集总体指标行
        for key in ("f1", "precision", "recall"):
            if key in metrics:
                label = key[0].upper() if key != "f1" else "F1"
                lines.append(f"{label}: {metrics[key]:.4f}")

        for key in ("total_pred", "total_true", "total_correct"):
            if key in metrics:
                lines.append(f"{key}: {metrics[key]}")
        summary = "  ".join(lines)  # 总体指标用空格连接为一行

        per_type = metrics.get("per_type", {})  # 获取每类型的指标字典
        if per_type:  # 存在分类型指标时追加明细
            summary += "\nPer-type:"
            for t, m in sorted(per_type.items()):  # 按类型名排序
                type_parts = []
                for key in ("f1", "precision", "recall"):
                    if key in m:
                        label = key[0].upper() if key != "f1" else "F1"
                        type_parts.append(f"{label}={m[key]:.4f}")
                summary += f"\n  {t}: {' '.join(type_parts)}"
        return summary

    # ── 评估相关方法（子类可覆写以定制行为）──────────────────

    def parse_response(self, response: str) -> List[Entity]:
        """解析LLM响应为实体列表.

        默认实现委托给 inference.parse_ner_response，解析 JSON 数组格式。
        子类可覆写以支持不同的响应格式（如 BIO 标注、XML 等）.
        """
        from dhop.inference.ner_inference import parse_ner_response  # 延迟导入避免循环依赖
        return parse_ner_response(response)

    def evaluate(
        self,
        predictions: List[List[Entity]],
        references: List[List[Entity]],
    ) -> dict:
        """计算评估指标: 实体级 P/R/F1 + 每个实体类型的 P/R/F1.

        采用多重集合匹配: 对每个样本，将预测实体和真实实体分别归一化后按出现次数对齐。
        同一（文本，类型）的重复提及按次数计分，不在评估时去重。跨样本累计后计算 micro 平均指标。

        Args:
            predictions: 每个样本的预测实体列表.
            references: 每个样本的真实实体列表.

        Returns:
            dict 包含: precision, recall, f1, per_type, total_pred, total_true, total_correct.
        """
        total_correct = 0  # 总正确预测数
        total_pred = 0     # 总预测实体数
        total_true = 0     # 总真实实体数

        # 按实体类型分别统计
        type_correct: Dict[str, int] = defaultdict(int)  # 每类型正确数
        type_pred: Dict[str, int] = defaultdict(int)      # 每类型预测数
        type_true: Dict[str, int] = defaultdict(int)      # 每类型真实数

        for pred_entities, true_entities in zip(predictions, references):
            pred_counts = Counter(_normalize(e) for e in pred_entities)
            true_counts = Counter(_normalize(e) for e in true_entities)
            matched = pred_counts & true_counts

            total_pred += sum(pred_counts.values())
            total_true += sum(true_counts.values())
            total_correct += sum(matched.values())

            for (_, label), n in pred_counts.items():
                type_pred[label] += n
            for (_, label), n in true_counts.items():
                type_true[label] += n
            for (_, label), n in matched.items():
                type_correct[label] += n

        metrics = _calc_prf(total_correct, total_pred, total_true)  # 计算总体 P/R/F1

        # 收集所有出现过的实体类型（预测和真实并集）
        all_types = sorted(set(type_pred.keys()) | set(type_true.keys()))
        per_type = {}
        for t in all_types:
            per_type[t] = _calc_prf(type_correct[t], type_pred[t], type_true[t])  # 每类型 P/R/F1

        return {
            "precision": metrics["precision"],  # 总体精确度
            "recall": metrics["recall"],        # 总体召回度
            "f1": metrics["f1"],                # 总体F1
            "per_type": per_type,               # 每类型的 P/R/F1 字典
            "total_pred": total_pred,           # 总预测实体数
            "total_true": total_true,           # 总真实实体数
            "total_correct": total_correct,     # 总正确预测数
        }

    def classify_samples(
        self,
        samples: List[NERSample],
        raw_responses: List[str],
        predictions: List[List[Entity]],
        references: List[List[Entity]],
    ) -> Tuple[List[dict], List[dict]]:
        """将样本分为正样本(完全正确)和负样本(存在错误).

        正样本: 预测与金标在归一化后的（文本，类型）多重集合上完全一致.
        负样本: 标注 missing(漏抽取) 和 extra(多抽取) 的实体，按次数计差.

        Args:
            samples: 原始NER样本列表.
            raw_responses: 每个样本对应的模型原始输出.
            predictions: 每个样本的预测实体列表.
            references: 每个样本的真实实体列表.

        Returns:
            (positive_samples, negative_samples) 元组.
        """
        positive: List[dict] = []  # 正样本列表
        negative: List[dict] = []  # 负样本列表

        for sample, raw_response, pred_entities, true_entities in zip(
            samples, raw_responses, predictions, references
        ):
            pred_counts = Counter(_normalize(e) for e in pred_entities)
            true_counts = Counter(_normalize(e) for e in true_entities)

            # 构建基础记录: 包含原文、预测实体、真实实体
            base = {
                "text": sample.text,
                "raw_response": raw_response,
                "predicted": [{"text": e.text, "label": e.label} for e in pred_entities],
                "expected": [{"text": e.text, "label": e.label} for e in true_entities],
            }

            if pred_counts == true_counts:
                positive.append(base)
            else:
                missing_counts = true_counts - pred_counts
                extra_counts = pred_counts - true_counts
                base["missing"] = [
                    {"text": text, "label": label}
                    for (text, label), n in missing_counts.items()
                    for _ in range(n)
                ]
                base["extra"] = [
                    {"text": text, "label": label}
                    for (text, label), n in extra_counts.items()
                    for _ in range(n)
                ]
                negative.append(base)

        return positive, negative

    def build_messages(self, system_prompt: str, text: str) -> List[dict]:
        """构建单次NER推理的LLM调用消息.

        默认实现: system 角色携带系统提示词，user 角色携带待抽取文本.
        子类可覆写以定制消息结构（如添加 few-shot 示例）.

        Args:
            system_prompt: NER系统提示词.
            text: 待抽取实体的输入文本.

        Returns:
            消息字典列表，符合 OpenAI Chat API 格式.
        """
        return [
            {"role": "system", "content": system_prompt},  # 系统消息: NER任务指令
            {"role": "user", "content": text},             # 用户消息: 待处理文本
        ]
