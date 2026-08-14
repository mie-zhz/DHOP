"""NER推理模块: 消息构建、响应解析和批量推理."""

from __future__ import annotations  # 支持延迟类型注解（Python 3.10+ 可选）

import json                    # JSON 解析
import logging                 # 日志记录
import re                      # 正则表达式，用于从响应中提取 JSON 数组
from typing import TYPE_CHECKING, List, Tuple  # TYPE_CHECKING 用于类型提示时不实际导入

from dhop.inference.base import Entity, NERSample  # 实体和样本数据类型
from dhop.llm.client import LLMClient        # 异步 LLM 客户端

# 仅在类型检查时导入，避免运行时循环依赖
if TYPE_CHECKING:
    from dhop.inference.base import BaseDataAdapter

logger = logging.getLogger(__name__)  # 当前模块的日志记录器


def build_messages(system_prompt: str, text: str) -> List[dict]:
    """构建单次NER推理的LLM调用消息（默认实现，适配器可覆写）.

    Args:
        system_prompt: NER 系统提示词（含实体类型定义）.
        text: 待抽取实体的输入文本.

    Returns:
        符合 OpenAI Chat API 格式的消息列表.
    """
    return [
        {"role": "system", "content": system_prompt},  # 系统消息: NER 任务指令
        {"role": "user", "content": text},             # 用户消息: 待处理文本
    ]


def parse_ner_response(response: str) -> List[Entity]:
    """解析 LLM 响应文本为实体列表，支持容错提取.

    解析策略（按优先级）:
      1. 尝试对整个响应做 json.loads
      2. 用正则提取第一个 JSON 数组 [...] 再解析
      3. 均失败则返回空列表并记录警告

    Args:
        response: LLM 的原始输出文本.

    Returns:
        实体列表，每个实体的 start/end 设为 0（LLM 输出不含偏移信息）.
    """
    entities: List[Entity] = []  # 解析结果

    # 第一步: 尝试直接解析整个响应为 JSON
    parsed = None
    try:
        parsed = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        pass  # 解析失败，继续尝试正则提取

    # 第二步: 正则提取响应中的第一个 JSON 数组 [...]
    if parsed is None:
        match = re.search(r"\[.*\]", response, re.DOTALL)  # re.DOTALL 使 . 匹配换行
        if match:
            try:
                parsed = json.loads(match.group())  # 提取到的子串再次尝试 JSON 解析
            except (json.JSONDecodeError, TypeError):
                pass  # 仍然失败，最终返回空列表

    # 验证解析结果必须是列表
    if not isinstance(parsed, list):
        logger.warning("Failed to parse NER response: %s", response[:200])  # 仅记录前200字符
        return entities

    # 遍历列表中的每个元素，提取 text 和 label 字段
    for item in parsed:
        if not isinstance(item, dict):  # 跳过非字典元素
            continue
        text = item.get("text", "")    # 实体文本
        label = item.get("label", "")  # 实体类型
        if text and label:             # 仅当两个字段都非空时创建实体
            entities.append(Entity(text=str(text), label=str(label), start=0, end=0))

    return entities


async def batch_inference(
    client: LLMClient,
    samples: List[NERSample],
    system_prompt: str,
    adapter: BaseDataAdapter | None = None,
) -> Tuple[List[str], List[List[Entity]]]:
    """对一批样本执行 NER 推理.

    为每个样本构建消息，通过 LLM 客户端并行推理，再解析响应为实体列表.
    消息构建和响应解析可通过适配器定制.

    Args:
        client: 异步 LLM 客户端实例.
        samples: 待推理的 NER 样本列表.
        system_prompt: NER 系统提示词（实体类型已内联）.
        adapter: 数据适配器，为 None 时使用本模块的默认函数.

    Returns:
        二元组:
        - 每个样本对应的原始响应文本，长度与 samples 一致.
        - 每个样本对应的实体列表，长度与 samples 一致.
    """
    # 构建所有样本的消息
    if adapter is not None:
        # 使用适配器定制的方法构建消息
        all_messages = [adapter.build_messages(system_prompt, s.text) for s in samples]
    else:
        # 使用本模块默认的 build_messages
        all_messages = [build_messages(system_prompt, s.text) for s in samples]

    responses = await client.batch_chat(all_messages)  # 并行发送所有请求

    # 解析所有响应为实体列表
    if adapter is not None:
        return responses, [adapter.parse_response(resp) for resp in responses]  # 适配器定制解析
    return responses, [parse_ner_response(resp) for resp in responses]          # 默认解析


async def run_ner_inference(
    client: LLMClient,
    samples: List[NERSample],
    prompt_text: str,
    adapter: BaseDataAdapter | None = None,
) -> Tuple[List[str], List[List[Entity]]]:
    """完整的 NER 推理流水线: 接收提示词文本，返回所有样本的实体抽取结果.

    Args:
        client: 异步 LLM 客户端实例.
        samples: 待推理的 NER 样本列表.
        prompt_text: 系统提示词文本（实体类型应已直接写在其中）.
        adapter: 数据适配器，为 None 时使用默认推理和解析逻辑.

    Returns:
        二元组:
        - 每个样本对应的原始响应文本.
        - 每个样本对应的实体列表.
    """
    return await batch_inference(client, samples, prompt_text, adapter=adapter)
