# qwen_client.py
import os
from openai import OpenAI
from dotenv import load_dotenv
from logger import get_logger

load_dotenv()
logger = get_logger(__name__)

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

WRAP_WIDTH = 60

def logger_txt(text: str):
    lines = text.split("\n")
    out_lines = []
    for raw in lines:
        if len(raw) <= WRAP_WIDTH:
            out_lines.append(raw)
            continue
        start = 0
        while start < len(raw):
            limit = start + WRAP_WIDTH
            if limit >= len(raw):
                out_lines.append(raw[start:])
                break
            split_pos = raw.rfind(" ", start, limit + 1)
            if split_pos == -1:
                split_pos = limit
            out_lines.append(raw[start:split_pos].rstrip())
            start = split_pos + 1
    for line in out_lines:
        logger.debug(line)


def call_qwen(
    messages: list[dict[str, str]],
    model: str = "qwen-plus",
    enable_thinking: bool = True,
) -> str:
    """
    调用 Qwen 模型，支持 reasoning 思考过程（仅流式），返回完整回复。
    所有输出通过 logger 控制，无 print。
    """
    if not client.api_key:
        raise ValueError("DASHSCOPE_API_KEY not found in environment variables")
    
    logger.debug("=" * WRAP_WIDTH)
    logger.debug("prompt:")
    logger_txt(messages[0]["content"])

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            extra_body={"enable_thinking": enable_thinking},
            stream=True,
        )

        full_answer = ""
        full_reasoning = ""
        is_answering = False

        for chunk in completion:
            delta = chunk.choices[0].delta

            # 收集 reasoning（思考过程）
            if (
                hasattr(delta, "reasoning_content")
                and delta.reasoning_content
                and enable_thinking
            ):
                full_reasoning += delta.reasoning_content
                if not is_answering:
                    logger.debug("开始接收思考过程...")
                    is_answering = True

            # 收集正式回答
            if hasattr(delta, "content") and delta.content:
                full_answer += delta.content

        if full_reasoning.strip():
            logger.debug("=" * WRAP_WIDTH)
            logger.debug(f"Reasoning:")
            logger_txt(full_reasoning)
            logger.debug("=" * WRAP_WIDTH)
        full_answer = full_answer.strip()
        logger.debug("=" * WRAP_WIDTH)
        logger.debug(f"Answer:")
        logger_txt(full_answer)
        logger.debug("=" * WRAP_WIDTH)

        return full_answer.strip()

    except Exception as e:
        logger.error(f"Qwen API call failed: {e}")
        raise
