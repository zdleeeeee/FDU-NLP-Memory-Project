# estimate_length.py
import json
import tiktoken
from pathlib import Path

from logger import get_logger

logger = get_logger(Path(__file__).stem)

def count_tokens(text: str, model: str = "gpt-4") -> int:
    """使用 tiktoken 估算 token 数量（兼容 Qwen/DashScope 可用 cl100k_base）"""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))

def main():
    locomo_path = None
    assert locomo_path is not None, "请设置输入和输出路径"
    with open("./conv-26/locomo10.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    if not data:
        logger.info("数据集为空")
        return

    first_conv = data[0]
    total_chars = 0
    total_tokens = 0
    message_count = 0

    # 遍历所有 session（session_1, session_2, ...）
    for key in first_conv["conversation"]:
        if key.startswith("session_") and not key.endswith("_date_time"):
            session = first_conv["conversation"][key]
            for turn in session:
                text = turn.get("text", "")
                total_chars += len(text)
                total_tokens += count_tokens(text)
                message_count += 1

    logger.info(f"=== 第一个 conversation 统计 ===")
    logger.info(f"总消息数: {message_count}")
    logger.info(f"总字符数: {total_chars}")
    logger.info(f"估算 token 数 (cl100k_base): {total_tokens}")
    logger.info(f"平均每条消息: {total_chars / message_count:.1f} 字符")

if __name__ == "__main__":
    main()