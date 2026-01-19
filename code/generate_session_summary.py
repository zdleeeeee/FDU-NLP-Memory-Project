import json
from pathlib import Path
from logger import get_logger
from prompt import CONVERSATION_SUMMARY_PROMPT
from qwen_calling import call_qwen  # 替换为你实际的调用函数

logger = get_logger("merge_summaries")

# === 配置路径 ===
INPUT_PATH = None  # 带有dialog的summary的目标路径
OUTPUT_PATH = None  # 带有session的summary的目标路径
assert INPUT_PATH is not None and OUTPUT_PATH is not None, "请设置输入和输出路径"


def generate_conversation_summary(segments, date, year, time):
    summaries = [seg["summary"] for seg in segments if seg.get("summary", "").strip()]
    if not summaries:
        return "(no content to summarize)"
    if len(summaries) == 1:
        return summaries[0]

    context_line = f"on {date} {year} at {time}"
    segment_summaries = "\n".join(f"- {s}" for s in summaries)

    prompt = CONVERSATION_SUMMARY_PROMPT.format(
        context_line=context_line,
        segment_summaries=segment_summaries
    )

    # 调用模型
    response = call_qwen([{"role": "user", "content": prompt}], model="qwen-plus")
    return response.strip()


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    total_conversations = 0

    for item_idx, item in enumerate(data):
        logger.info(f"Processing sample {item_idx + 1}/{len(data)}")
        for conv in item.get("conversation", []):
            # 提取必要元信息
            date = conv.get("date", "")
            year = conv.get("year", "")
            time = conv.get("time", "")
            segments = conv.get("session", [])

            if not segments:
                continue

            # 生成会话级摘要
            conv_summary = generate_conversation_summary(segments, date, year, time)
            conv["summary"] = conv_summary

            total_conversations += 1

        # 可选：每处理一个样本就保存（防中断）
        with open(OUTPUT_PATH, "w", encoding="utf-8") as f_out:
            json.dump(data, f_out, ensure_ascii=False, indent=2)

    logger.info(f"✅ Added conversation-level summaries to {total_conversations} sessions.")
    print(f"Output saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()