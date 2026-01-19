# convert_answer_answer.py
import json
from pathlib import Path
from logger import get_logger

logger = get_logger(Path(__file__).stem)


def main():
    GOLD_PATH = None  # 原始的locomo10.json路径
    PRED_PATH = None  # 生成的结果的路径
    OUTPUT_PATH = None  # 输出格式转化后的结果的路径

    assert (
        GOLD_PATH is not None and PRED_PATH is not None and OUTPUT_PATH is not None
    ), "请设置输入和输出路径"

    # Load files
    logger.info(f"Loading gold file: {GOLD_PATH}")
    with open(GOLD_PATH, "r", encoding="utf-8") as f:
        gold_data = json.load(f)

    logger.info(f"Loading predictions: {PRED_PATH}")
    with open(PRED_PATH, "r", encoding="utf-8") as f:
        pred_data = json.load(f)

    # Build gold map: (sample_id, question) -> {"answer": ..., "category": ...}
    gold_map = {}
    for item in gold_data:
        sid = item.get("sample_id")
        if not sid or "qa" not in item:
            continue
        for qa in item["qa"]:
            if "question" in qa and "answer" in qa:
                key = (sid, qa["question"])
                # Use .get() to allow missing category (default -1)
                cat = qa.get("category", -1)
                gold_map[key] = {"answer": str(qa["answer"]).strip(), "category": cat}

    # Convert predictions
    output_list = []
    total = 0
    matched = 0

    for item in pred_data:
        sid = item.get("sample_id")
        if not sid or "qa" not in item:
            continue
        for qa in item["qa"]:
            if "question" not in qa or "answer" not in qa:
                continue
            key = (sid, qa["question"])
            total += 1

            if key not in gold_map:
                logger.warning(
                    f"Gold entry not found for sample_id={sid}, question={qa['question'][:60]}..."
                )
                continue

            gold_entry = gold_map[key]
            output_list.append(
                {
                    "question": qa["question"],
                    "answer": gold_entry["answer"],  # ← 标准答案
                    "response": str(
                        qa["answer"]
                    ).strip(),  # ← 模型生成的回答（原 predictions 中的 "answer"）
                    "category": gold_entry["category"],
                }
            )
            matched += 1

    logger.info(f"Processed {total} prediction entries, matched {matched} with gold.")

    # Save output
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output_list, f, indent=2, ensure_ascii=False)

    logger.info(f"Converted data saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
