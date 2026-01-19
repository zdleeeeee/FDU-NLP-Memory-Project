import json
import re
import math
from collections import Counter, defaultdict
from pathlib import Path
from logger import get_logger

logger = get_logger(Path(__file__).stem)

def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punctuation(text):
        return re.sub(r'[^\w\s]', ' ', text)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punctuation(lower(s)))).strip()

def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return (2 * precision * recall) / (precision + recall)

def exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)

def main():
    GOLD_PATH = Path("conv-26/locomo10.json")
    PRED_PATH = Path("results-31-enhanced/predictions.json")

    try:
        with open(GOLD_PATH, "r", encoding="utf-8") as f:
            gold_list = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load gold data from {GOLD_PATH}: {e}")
        return

    try:
        with open(PRED_PATH, "r", encoding="utf-8") as f:
            pred_list = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load predictions from {PRED_PATH}: {e}")
        return

    # Build maps from (sample_id, question) -> answer and category
    gold_map = {}
    category_map = {}
    for item in gold_list:
        sample_id = item.get("sample_id")
        if not sample_id or "qa" not in item:
            continue
        for qa in item["qa"]:
            if "question" in qa and "answer" in qa:
                key = (sample_id, qa["question"])
                gold_map[key] = str(qa["answer"]).strip()
                # Safely get category; default to -1 if missing
                cat = qa.get("category", -1)
                category_map[key] = cat

    total = 0
    f1_sum = 0.0
    em_sum = 0
    # Store (f1, category) for each valid sample
    samples_with_category = []

    for item in pred_list:
        sample_id = item.get("sample_id")
        if not sample_id or "qa" not in item:
            continue
        for qa in item["qa"]:
            if "question" not in qa or "answer" not in qa:
                continue
            key = (sample_id, qa["question"])
            pred_ans = str(qa["answer"]).strip()

            if key not in gold_map:
                logger.warning(f"No gold answer for sample_id={sample_id}, question={qa['question'][:60]}...")
                continue

            gold_ans = gold_map[key]
            f1 = f1_score(pred_ans, gold_ans)
            em = exact_match_score(pred_ans, gold_ans)

            f1_sum += f1
            em_sum += int(em)
            total += 1
            cat = category_map.get(key, -1)
            samples_with_category.append((f1, cat))

    if total == 0:
        logger.error("No valid QA pairs evaluated.")
        return

    avg_f1 = 100.0 * f1_sum / total
    avg_em = 100.0 * em_sum / total

    # === F1 分布 bins ===
    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    bin_labels = ["[0.0, 0.2)", "[0.2, 0.4)", "[0.4, 0.6)", "[0.6, 0.8)", "[0.8, 1.0]"]

    # Count per bin and per category
    bin_category_counts = defaultdict(lambda: defaultdict(int))  # bin_index -> category -> count
    bin_total_counts = [0] * len(bin_labels)

    for f1, cat in samples_with_category:
        clamped = max(0.0, min(1.0, f1))
        assigned_bin = None
        for i in range(len(bins) - 1):
            if bins[i] <= clamped < bins[i + 1]:
                assigned_bin = i
                break
        if assigned_bin is None and math.isclose(clamped, 1.0):
            assigned_bin = len(bins) - 2  # last bin [0.8, 1.0]

        if assigned_bin is not None:
            bin_category_counts[assigned_bin][cat] += 1
            bin_total_counts[assigned_bin] += 1

    # === 打印结果 ===
    logger.info("=" * 60)
    logger.info(f"Evaluated {total} QA pairs")
    logger.info(f"Average F1 Score: {avg_f1:.2f}")
    logger.info(f"Exact Match (EM): {avg_em:.2f}")
    logger.info("\nF1 Score Distribution by Category:")

    all_categories = sorted({cat for counts in bin_category_counts.values() for cat in counts.keys()})
    header = "Interval".ljust(12) + "Total".ljust(8)
    for cat in all_categories:
        header += f"Cat{cat}".ljust(8)
    logger.info(header)
    logger.info("-" * len(header))

    for i, label in enumerate(bin_labels):
        total_in_bin = bin_total_counts[i]
        row = label.ljust(12) + str(total_in_bin).ljust(8)
        for cat in all_categories:
            cnt = bin_category_counts[i].get(cat, 0)
            row += str(cnt).ljust(8)
        percentage = 100.0 * total_in_bin / total if total > 0 else 0
        logger.info(f"{row} ({percentage:.1f}%)")

    logger.info("=" * 60)

if __name__ == "__main__":
    main()