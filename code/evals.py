import argparse
import json
from collections import defaultdict
from tqdm import tqdm

from metrics.llm_judge import evaluate_llm_judge
from metrics.utils import calculate_bleu_scores, calculate_metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG results (single-threaded)")
    parser.add_argument(
        "--input_file",
        type=str,
        default=r"请输入文本",
        help="Path to the input dataset file"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=r"请输入文本",
        help="Path to save the evaluation results"
    )
    args = parser.parse_args()

    # Load data: list of prediction items
    with open(args.input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    category_results = defaultdict(list)  # 可选：按类别分组统计

    # Process each item sequentially
    for item in tqdm(data, desc="Evaluating"):
        gt_answer = str(item["answer"])
        pred_answer = str(item["response"])
        category = str(item["category"])
        question = str(item["question"])

        # Skip category 5
        if category == "5":
            continue

        if not gt_answer:
            continue

        # Calculate metrics
        metrics = calculate_metrics(pred_answer, gt_answer)
        bleu_scores = calculate_bleu_scores(pred_answer, gt_answer)
        llm_score = evaluate_llm_judge(question, gt_answer, pred_answer)

        # Build result entry
        result_item = {
            "question": question,
            "answer": gt_answer,
            "response": pred_answer,
            "category": category,
            "bleu_score": bleu_scores["bleu1"],
            "f1_score": metrics["f1"],
            "llm_score": llm_score,
        }
        results.append(result_item)
        category_results[category].append(result_item)

    # Save full results
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"✅ Evaluation completed. Results saved to {args.output_file}")

    # Optional: Print per-category averages
    print("\n📊 Per-category average scores:")
    for cat, items in category_results.items():
        avg_bleu = sum(i["bleu_score"] for i in items) / len(items)
        avg_f1 = sum(i["f1_score"] for i in items) / len(items)
        avg_llm = sum(i["llm_score"] for i in items) / len(items)
        print(f"  Category {cat}: BLEU-1 = {avg_bleu:.4f}, F1 = {avg_f1:.4f}, LLM = {avg_llm:.4f}")  # ← 这里加上 LLM

     # ✅ 新增：打印总体平均分（所有非 category 5 的样本）
    total_items = len(results)
    if total_items > 0:
        overall_bleu = sum(i["bleu_score"] for i in results) / total_items
        overall_f1 = sum(i["f1_score"] for i in results) / total_items
        overall_llm = sum(i["llm_score"] for i in results) / total_items
        print(f"\n📈 Overall average (total {total_items} samples):")
        print(f"  BLEU-1 = {overall_bleu:.4f}, F1 = {overall_f1:.4f}, LLM = {overall_llm:.4f}")


if __name__ == "__main__":
    main()