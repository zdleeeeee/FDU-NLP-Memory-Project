import os
import argparse
import json
from collections import defaultdict
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

from mem0.memory.utils import extract_json

load_dotenv()

# Qwen client via DashScope (OpenAI-compatible)
client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

ACCURACY_PROMPT = """
Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given:
(1) a question,
(2) a gold (ground truth) answer,
(3) a generated answer.

Label as CORRECT if the generated answer conveys the same key information as the gold answer, even if phrased differently or includes extra details. For dates, accept equivalent expressions (e.g., "May 7" vs "7 May").

Provide your judgment in STRICT JSON format with only one key: "label", whose value is either "CORRECT" or "WRONG". Do not output anything else.

Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}
""".strip()


def evaluate_llm_judge(question, gold_answer, generated_answer):
    """Evaluate using Qwen via DashScope (inlined call)."""
    try:
        response = client.chat.completions.create(
            model="qwen-turbo",  # or qwen-max, qwen-turbo based on need
            messages=[
                {
                    "role": "user",
                    "content": ACCURACY_PROMPT.format(
                        question=question,
                        gold_answer=gold_answer,
                        generated_answer=generated_answer,
                    ),
                }
            ],
            extra_body={"enable_thinking": False},
            temperature=0.0,
        )
        raw_output = response.choices[0].message.content.strip()
        
        # Extract JSON (robust to surrounding text)
        json_str = extract_json(raw_output)
        result = json.loads(json_str)
        label = result["label"]
        return 1 if label == "CORRECT" else 0

    except Exception as e:
        print(f"Error in LLM judge: {e}")
        print(f"Raw output: {raw_output}")
        # Fallback: conservative judgment
        return 0


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG results using Qwen as LLM judge")
    parser.add_argument(
        "--input_file",
        type=str,
        default="results/default_run_v4_k30_new_graph.json",
        help="Path to the input dataset file",
    )
    args = parser.parse_args()

    dataset_path = args.input_file
    output_path = f"results/llm_judge_{dataset_path.split('/')[-1]}"

    with open(dataset_path, "r") as f:
        data = json.load(f)

    LLM_JUDGE = defaultdict(list)
    RESULTS = {}

    index = 0
    for k, v in data.items():
        for x in v:
            question = x["question"]
            gold_answer = x["answer"]
            generated_answer = x["response"]
            category = x["category"]

            if int(category) == 5:
                continue

            label = evaluate_llm_judge(question, gold_answer, generated_answer)
            LLM_JUDGE[category].append(label)

            RESULTS[index] = {
                "question": question,
                "gt_answer": gold_answer,
                "response": generated_answer,
                "category": category,
                "llm_label": label,
            }

            # Save after each item for safety
            with open(output_path, "w") as f:
                json.dump(RESULTS, f, indent=4)

            # Print running accuracy
            print("All categories accuracy:")
            for cat, results in LLM_JUDGE.items():
                acc = np.mean(results)
                print(f"  Category {cat}: {acc:.4f} ({sum(results)}/{len(results)})")
            print("-" * 50)
            index += 1

    # Final save and summary
    with open(output_path, "w") as f:
        json.dump(RESULTS, f, indent=4)

    print("\nFINAL SUMMARY")
    print("PATH:", dataset_path)
    print("-" * 50)
    for cat in sorted(LLM_JUDGE.keys()):
        results = LLM_JUDGE[cat]
        print(f"Category {cat}: {np.mean(results):.4f} ({sum(results)}/{len(results)})")


if __name__ == "__main__":
    main()