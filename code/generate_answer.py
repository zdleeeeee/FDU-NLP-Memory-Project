# generate_answers.py

import json
from pathlib import Path
from models import RetrievedContext, QAPair, PredictionOutput
from prompt import ANSWER_PROMPT
from qwen_calling import call_qwen
from logger import get_logger

logger = get_logger(__name__)


def format_context(texts: list[str]) -> str:
    if not texts:
        return "(No relevant dialogue found.)"
    return "\n".join(f"- {t}" for t in texts)


def main():
    CONTEXT_PATH = None  # 含有检索dialog的question的json
    OUTPUT_PATH = None  # 结果的输出路径

    assert CONTEXT_PATH is not None and OUTPUT_PATH is not None, "请设置输入和输出路径"

    OUTPUT_PATH.parent.mkdir(exist_ok=True)

    logger.info(f"Loading retrieved contexts from {CONTEXT_PATH}")
    with open(CONTEXT_PATH, "r", encoding="utf-8") as f:
        raw_contexts = json.load(f)
        contexts = [RetrievedContext(**item) for item in raw_contexts]

    # Group by sample_id
    grouped: dict[str, list[RetrievedContext]] = {}
    for ctx in contexts:
        if ctx.sample_id not in grouped:
            grouped[ctx.sample_id] = []
        grouped[ctx.sample_id].append(ctx)

    results: list[PredictionOutput] = []

    for sample_id, ctx_list in grouped.items():
        qa_pairs: list[QAPair] = []
        for ctx in ctx_list:
            prompt = ANSWER_PROMPT.format(
                context=format_context(ctx.retrieved_texts), question=ctx.question
            )
            try:
                answer = call_qwen(
                    [{"role": "user", "content": prompt}],
                    # model="deepseek-v3.2",
                    enable_thinking=True,
                ).strip()
            except Exception as e:
                answer = f"[ERROR: {str(e)}]"
                logger.error(
                    f"Failed to generate answer for question in {sample_id}: {e}"
                )

            qa_pairs.append(QAPair(question=ctx.question, answer=answer))

        results.append(PredictionOutput(sample_id=sample_id, qa=qa_pairs))

    logger.info(f"Saving {len(results)} prediction samples to {OUTPUT_PATH}")
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump([r.model_dump() for r in results], f, ensure_ascii=False, indent=2)

    logger.info("✅ Final predictions saved successfully.")


if __name__ == "__main__":
    main()
