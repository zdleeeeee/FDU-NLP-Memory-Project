import json
import re
from pathlib import Path
from models import CleanedSample, FinalSample, RetrievedContext
from prompt import BATCH_RELEVANCE_PROMPT
from qwen_calling import call_qwen, logger_txt
from logger import get_logger
from tqdm import tqdm

logger = get_logger(Path(__file__).stem)

TOP_K = 7


def _get_ngrams(text: str, n: int = 1) -> set:
    tokens = text.lower().split()
    return (
        {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}
        if len(tokens) >= n
        else set()
    )


def ngram_overlap_score(query: str, doc: str, n: int = 2) -> float:
    if not query.strip() or not doc.strip():
        return 0.0
    q_ngrams = _get_ngrams(query, n)
    d_ngrams = _get_ngrams(doc, n)
    if not q_ngrams:
        return 0.0
    return len(q_ngrams & d_ngrams) / len(q_ngrams)


def build_candidate_list(summaries):
    lines = []
    for idx, s in enumerate(summaries):
        lines.append(f"[{idx}] {s}")
    return "\n".join(lines)


def parse_index_list(output: str):
    try:
        match = re.search(r"\[.*?\]", output.strip())
        if match:
            lst = json.loads(match.group(0))
            if isinstance(lst, list):
                return [
                    int(x)
                    for x in lst
                    if isinstance(x, int) or (isinstance(x, str) and x.isdigit())
                ]
    except Exception as e:
        logger.error("报错了 %s", e)
    return []


def build_enhanced_summary(seg) -> str:
    summary = seg.summary or ""
    entities = seg.entities or []
    relations = seg.relation or []
    ent_str = ", ".join(str(e) for e in entities) if entities else "none"
    rel_str = ", ".join(str(r) for r in relations) if relations else "none"
    return f"Summary: {summary}. Entities: {ent_str}. Relations: {rel_str}."


def format_dialog_block(conv_elem, seg) -> str:
    date = conv_elem.date or ""
    year = conv_elem.year or ""
    time = conv_elem.time or ""
    time_str = f"{date} {year}, {time}".strip()
    if time_str.endswith(","):
        time_str = time_str[:-1]

    turns_lines = []
    for turn in seg.dialog:
        speaker = turn.speaker or "Unknown"
        text = (turn.text or "").strip()
        img_brief = (turn.img_brief or "").strip()

        if not text:
            continue

        if img_brief:
            turns_lines.append(f"{speaker}: {text} ({img_brief})")
        else:
            turns_lines.append(f"{speaker}: {text}")

    if not turns_lines:
        return ""

    return time_str + "\n" + "\n".join(turns_lines)


def batch_select_relevant_indices(
    question: str,
    candidates: list[str],
    model_name: str,
    is_session: bool,
    chunk_size: int = 10,
) -> list[int]:
    if not candidates:
        return []

    selected_global_indices = []
    num_chunks = (len(candidates) + chunk_size - 1) // chunk_size

    for i in range(num_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, len(candidates))
        chunk = candidates[start:end]

        candidates_text = build_candidate_list(chunk)
        if is_session:
            prompt = BATCH_RELEVANCE_PROMPT.format(
                question=question, candidates=candidates_text
            )
        else:
            prompt = BATCH_RELEVANCE_PROMPT.format(
                question=question, candidates=candidates_text
            )

        try:
            resp = call_qwen(
                [{"role": "user", "content": prompt}],
                model=model_name,
                enable_thinking=True,
            )
            local_indices = parse_index_list(resp)
            global_indices = [
                start + idx for idx in local_indices if 0 <= idx < len(chunk)
            ]
            selected_global_indices.extend(global_indices)
        except Exception as e:
            logger.error("报错了 %s", e)

    seen = set()
    unique_indices = []
    for idx in selected_global_indices:
        if idx not in seen:
            unique_indices.append(idx)
            seen.add(idx)
    return unique_indices


def main():
    QA_PATH = None  # 问题对的路径
    SUMMARY_PATH = None  # 概括的路径
    OUTPUT_PATH = None  # 提取出来的问题的路径
    assert (
        QA_PATH is not None and SUMMARY_PATH is not None and OUTPUT_PATH is not None
    ), "请设置输入和输出路径"

    OUTPUT_PATH.parent.mkdir(exist_ok=True)

    with open(QA_PATH, "r", encoding="utf-8") as f:
        qa_samples = [CleanedSample(**item) for item in json.load(f)]

    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        full_samples = {item["sample_id"]: FinalSample(**item) for item in json.load(f)}

    output = []

    # model_name = "deepseek-v3.2"
    model_name = "qwen-turbo"
    for qa_sample in qa_samples:
        sample_id = qa_sample.sample_id
        full_sample = full_samples.get(sample_id)
        if full_sample is None:
            logger.warning(f"Sample {sample_id} not found.")
            continue

        qa_size = len(qa_sample.qa)

        for qa_idx, qa_pair in tqdm(enumerate(qa_sample.qa)):
            question = qa_pair.question
            logger.debug(f"开始处理 %d / %d", qa_idx + 1, qa_size)

            # === Stage 1: Batch select relevant sessions by idx (CHUNKED) ===
            session_summaries = [conv.summary for conv in full_sample.conversation]
            relevant_sessions = []

            if any(s.strip() for s in session_summaries):
                selected_indices = batch_select_relevant_indices(
                    question, session_summaries, model_name, True
                )
                relevant_sessions = [
                    full_sample.conversation[i]
                    for i in selected_indices
                    if 0 <= i < len(full_sample.conversation)
                ]

            if not relevant_sessions:
                logger.info("傻逼 %s, 什么都没有搜索出来", model_name)
                relevant_sessions = full_sample.conversation

            retrieved_blocks = []

            if relevant_sessions:
                # === Stage 2: Batch select relevant dialogs within relevant sessions (CHUNKED) ===
                candidate_pairs = []  # (conv_elem, seg)
                dialog_summaries = []

                for conv_elem in relevant_sessions:
                    for seg in conv_elem.session:
                        candidate_pairs.append((conv_elem, seg))
                        dialog_summaries.append(build_enhanced_summary(seg))

                if dialog_summaries:
                    selected_indices = batch_select_relevant_indices(
                        question, dialog_summaries, model_name, False
                    )
                    blocks = []

                    logger.info("=" * 80)
                    logger.info("question: ")
                    logger_txt(question)
                    logger.info("=" * 80)

                    for idx in selected_indices:
                        if 0 <= idx < len(candidate_pairs):
                            conv_elem, seg = candidate_pairs[idx]
                            block = format_dialog_block(conv_elem, seg)

                            if block:
                                blocks.append(block)
                    retrieved_blocks = blocks

            # === Fallback: if no LLM hits, use n-gram on all dialogs ===
            if not retrieved_blocks:
                all_blocks_with_score = []
                for conv_elem in full_sample.conversation:
                    for seg in conv_elem.session:
                        enhanced = build_enhanced_summary(seg)
                        score = ngram_overlap_score(question, enhanced)
                        block = format_dialog_block(conv_elem, seg)
                        if block:
                            all_blocks_with_score.append((score, block))
                all_blocks_with_score.sort(key=lambda x: x[0], reverse=True)
                retrieved_blocks = [block for _, block in all_blocks_with_score[:TOP_K]]

            # Dedup
            seen = set()
            final_blocks = []
            for b in retrieved_blocks:
                if b and b not in seen:
                    final_blocks.append(b)
                    seen.add(b)
            final_blocks = final_blocks[:TOP_K]
            logger.info("=" * 80)
            logger.info("Results: ")
            for fblock in final_blocks:
                logger_txt(fblock)
            logger.info("=" * 80)

            output.append(
                RetrievedContext(
                    sample_id=sample_id, question=question, retrieved_texts=final_blocks
                )
            )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            [item.model_dump() for item in output], f, ensure_ascii=False, indent=2
        )

    logger.info(f"✅ Done. Output saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
