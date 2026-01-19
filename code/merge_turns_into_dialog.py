# split_conv26_resumable.py
import json
import random
from pathlib import Path
from logger import get_logger
from qwen_calling import call_qwen
from prompt import DIALOG_COHERENCE_PROMPT
from models import CleanedSample, SplitSample, SessionWithDialogs, DialogSegment, Turn

logger = get_logger(Path(__file__).stem)

INPUT_PATH = None  # 清洗后的路径
OUTPUT_PATH = None  # 希望输出dialog的路径
assert INPUT_PATH is not None and OUTPUT_PATH is not None, "请设置输入和输出路径"
TARGET_ID = None
assert TARGET_ID is not None, "请设置目标id"


def is_coherent(turns: list[Turn]) -> bool:
    if not turns:
        return False
    lines = [f"{t.speaker}: {t.text}" for t in turns if t.speaker and t.text]
    if not lines:
        return False
    dialogue_text = "\n".join(lines)
    prompt = DIALOG_COHERENCE_PROMPT.format(dialogue_text=dialogue_text)
    try:
        resp = call_qwen(
            messages=[{"role": "user", "content": prompt}],
            model="qwen-turbo",
            enable_thinking=True,
        )
        return "NO" in resp.strip().upper()
    except Exception as e:
        logger.error(f"Coherence check failed: {e}")
        raise

    # return random.random() > 0.9


def split_session_turns_to_dialogs(turns: list[Turn]) -> list[list[Turn]]:
    if not turns:
        return []
    if len(turns) == 1:
        return [turns]

    dialogs = []
    i = 0
    n = len(turns)
    DEFAULT_WINDOW = 10
    MAX_WINDOW = 20

    while i < n:
        remaining = n - i

        if remaining <= 4:
            dialogs.append(turns[i:])
            break

        # === Step 1: 先试 DEFAULT_WINDOW (10) ===
        k10 = min(DEFAULT_WINDOW, remaining)

        if is_coherent(turns[i : i + k10]):
            # 连贯 → 尝试扩大到 MAX_WINDOW，二分找右边界
            max_k = min(MAX_WINDOW, remaining)
            if max_k > k10:
                low, high = k10, max_k
                best_k = k10
                while low <= high:
                    mid = (low + high) // 2
                    logger.debug("当前索引: %d, %d", i, i + mid)
                    if is_coherent(turns[i : i + mid]):
                        best_k = mid
                        low = mid + 1
                    else:
                        high = mid - 1
            else:
                best_k = k10
        else:
            # 不连贯 → 在 [1, k10) 中二分找最大连贯长度
            low, high = 1, k10 - 1
            best_k = 1  # 至少切1轮
            while low <= high:
                mid = (low + high) // 2
                logger.debug("当前索引: %d, %d", i, i + mid)
                if is_coherent(turns[i : i + mid]):
                    best_k = mid
                    low = mid + 1  # 尝试更大的
                else:
                    high = mid - 1  # 太大了，缩小

        dialogs.append(turns[i : i + best_k])
        i += best_k

    # === Step 2: 后处理 — 合并长度 <2 的段 ===
    merged = []
    idx = 0
    total = len(dialogs)
    while idx < total:
        seg = dialogs[idx]
        if len(seg) >= 2:
            merged.append(seg)
            idx += 1
        else:
            # 长度为1
            if idx + 1 < total:
                merged.append(seg + dialogs[idx + 1])
                idx += 2
            elif merged:
                merged[-1].extend(seg)
                idx += 1
            else:
                merged.append(seg)
                idx += 1

    return merged


def turns_equal(a: list[Turn], b: list[Turn]) -> bool:
    if len(a) != len(b):
        return False
    for ta, tb in zip(a, b):
        if not (
            ta.speaker == tb.speaker
            and ta.text == tb.text
            and ta.img_brief == tb.img_brief
        ):
            return False
    return True


def main():
    # === 1. Load cleaned input ===
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        cleaned_locomo = json.load(f)

    target_raw = None
    for item in cleaned_locomo:
        if item.get("sample_id") == TARGET_ID:
            target_raw = item
            break
    if not target_raw:
        raise ValueError(f"Sample {TARGET_ID} not found in input!")

    cleaned_sample = CleanedSample(**target_raw)
    logger.info(f"Loaded {TARGET_ID} with {len(cleaned_sample.conversation)} sessions")

    # === 2. Load or init output ===
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            output_raw_list = json.load(f)
        output_samples = [SplitSample(**s) for s in output_raw_list]
    else:
        output_samples = []
        logger.info("Output file not found; will create new.")

    # === 3. Find or create output entry for conv_26 ===
    output_sample: SplitSample | None = None
    output_index = None
    for i, s in enumerate(output_samples):
        if s.sample_id == TARGET_ID:
            output_sample = s
            output_index = i
            break

    if output_sample is None:
        output_sample = SplitSample(
            sample_id=TARGET_ID,
            speaker_a=cleaned_sample.speaker_a,
            speaker_b=cleaned_sample.speaker_b,
            conversation=[],
        )
        output_samples.append(output_sample)
        output_index = len(output_samples) - 1

    # Ensure conversation list is long enough (pre-allocate)
    while len(output_sample.conversation) < len(cleaned_sample.conversation):
        output_sample.conversation.append(
            SessionWithDialogs(time="", date="", year="", session=[])
        )

    # === 4. Process each session AND SAVE AFTER EACH ===
    for sess_idx, cleaned_sess in enumerate(cleaned_sample.conversation):
        original_turns = cleaned_sess.session

        if not original_turns:
            logger.warning(f"Session {sess_idx} is empty, skipped.")
            continue

        existing_sess = output_sample.conversation[sess_idx]
        reconstructed_turns = [t for seg in existing_sess.session for t in seg.dialog]

        if turns_equal(original_turns, reconstructed_turns):
            logger.warning(f"Session {sess_idx} already fully processed. Skipping.")
            continue

        # Process this session
        logger.info(f"Processing session {sess_idx} ({len(original_turns)} turns)...")
        dialog_lists = split_session_turns_to_dialogs(original_turns)
        new_segments = [DialogSegment(dialog=dlg) for dlg in dialog_lists]

        # Update in-memory structure
        output_sample.conversation[sess_idx] = SessionWithDialogs(
            time=cleaned_sess.time,
            date=cleaned_sess.date,
            year=cleaned_sess.year,
            session=new_segments,
        )

        logger.info(f" → Split into {len(dialog_lists)} dialogs")

        output_samples[output_index] = output_sample  # type: ignore
        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(
                [s.model_dump(mode="json") for s in output_samples],
                f,
                ensure_ascii=False,
                indent=2,
            )
        logger.debug(f"Saved progress after session {sess_idx}")

    logger.info(f"All sessions processed. Final result saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
