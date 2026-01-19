import re
import json
import math
from pathlib import Path
from logger import get_logger
from qwen_calling import call_qwen
from prompt import DIALOG_METADATA_PROMPT
from tqdm import tqdm

logger = get_logger(Path(__file__).stem)

INPUT_PATH = None  # 清洗好的数据集
OUTPUT_PATH = None  # 带有dialog的summary的目标路径
assert INPUT_PATH is not None and OUTPUT_PATH is not None, "请设置输入和输出路径"

K_FOR_SUMMARY = 20.0  # k in L = k * ln(N)


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text))


def compute_summary_length_from_dialog(dialog: list[dict]) -> int:
    total_words = sum(count_words(turn.get("text", "")) for turn in dialog)
    if total_words == 0:
        return 15
    length = K_FOR_SUMMARY * math.log(total_words)
    return max(8, min(60, round(length)))


def build_contextual_dialogue(
    dialog: list[dict], speaker_a: str, speaker_b: str, date: str, time: str, year: str
) -> str:
    context = [
        "Context:",
        f"- Speaker A: {speaker_a}",
        f"- Speaker B: {speaker_b}",
        f"- Date: {date} {year}",
        f"- Time: {time}",
        "",
        "Conversation:",
    ]

    conversation_lines = []
    for turn in dialog:
        speaker = turn.get("speaker", "").strip()
        text = turn.get("text", "").strip()
        img_brief = turn.get("img_brief", "").strip()

        if not speaker or not text:
            continue

        line = f"{speaker}: {text}"
        if img_brief:
            line += f" ({speaker} speaks with img_brief: {img_brief})"

        conversation_lines.append(line)

    return "\n".join(context + conversation_lines)


def extract_json_from_response(text: str):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        content_lines = []
        inside = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("```"):
                if not inside:
                    inside = True
                    continue
                else:
                    break
            if inside:
                content_lines.append(line)
        if content_lines:
            text = "\n".join(content_lines).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError("No valid JSON found in response")


def extract_metadata(
    dialog: list[dict], speaker_a: str, speaker_b: str, date: str, time: str, year: str
):
    dialogue_text = build_contextual_dialogue(
        dialog, speaker_a, speaker_b, date, time, year
    )
    summary_length = compute_summary_length_from_dialog(dialog)

    prompt = DIALOG_METADATA_PROMPT.format(
        summary_length=summary_length, dialogue_text=dialogue_text
    )

    try:
        resp = call_qwen(
            messages=[{"role": "user", "content": prompt}],
            model="qwen-plus",
            enable_thinking=True,
        )

        data = extract_json_from_response(resp)

        return {
            "summary": data.get("summary", "").strip(),
            "entities": data.get("entities", []),
            "relation": data.get("relationships", []),
        }

    except Exception as e:
        logger.error(
            f"Metadata extraction failed: {e} | Raw: {resp[:300] if 'resp' in locals() else 'N/A'}"
        )
        return {
            "summary": "(summary generation failed)",
            "entities": [],
            "relation": [],
        }


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    total_segments = 0

    for item in data:
        speaker_a = item.get("speaker_a", "SpeakerA")
        speaker_b = item.get("speaker_b", "SpeakerB")
        sample_id = item.get("sample_id", "unknown")
        logger.info(f"Processing sample: {sample_id}")

        for sess in item["conversation"]:
            date = sess.get("date", "")
            time = sess.get("time", "")
            year = sess.get("year", "")

            for seg in tqdm(sess["session"]):
                dialog = seg.get("dialog", [])
                if not dialog:
                    continue

                if "summary" in seg:
                    logger.debug("Segment already has summary, skipping.")
                    continue

                meta = extract_metadata(dialog, speaker_a, speaker_b, date, time, year)

                seg["summary"] = meta["summary"]
                seg["entities"] = meta["entities"]
                seg["relation"] = meta["relation"]

                total_segments += 1
                logger.info(
                    f"Len={compute_summary_length_from_dialog(dialog)}w | Summary: {meta['summary'][:60]}..."
                )

                # Save after each segment to avoid losing progress
                with open(OUTPUT_PATH, "w", encoding="utf-8") as f_out:
                    json.dump(data, f_out, ensure_ascii=False, indent=2)

    logger.info(f"Done! Processed {total_segments} segments.")


if __name__ == "__main__":
    main()
