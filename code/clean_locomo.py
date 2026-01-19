# clean_locomo.py
import json
import re
from pathlib import Path
from logger import get_logger
from models import CleanedSample, QAPair, Session, Turn

logger = get_logger(Path(__file__).stem)


def safe_str(x) -> str:
    """将任意值安全转为字符串，None 转为空串"""
    return str(x) if x is not None else ""


def parse_datetime_string(dt_str: str) -> dict[str, str]:
    # dt_str 已经是 str（来自 raw JSON），无需 safe_str
    match = re.match(r"^(.+?)\s+on\s+(.+?),\s+(\d{4})$", dt_str.strip())
    if not match:
        logger.warning(f"Failed to parse datetime string: '{dt_str}'")
        return {"time": "", "date": "", "year": ""}
    time_part, date_part, year = match.groups()
    return {
        "time": time_part.strip(),
        "date": date_part.strip(),
        "year": year.strip()
    }


def extract_img_brief(turn: dict) -> str:
    # 这些字段也可能是非字符串，但语义上应为文本
    if turn.get("blip_caption") is not None:
        return safe_str(turn["blip_caption"])
    if turn.get("query") is not None:
        return safe_str(turn["query"])
    if turn.get("img_url") is not None:
        return "Image provided"
    return ""


def clean_sample(raw_sample: dict) -> dict:
    sample_id = safe_str(raw_sample.get("sample_id", "unknown"))
    conv = raw_sample.get("conversation", {})

    # 清洗 QA 对
    cleaned_qa = []
    for qa in raw_sample.get("qa", []):
        answer_raw = qa.get("answer")
        question_raw = qa.get("question")
        category = qa.get("category")

        # 跳过 category=5
        if category == 5:
            logger.info(f"Skipped QA in {sample_id}: category 5 (adversarial)")
            continue

        # 转为字符串
        answer = safe_str(answer_raw)
        question = safe_str(question_raw)

        # 跳过空 answer（转成 str 后仍为空）
        if not answer.strip():
            logger.warning(f"Skipped QA in {sample_id}: empty 'answer' after conversion")
            continue

        cleaned_qa.append(QAPair(question=question, answer=answer))

    # 清洗会话
    cleaned_conversation = []
    session_idx = 1
    while f"session_{session_idx}" in conv:
        session_key = f"session_{session_idx}"
        datetime_key = f"session_{session_idx}_date_time"

        turns = conv[session_key]
        if not turns:
            session_idx += 1
            continue

        dt_str = conv.get(datetime_key, "")
        if isinstance(dt_str, (int, float)):
            dt_str = safe_str(dt_str)
        dt_parts = parse_datetime_string(dt_str) if dt_str else {"time": "", "date": "", "year": ""}

        session_turns = [
            Turn(
                speaker=safe_str(turn.get("speaker", "")),
                text=safe_str(turn.get("text", "")),
                img_brief=extract_img_brief(turn)
            )
            for turn in turns
        ]

        cleaned_conversation.append(
            Session(
                time=dt_parts["time"],
                date=dt_parts["date"],
                year=dt_parts["year"],
                session=session_turns
            )
        )
        session_idx += 1

    # speaker_a / speaker_b 也可能不是字符串
    speaker_a = safe_str(conv.get("speaker_a", ""))
    speaker_b = safe_str(conv.get("speaker_b", ""))

    cleaned_record = CleanedSample(
        sample_id=sample_id,
        speaker_a=speaker_a,
        speaker_b=speaker_b,
        qa=cleaned_qa,
        conversation=cleaned_conversation
    )

    logger.info(f"Processed sample {sample_id}: kept {len(cleaned_qa)} / {len(raw_sample.get('qa', []))} QA pairs")
    return cleaned_record.model_dump()


def main():
    input_path = None
    output_path = None

    assert input_path is not None and output_path is not None, "请设置输入和输出路径"

    try:
        logger.info(f"Loading raw data from {input_path}")
        with open(input_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        logger.info(f"Loaded {len(raw_data)} samples")
    except FileNotFoundError:
        logger.error(f"Input file not found: {input_path}")
        return
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON format: {e}")
        return

    cleaned_data = []
    for i, sample in enumerate(raw_data):
        try:
            cleaned = clean_sample(sample)
            cleaned_data.append(cleaned)
        except Exception as e:
            sample_id = sample.get("sample_id", f"index_{i}")
            logger.error(f"Failed to process sample {sample_id}: {e}", exc_info=True)

    logger.info(f"Writing {len(cleaned_data)} cleaned samples to {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)

    logger.info("✅ Cleaning completed successfully!")


if __name__ == "__main__":
    main()