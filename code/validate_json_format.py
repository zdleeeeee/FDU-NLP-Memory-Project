# validate_schema.py
import re
import json

from logger import get_logger


logger = get_logger(__name__)


def validate_locomo_item(idx, item: dict) -> list:
    """检查一项的对话内容的格式是否正确

    Args:
        idx: 对话的 id
        item: 项目内容

    Returns:
        所有的错误类型
    """
    errors = []

    # sample_id
    if "sample_id" not in item:
        conv_id = f"conv-{idx}-empty"
        errors.append(f"[conv-{idx}] 缺失 sample_id")
    else:
        conv_id = item["sample_id"]
        if not isinstance(conv_id, str):
            errors.append(f"[{conv_id}] sample_id 应为字符串")

    # conversation 对话内容
    if "conversation" not in item:
        errors.append(f"[{conv_id}] 缺失 conversation")
        return errors
    conversation = item["conversation"]
    if not isinstance(conversation, dict):
        errors.append(f"[{conv_id}] conversation 应为 dict")
        return errors

    # 开始跟 converation 过不去了
    for key in ["speaker_a", "speaker_b"]:
        if key not in conversation:
            errors.append(f"[{conv_id}] conversation 缺失 {key}")
        elif not isinstance(conversation[key], str):
            errors.append(f"[{conv_id}] {key} 应为字符串")

    # 找出所有 session_N 和 session_N_date_time
    session_keys = []
    time_keys = []
    for k in conversation:
        if re.fullmatch(r"session_\d+", k):
            session_keys.append(k)
        elif re.fullmatch(r"session_\d+_date_time", k):
            time_keys.append(k)
        elif k not in ["speaker_a", "speaker_b"]:
            errors.append(f"[{conv_id}] conversation 含有无效的键: {k}")

    # 提取 session 编号
    sess_nums = set()
    for k in session_keys:
        try:
            num = int(k.split("_")[1])
            sess_nums.add(num)
        except (IndexError, ValueError):
            errors.append(f"[{conv_id}] 无效的 session 键: {k}")
            continue

        # 校验 session_N 是 list
        sess = conversation[k]
        if not isinstance(sess, list):
            errors.append(f"[{conv_id}] {k} 应为 list")
            continue

        for i, turn in enumerate(sess):
            if not isinstance(turn, dict):
                errors.append(f"[{conv_id}] {k}[{i}] 应为 dict")
                continue

            # 必需字段
            for field in ["speaker", "dia_id", "text"]:
                if field not in turn:
                    errors.append(f"[{conv_id}] {k}[{i}] 缺失字段 '{field}'")
                elif not isinstance(turn[field], str):
                    errors.append(f"[{conv_id}] {k}[{i}].{field} 应为字符串")

            # dia_id 格式 D数字:数字
            if not re.fullmatch(r"D\d+:\d+", turn["dia_id"]):
                errors.append(f"[{conv_id}] {k}[{i}].dia_id 格式错误: {turn['dia_id']}")

            # 可选字段：img_url
            if "img_url" in turn:
                img_list = turn["img_url"]
                if not isinstance(img_list, list):
                    errors.append(f"[{conv_id}] {k}[{i}].img_url 应为 list")
                else:
                    for j, url in enumerate(img_list):
                        if not isinstance(url, str):
                            errors.append(
                                f"[{conv_id}] {k}[{i}].img_url[{j}] 应为字符串"
                            )

            # tmd 时有时无
            # for opt_field in ["blip_caption", "query"]:
            #     if opt_field in turn:
            #         if not isinstance(turn[opt_field], str):
            #             errors.append(
            #                 f"[{conv_id}] {k}[{i}].{opt_field} 应为字符串"
            #             )
            #     else:
            #         errors.append(f"[{conv_id}] {k}[{i}].{opt_field} 缺失字段")

    # 检查每个 session_N 都有对应的 session_N_date_time
    for n in sess_nums:
        time_key = f"session_{n}_date_time"
        if time_key not in conversation:
            errors.append(f"[{conv_id}] 缺失 {time_key}")
        elif not isinstance(conversation[time_key], str):
            errors.append(f"[{conv_id}] {time_key} 应为字符串")

    # qa
    if "qa" not in item:
        errors.append(f"[{conv_id}] 缺失 qa")
    else:
        qa_list = item["qa"]
        if not isinstance(qa_list, list):
            errors.append(f"[{conv_id}] qa 应为 list")
        else:
            for i, qa in enumerate(qa_list):
                if not isinstance(qa, dict):
                    errors.append(f"[{conv_id}] qa[{i}] 应为 dict")
                    continue

                # category
                if "category" not in qa:
                    errors.append(f"[{conv_id}] qa[{i}] 缺失 category")
                    cat = None
                else:
                    cat = qa["category"]
                    if not isinstance(cat, int) or cat not in {1, 2, 3, 4, 5}:
                        errors.append(
                            f"[{conv_id}] qa[{i}].category 应为 1-5 的整数，实际: {cat}"
                        )

                # question
                if "question" not in qa:
                    errors.append(f"[{conv_id}] qa[{i}] 缺失 question")
                elif not isinstance(qa["question"], str):
                    errors.append(f"[{conv_id}] qa[{i}].question 应为字符串")

                # evidence
                if "evidence" not in qa:
                    errors.append(f"[{conv_id}] qa[{i}] 缺失 evidence")
                else:
                    ev_list = qa["evidence"]
                    if not isinstance(ev_list, list):
                        errors.append(f"[{conv_id}] qa[{i}].evidence 应为 list")
                    else:
                        for j, ev in enumerate(ev_list):
                            if not isinstance(ev, str):
                                errors.append(
                                    f"[{conv_id}] qa[{i}].evidence[{j}] 应为字符串"
                                )
                            elif not re.fullmatch(r"D\d+:\d+", ev):
                                errors.append(
                                    f"[{conv_id}] qa[{i}].evidence[{j}] 格式错误: {ev}"
                                )

                # answer
                has_answer = "answer" in qa
                has_adv_answer = "adversarial_answer" in qa

                if cat is not None:
                    if cat in {1, 2, 3, 4}:
                        if not has_answer:
                            errors.append(
                                f"[{conv_id}] category={cat} 必须包含 'answer'"
                            )
                        if has_adv_answer:
                            errors.append(
                                f"[{conv_id}] category={cat} 不应包含 'adversarial_answer'"
                            )
                        if has_answer and (
                            isinstance(qa["answer"], list)
                            or isinstance(qa["answer"], dict)
                        ):
                            errors.append(
                                f"[{conv_id}] qa[{i}].answer 应为字符串或数字"
                            )
                    elif cat == 5:
                        if not has_adv_answer:
                            errors.append(
                                f"[{conv_id}] category=5 必须包含 'adversarial_answer'"
                            )
                        if has_answer:
                            errors.append(f"[{conv_id}] category=5 不应包含 'answer'")
                        if has_adv_answer and (
                            isinstance(qa["adversarial_answer"], list)
                            or isinstance(qa["adversarial_answer"], dict)
                        ):
                            errors.append(
                                f"[{conv_id}] qa[{i}].adversarial_answer 应为字符串或数字"
                            )

    # event_summary
    if "event_summary" in item:
        es = item["event_summary"]
        if not isinstance(es, dict):
            errors.append(f"[{conv_id}] event_summary 应为 dict")
        else:
            if "date" in es:
                if not isinstance(es["date"], str):
                    errors.append(f"[{conv_id}] event_summary.date 应为字符串")
            for key in es:
                if key.startswith("events_session_"):
                    val = es[key]
                    if not isinstance(val, dict):
                        errors.append(f"[{conv_id}] {key} 应为 dict")

    # observation
    if "observation" in item:
        obs = item["observation"]
        if not isinstance(obs, dict):
            errors.append(f"[{conv_id}] observation 应为 dict")
        else:
            for key in obs:
                if key.endswith("_observation") and key.startswith("session_"):
                    sess_obs = obs[key]
                    if not isinstance(sess_obs, dict):
                        errors.append(f"[{conv_id}] {key} 应为 dict")
                    else:
                        for person in sess_obs:
                            summaries = sess_obs[person]
                            if not isinstance(summaries, list):
                                errors.append(f"[{conv_id}] {key}.{person} 应为 list")
                            else:
                                for j, tup in enumerate(summaries):
                                    if not isinstance(tup, list):
                                        errors.append(
                                            f"[{conv_id}] {key}.{person}[{j}] 应为 list"
                                        )
                                    elif len(tup) != 2:
                                        errors.append(
                                            f"[{conv_id}] {key}.{person}[{j}] 长度应为 2"
                                        )
                                    else:
                                        for idx_elem, elem in enumerate(tup):
                                            if not isinstance(elem, str):
                                                errors.append(
                                                    f"[{conv_id}] {key}.{person}[{j}][{idx_elem}] 应为字符串"
                                                )

    # session_summary
    if "session_summary" in item:
        ss = item["session_summary"]
        if not isinstance(ss, dict):
            errors.append(f"[{conv_id}] session_summary 应为 dict")
        else:
            for key in ss:
                if not (key.startswith("session_") and key.endswith("_summary")):
                    errors.append(f"[{conv_id}] session_summary 包含非法键: {key}")
                elif not isinstance(ss[key], str):
                    errors.append(f"[{conv_id}] {key} 应为字符串")

    return errors


def main():
    with open("./data/locomo10.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        logger.error("根对象必须是 list")
        return

    logger.error(f"共加载 {len(data)} 个对话样本")
    all_errors = []

    for idx in range(len(data)):
        item = data[idx]
        if not isinstance(item, dict):
            all_errors.append(f"[item-{idx}] 非 dict 类型")
            continue
        errs = validate_locomo_item(idx, item)
        all_errors.extend(errs)

    if all_errors:
        logger.info(f"发现 {len(all_errors)} 处格式问题:")
        for err in all_errors[:30]:
            logger.warning(err)
        if len(all_errors) > 30:
            logger.info(f"  ... 还有 {len(all_errors) - 30} 条")
    else:
        logger.info("\n✅ JSON 格式完全符合规范！")


if __name__ == "__main__":
    main()
