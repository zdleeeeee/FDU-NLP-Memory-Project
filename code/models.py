# models.py
from pydantic import BaseModel


# 问题和答案的対
class QAPair(BaseModel):
    question: str
    answer: str


# 说话者, 文本, 以及可能存在的图片简述
class Turn(BaseModel):
    speaker: str
    text: str
    img_brief: str


# 每一次会话的事件, 日期, 年份, 以及对话的内容
class Session(BaseModel):
    time: str
    date: str
    year: str
    session: list[Turn]


# 这是是清洗后的 Sample 的格式了, 原本的 locomo.json 转化为清洗后的样子就是 list[CleanedSample]
class CleanedSample(BaseModel):
    sample_id: str
    speaker_a: str
    speaker_b: str
    qa: list[QAPair]
    conversation: list[Session]


# 实际跟原本的 cleaned_locomo 展平的样子差不多
class DialogSegment(BaseModel):
    dialog: list[Turn]


# session 实际上是命名失误, 原本应该是 dialogs 更加合理
class SessionWithDialogs(BaseModel):
    time: str
    date: str
    year: str
    session: list[DialogSegment]


# 为了和 sample 区分
class SplitSample(BaseModel):
    sample_id: str
    speaker_a: str
    speaker_b: str
    conversation: list[SessionWithDialogs]


# 在 session, dialog 级别分别添加 summary, 用于在筛选的时候加速
class TurnWithSummary(Turn):
    summary: str  # dialog-level summary


class DialogSegmentWithSummary(BaseModel):
    dialog: list[TurnWithSummary]


class SessionWithDialogsAndSummary(BaseModel):
    time: str
    date: str
    year: str
    summary: str  # session-level summary
    session: list[DialogSegmentWithSummary]


class SplitSampleWithSummary(BaseModel):
    sample_id: str
    speaker_a: str
    speaker_b: str
    conversation: list[SessionWithDialogsAndSummary]


# 一下就是经过清洗止呕, 最终的格式了, 包括 relation 什么 的
class FinalTurn(BaseModel):
    speaker: str
    text: str
    img_brief: str


class FinalDialogSegment(BaseModel):
    entities: list[str]
    relation: list[str]
    summary: str
    dialog: list[FinalTurn]


class FinalSession(BaseModel):
    time: str
    date: str
    year: str
    summary: str
    session: list[FinalDialogSegment]


class FinalSample(BaseModel):
    sample_id: str
    speaker_a: str
    speaker_b: str
    conversation: list[FinalSession]


# --- OUTPUT STRUCTURE (as requested) ---
class RetrievedContext(BaseModel):
    sample_id: str
    question: str
    retrieved_texts: list[str]


# models.py （末尾追加）


class PredictionOutput(BaseModel):
    sample_id: str
    qa: list[QAPair]
