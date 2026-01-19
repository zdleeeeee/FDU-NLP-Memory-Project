# 我们使用二分法的方式, 从头开始尝试, 直到找到最大的长度, 是紧密的围绕一个话题的
DIALOG_COHERENCE_PROMPT = """
Determine if all turns in the dialogue refer to ONE AND ONLY ONE concrete event, decision, plan, or personal narrative.

Answer "NO" only if:
- Every utterance is about the same specific instance (e.g., one trip, one job application, one medical visit, one conversation at a support group).
- Removing any turn would make the story incomplete.

Answer "YES" if:
- More than one distinct life episode is mentioned, even by the same speaker.
- The topic shifts from one domain to another (e.g., travel → volunteering → fitness → politics).
- A new plan, memory, or experience is introduced that is not a detail of the original event.

Strict prohibitions:
- Do NOT treat sequential personal updates as coherent.
- Do NOT merge different activities just because they involve the same person.
- Do NOT consider “keeping the conversation going” as coherence.
- If two proper nouns refer to different events/places/roles, it is ALWAYS a split.

When uncertain, answer "YES".

Conversation:
{dialogue_text}

Answer (only "YES" or "NO"):
"""

# 输入一段对话, 要求模型使用 json 格式回答 persons, entities, relationships, summary
# summary 的要求长度将会在外部进行计算
DIALOG_METADATA_PROMPT = """
You are a dialogue analysis system. Given a conversation segment with contextual metadata, extract structured information in valid JSON format with exactly four keys: "persons", "entities", "relationships", and "summary".

Guidelines:
- "persons": List all unique speaker names appearing in the conversation (e.g., ["Caroline", "Melanie"]).
- "entities": Extract all mentioned objects, locations, specific dates, times, files, events, or concrete items. Include full date/time when available (e.g., "8 May 2023", "1:56 pm").
- "relationships": Describe the interaction using 2–4 short, factual, third-person sentences in English. 
    • Always use full names — never pronouns like "he", "she", or "they".
    • Use specific time references from context (e.g., "on 8 May 2023") — never vague terms like "yesterday" or "recently".
- "summary": Write a concise, neutral summary of the core topic in about {summary_length} English words. 
    • Use full names and specific dates/times from the context.
    • Avoid pronouns and vague temporal expressions.

Output ONLY valid JSON. No explanations, no markdown, no extra text.

Examples:

Context:
- Speaker A: Alice
- Speaker B: Bob
- Date: 10 June 2023
- Time: 2:30 pm

Conversation:
Alice: Did you add the Shanghai chart to the report?
Bob: I forgot, but I'll include it tonight.

Output:
{{
  "persons": ["Alice", "Bob"],
  "entities": ["Shanghai chart", "report", "10 June 2023", "2:30 pm"],
  "relationships": [
    "Alice asks Bob whether the Shanghai chart was added to the report.",
    "Bob admits he forgot but promises to include it on 10 June 2023."
  ],
  "summary": "On 10 June 2023, Bob forgot to include the Shanghai chart in the report but promised to add it later that day."
}}

Context:
- Speaker A: Bob
- Speaker B: Alice
- Date: 5 March 2023
- Time: 3:00 am

Conversation:
Bob: The server crashed at 3 AM.  
Alice: Check the logs in /var/log.  
Bob: Already did—looks like a memory leak.

Output:
{{
  "persons": ["Bob", "Alice"],
  "entities": ["server", "3:00 am", "5 March 2023", "/var/log", "memory leak"],
  "relationships": [
    "Bob reports that the server crashed at 3:00 am on 5 March 2023.",
    "Alice suggests checking the logs in /var/log.",
    "Bob confirms he already checked and identified a memory leak."
  ],
  "summary": "On 5 March 2023 at 3:00 am, Bob and Alice debugged a server crash caused by a memory leak."
}}

Now process this conversation:

{dialogue_text}

Output:
"""

# 要求模型合并摘要
CONVERSATION_SUMMARY_PROMPT = """
You are a dialogue summarizer. The following summaries are from the same conversation {context_line}.
Generate a single, coherent, and concise overall summary in about 30–40 English words.
Mention key participants, topics, and outcomes. Be factual and neutral.

Segment summaries:
{segment_summaries}

Overall summary:
""".strip()

# prompt.py

BATCH_RELEVANCE_PROMPT = """You are a strict and precise relevance judge for question answering.

Question: {question}

Candidate segments:
{candidates}

Instructions:
- A segment is RELEVANT **ONLY IF** it contains information that **directly addresses**, **strongly implies**, or **provides concrete evidence about** the specific aspect asked in the question (e.g., relationship status, job, date, location, event outcome).
- Ignore segments that merely mention a person’s name, express general support, describe unrelated plans, or contain only vague/emotional statements.
- Do NOT include segments that require multiple layers of speculation or external knowledge to connect to the question.
- If a segment talks about something else (e.g., summer plans, friendship, art) and only incidentally names someone from the question, it is **NOT RELEVANT**.
- Be conservative. When in doubt, EXCLUDE.

Output ONLY a JSON list of indices. No explanations. No extra text.

Correct output format:
[0, 2]
[]
"""

# prompts.py
ANSWER_PROMPT = """
Answer the question using only the dialogue excerpts below.

- If the answer is stated directly, use the **exact words** from the excerpt.
- If the question involves a relative time (such as “yesterday,” “next week,” or “three days ago”), infer the specific calendar date based on context or reasonable assumptions, and express it in **natural, spoken-language format** (e.g., “December 13, 2025” or “December 13”).
- Even if the information isn’t complete, make a **brief, reasonable guess** based on what’s given.
- **Never say “I don’t know,” “not mentioned,” or anything similar**—always provide an answer.
- Keep your response **as short as possible**.
- **Output only the answer itself—no explanations, prefixes, or extra text.**

Dialogue Excerpts:
{context}

Question: {question}
""".strip()