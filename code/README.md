# 复旦大学期末课程作业

## 一. LoCoMo 数据集介绍

下载 locomo10.json 后, 总结其数据集的格式为:

```json
[
  {
    // eval 中的问题和答案对
    "qa": [
      {
        "question": "这里是关于长文本的问题",
        "evidence": [
          "D1:3" // 在第一段对话和第三句话中可以找到
        ],
        // 1 单跳问题: 答案可以直接从单一轮次或者单一记忆片段中提取, 不需要跨轮推理
        // 2 多跳问题: 需要两个或多个不相连的记忆片段次啊可能问答, 需要跨轮信息整合
        // 3 时序推理问题: 需要对时间发生的顺序, 间隔进行理解
        // 4 开放域知识问题: 需要模型拥有一定的自定义知识能力
        // 5 对抗性问题: 问题中故意宝库哟一定的错误, 矛盾假设以及未提及的信息
        "category": 1,

        // 问题的内容是二选一的
        "answer": "这是是答案",
        "adversarial_answer": "在 5 类问题中, 模型的错误回答"
      }
    ],
    "conversation": {
      "speaker_a": "第一个说话的人的姓名",
      "speaker_b": "第二个说话的人的姓名",
      "session_1_data_time": "1:56 pm on 8 May, 2023", // 格式: 时间 on 日期, 年
      "session_1": [
        {
          "speaker": "说话人的名称",
          "dia_id": "D1:1", // 表示第一轮对话的第一条消息
          "text": "对话内容",
          // 以下内容为可选项
          "img_url": [
            "xxx" // 图像的内容
          ],
          "blip_caption": "图像内容的简述",
          "query": "图像的搜索关键词"
        }
        // 其他对话
      ],
      "session_2_date_time": "1:14 pm on 25 May, 2023",
      "session_2": []
    },
    "event_summary": {
      "events_session_1": {
        "人物名称": ["干了什么好事"],
        "另一个人物名称": ["干了什么好事"]
      },
      "date": "14 May, 2023" // 显然是日期
      // 其他的对话的内容概括
    },
    // 人工标注的高质量
    "obvervation": {
      "session_1_observation": {
        "人名1": [
          ["概括", "D1:2"]
          // 剩下的其他概括
        ],
        "人名2": [
          ["概括", "D1:1"]
          // 剩下的其他概括
        ]
      }
    },
    // 对话级别的概括:
    "session_summary": {
      "session_1_summary": "概括内容" // 格式: session_%d_summary
      // 其他的概括
    },
    // conversation
    "sample_id": "conv-30"
  }
  // 每一组对话 & 问题通过列表的形式存储, 共计有 10 个
]
```

经过 clean_locomo.py 后, 可以得到的结果是:

```json
[
  {
    // eval 中的问题和答案对
    "qa": [
      {
        "question": "这里是关于长文本的问题",
        "answer": "这是是答案"
      }
    ],
    "speaker_a": "第一个说话的人的姓名",
    "speaker_b": "第二个说话的人的姓名",
    "conversation": [
      {
        "time": "1:56 pm",
        "date": "8 May",
        "year": "2023",
        "session": [
          {
            "speaker": "名字",
            "text": "文本",
            "img_brief": "简述可能存在的图片"
          }
        ]
      }
      // 其他的对话内容
    ]
  }
]
```

经过 merge_turns_into_dialog.py, generate_dialog_summary.py 后的结果是:

```json
[
  {
    // 一些必要的内容
    "speaker_a": "第一个说话的人的姓名",
    "speaker_b": "第二个说话的人的姓名",
    "conversation": [
      {
        "time": "1:56 pm",
        "date": "8 May",
        "year": "2023",
        "session": [
          {
            "entities": ["实体"],
            "relation": ["自然语言的关系"],
            "summary": "一句话概括的事情",
            "dialog": [
              {
                "speaker": "名字",
                "text": "文本",
                "img_brief": "简述可能存在的图片"
              }
            ]
          }
        ]
      }
      // 其他的对话内容
    ]
  }
]
```

经过 generate_session_summary.py 后, 得到的结果是:

```json
[
  {
    // 一些必要的内容
    "speaker_a": "第一个说话的人的姓名",
    "speaker_b": "第二个说话的人的姓名",
    "conversation": [
      {
        "time": "1:56 pm",
        "date": "8 May",
        "year": "2023",
        "summary": "这里是该session中所有的dialog加起来的结果",
        "session": [
          {
            "entities": ["实体"],
            "relation": ["自然语言的关系"],
            "summary": "一句话概括的事情",
            "dialog": [
              {
                "speaker": "名字",
                "text": "文本",
                "img_brief": "简述可能存在的图片"
              }
            ]
          }
        ]
      }
      // 其他的对话内容
    ]
  }
]
```

然后运行 retrieve_summaries.py 文件, 得到的结果是

```json
[
  {
    "sample_id": "conv-30",
    "question": "When Gina has lost her job at Door Dash?",
    "retrieved_texts": ["完整的对话(图片内容)"]
  }
]
```

最后运行 generate_answer.py 后得到的结果是:

```json
[
  {
    "sample_id": "conv-26",
    "qa": [
      {
        "question": "When did Caroline go to the LGBTQ support group?",
        "answer": "7 May 2023"
      }
    ]
  }
]
```

经过 python converted_answer.py 后得到的是:

```json
[
  {
    "question": "When did Caroline go to the LGBTQ support group?",
    "answer": "7 May 2023",
    "response": "7 May 2023",
    "category": 2
  }
]
```

运行命令:

python merge_turns_into_dialog.py; python generate_dialog_summary.py; python generate_session_summary.py; python retrieve_summaries.py; python generate_answer.py
