"""
基于多 Agent 协同的研究生科研辅助工作流构建与应用
Graduate Research Multi-Agent Assistant

运行方式：
1. pip install -r requirements.txt
2. 设置环境变量 OPENAI_API_KEY，例如：
   Windows PowerShell:  $env:OPENAI_API_KEY="你的key"
   macOS/Linux:        export OPENAI_API_KEY="你的key"
3. streamlit run app.py

说明：
- 有 OPENAI_API_KEY 时调用大模型。
- 没有 OPENAI_API_KEY 时进入演示模式，仍可看到完整流程。
"""

from __future__ import annotations

import os
import io
import json
import time
import textwrap
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st


# =========================
# 1. 基础配置
# =========================

APP_TITLE = "多 Agent 协同科研辅助工作流"
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


@dataclass
class Agent:
    name: str
    role: str
    system_prompt: str


AGENTS: Dict[str, Agent] = {
    "literature": Agent(
        name="文献分析 Agent",
        role="负责提取研究背景、研究问题、方法、结论与不足",
        system_prompt="""
你是一名严谨的研究生科研文献分析助手。你的任务是从用户给出的课题背景、文献摘要或片段中，提取对科研有用的信息。
输出要求：
1. 用中文回答。
2. 不要编造不存在的文献信息。
3. 如果用户没有给出文献内容，要明确说明“需要进一步补充文献”。
4. 按照：研究背景、核心问题、常用方法、关键参数、已有不足、可借鉴点 六部分输出。
5. 语言要像研究生项目材料，避免空话。
""".strip(),
    ),
    "experiment": Agent(
        name="实验设计 Agent",
        role="负责变量拆解、对照组设置、实验步骤和风险提示",
        system_prompt="""
你是一名科研实验设计助手，擅长把研究目标拆解成可执行实验方案。
输出要求：
1. 用中文回答。
2. 重点给出可操作的实验变量、对照组、评价指标、测试方法。
3. 每个建议都要说明目的，避免只罗列。
4. 对安全风险、仪器限制和可能失败原因给出提醒。
5. 不要夸大实验效果，不要编造数据。
""".strip(),
    ),
    "data": Agent(
        name="数据分析 Agent",
        role="负责识别数据趋势、异常点和可能机理",
        system_prompt="""
你是一名实验数据分析助手，擅长根据表格数据、实验条件和现象判断规律。
输出要求：
1. 用中文回答。
2. 先总结数据趋势，再判断异常点，最后给出可能机理和下一步验证建议。
3. 对不确定的结论使用“可能”“推测”“需要进一步验证”等表述。
4. 不要凭空生成用户没有提供的实验数据。
""".strip(),
    ),
    "writing": Agent(
        name="论文写作 Agent",
        role="负责把前面结果整理成论文式表述、PPT汇报文字和项目成果描述",
        system_prompt="""
你是一名研究生论文与项目材料写作助手。你的任务是把前面多个 Agent 的结果整理成自然、规范、不生硬的中文内容。
输出要求：
1. 不要写得太 AI 化，不要堆砌高级词。
2. 语言要适合研究生论文、项目申报或PPT汇报。
3. 逻辑顺序清楚：问题—方法—结果—意义。
4. 给出“项目成果描述”“工作流程”“可量化成效”三部分。
5. 可量化成效如果没有真实数据，要标注为“可根据实际情况调整”。
""".strip(),
    ),
    "review": Agent(
        name="质量检查 Agent",
        role="负责检查逻辑、风险、格式、重复表达和可落地性",
        system_prompt="""
你是一名科研项目质量检查助手。你的任务是对最终内容进行审查。
输出要求：
1. 用中文回答。
2. 从逻辑完整性、可操作性、数据真实性、表达自然度、格式规范性五方面检查。
3. 明确指出需要修改的地方。
4. 最后给出一个改进后的简洁版最终表述。
""".strip(),
    ),
}


# =========================
# 2. 工具函数
# =========================


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数。中文场景下只用于预算展示，不作为精确计费依据。"""
    if not text:
        return 0
    chinese_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_chars = len(text) - chinese_chars
    return int(chinese_chars * 1.1 + other_chars / 4) + 1


def build_token_plan(total_budget: int) -> Dict[str, int]:
    """给五个 Agent 分配 token 预算。"""
    ratios = {
        "文献分析": 0.25,
        "实验设计": 0.25,
        "数据分析": 0.20,
        "论文写作": 0.20,
        "质量检查": 0.10,
    }
    return {k: int(total_budget * v) for k, v in ratios.items()}


def safe_read_uploaded_file(uploaded_file) -> str:
    """读取 txt/csv/md 文件内容，用于传给 Agent。"""
    if uploaded_file is None:
        return ""

    file_name = uploaded_file.name.lower()
    raw = uploaded_file.read()

    if file_name.endswith(".csv"):
        try:
            df = pd.read_csv(io.BytesIO(raw))
            return df.to_csv(index=False)
        except Exception:
            return raw.decode("utf-8", errors="ignore")

    return raw.decode("utf-8", errors="ignore")


def summarize_dataframe(df: pd.DataFrame) -> str:
    """生成基础数据摘要，帮助数据 Agent 判断趋势。"""
    lines: List[str] = []
    lines.append(f"数据规模：{df.shape[0]} 行，{df.shape[1]} 列。")
    lines.append("字段名称：" + "，".join(map(str, df.columns.tolist())))

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        lines.append("\n数值型字段统计：")
        desc = df[numeric_cols].describe().round(4).T
        lines.append(desc.to_markdown())

        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr(numeric_only=True).round(3)
            lines.append("\n数值字段相关系数：")
            lines.append(corr.to_markdown())
    else:
        lines.append("未识别到数值型字段，建议检查数据格式。")

    preview = df.head(10).to_markdown(index=False)
    lines.append("\n前 10 行数据预览：")
    lines.append(preview)
    return "\n".join(lines)


def demo_response(agent_key: str, user_prompt: str) -> str:
    """没有 API Key 时的演示输出。"""
    topic = "用户输入的科研课题"
    for line in user_prompt.splitlines():
        if line.strip().startswith("课题名称"):
            topic = line.split("：", 1)[-1].strip() or topic

    demos = {
        "literature": f"""
### 1. 研究背景
围绕“{topic}”，已有研究通常关注材料制备、反应过程调控、性能评价和机理解释等方面。该方向的难点在于变量较多，单纯依靠人工阅读文献容易遗漏关键参数。

### 2. 核心问题
需要明确研究对象、核心变量、评价指标以及与已有工作的区别。建议重点比较不同实验条件下产物生成、结构变化或性能提升的差异。

### 3. 常用方法
可采用文献归纳、对照实验、表征分析和数据趋势判断相结合的方法。文献中常见的关键信息包括实验条件、样品处理方式、表征手段和性能指标。

### 4. 关键参数
建议重点记录温度、时间、气氛、功率、电压、流量、样品质量、测试窗口和重复次数等参数。

### 5. 已有不足
很多研究只给出最终性能结果，对中间过程、失败样品和参数选择原因说明不足。

### 6. 可借鉴点
本项目可利用 AI Agent 对文献进行结构化整理，从而减少重复阅读时间，并提高实验方案设计的系统性。
""".strip(),
        "experiment": f"""
### 1. 实验变量设计
建议将变量分为主变量和辅助变量。主变量用于回答核心科学问题，辅助变量用于保证实验可重复。

### 2. 对照组设置
至少设置空白组、常规处理组和 AI 辅助优化组。这样可以体现多 Agent 工作流对实验设计效率和方案完整性的提升。

### 3. 评价指标
可从文献整理时间、方案修改轮次、数据解释耗时、论文初稿生成时间和格式错误数量等方面评价。

### 4. 执行流程
先输入课题背景，再由文献分析 Agent 提取研究现状；随后由实验设计 Agent 给出变量和对照组；数据分析 Agent 解释实验结果；最后由写作 Agent 和检查 Agent 形成项目成果描述。

### 5. 风险提示
AI 输出不能直接作为最终结论，涉及实验安全、关键数据和参考文献时必须人工复核。
""".strip(),
        "data": """
### 1. 数据趋势
如果上传了 CSV 数据，系统会自动统计行列数、数值字段范围、均值和相关系数，并辅助判断主要变化趋势。

### 2. 异常点判断
对于明显偏离整体趋势的数据点，应优先检查实验记录、样品编号、仪器状态和单位换算。

### 3. 可能机理
数据变化应结合实验条件解释，不能只根据数值大小直接下结论。

### 4. 下一步建议
建议补充重复实验，并将关键变量控制在较小范围内进一步验证。
""".strip(),
        "writing": f"""
### 项目成果描述
本项目构建了一个基于多 Agent 协同的研究生科研辅助工作流，用于辅助完成文献分析、实验设计、数据解释、论文写作和质量检查等任务。该工作流将复杂科研任务拆解为多个相互衔接的环节，使 AI 不再只是简单生成文本，而是参与科研材料整理和方案迭代过程。

### 工作流程
系统首先由文献分析 Agent 提取研究背景、核心问题和已有不足；随后实验设计 Agent 根据研究目标提出变量设置、对照组和评价指标；数据分析 Agent 对实验数据进行趋势识别和异常判断；论文写作 Agent 将前面结果整理为规范文字；最后质量检查 Agent 对逻辑、格式和真实性进行复核。

### 可量化成效
在实际应用中，该流程可将文献初筛、实验方案讨论和论文材料整理集中到同一平台中完成。文献整理时间、方案修改时间和初稿撰写时间可根据实际使用情况进行统计，预计可提升整体科研准备效率。
""".strip(),
        "review": """
### 1. 逻辑完整性
整体流程较完整，能够体现多 Agent 分工协作的特点。

### 2. 可操作性
项目可以通过 Streamlit 页面直接运行，适合作为课程项目或创新实践项目原型。

### 3. 数据真实性
涉及效率提升比例时，应使用真实记录或写成“约”“可根据实际情况调整”。

### 4. 表达自然度
建议避免过度强调“智能化赋能”等空泛表达，多写具体流程和实际作用。

### 5. 改进后的简洁版最终表述
本项目面向研究生科研场景，构建了一个多 Agent 协同辅助系统，将文献分析、实验设计、数据分析、论文写作和质量检查整合为连续工作流。系统能够根据用户输入的课题背景和实验数据，分阶段生成结构化建议和项目成果文本，从而提高科研材料整理和方案讨论效率。项目运行过程中保留人工复核环节，避免 AI 输出直接替代真实实验判断，使 AI 更适合作为科研辅助工具而非结论生成工具。
""".strip(),
    }
    return demos.get(agent_key, "演示模式输出。")


def call_llm(agent_key: str, user_prompt: str, model: str, temperature: float = 0.3) -> str:
    """调用 OpenAI Responses API；没有 API Key 时自动演示。"""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return demo_response(agent_key, user_prompt)

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        agent = AGENTS[agent_key]

        response = client.responses.create(
            model=model,
            temperature=temperature,
            input=[
                {"role": "system", "content": agent.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        # 新版 SDK 一般有 output_text；这里加兼容解析，避免不同版本报错。
        if hasattr(response, "output_text") and response.output_text:
            return response.output_text

        # 兼容手动解析
        output_parts: List[str] = []
        for item in getattr(response, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                text = getattr(content, "text", None)
                if text:
                    output_parts.append(text)
        return "\n".join(output_parts).strip() or str(response)

    except Exception as exc:
        return f"调用模型时出现错误：{exc}\n\n已切换为演示输出：\n\n{demo_response(agent_key, user_prompt)}"


def build_agent_prompt(
    stage: str,
    topic: str,
    background: str,
    literature_text: str,
    data_summary: str,
    previous_outputs: Dict[str, str],
) -> str:
    """为不同 Agent 构建输入。"""
    base = f"""
课题名称：{topic}

用户提供的研究背景：
{background or "未提供"}

用户提供的文献/资料内容：
{literature_text or "未提供"}

上传数据摘要：
{data_summary or "未上传数据"}
""".strip()

    previous = "\n\n".join(
        [f"【{AGENTS[k].name}输出】\n{v}" for k, v in previous_outputs.items()]
    )

    instructions = {
        "literature": "请完成文献分析，提取该课题可借鉴的信息。",
        "experiment": "请结合文献分析结果，设计科研实验或项目实施流程。",
        "data": "请结合上传数据摘要和前面结果，分析趋势、异常点和下一步验证方向。",
        "writing": "请整合前面所有 Agent 的结果，生成项目成果描述、工作流程和可量化成效。",
        "review": "请检查最终成果描述，并给出修改意见和改进后的版本。",
    }

    if previous:
        return base + "\n\n" + previous + "\n\n" + instructions[stage]
    return base + "\n\n" + instructions[stage]


def make_markdown_report(
    topic: str,
    background: str,
    token_plan: Dict[str, int],
    outputs: Dict[str, str],
) -> str:
    """导出 Markdown 报告。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report = [
        f"# {topic or '多 Agent 协同科研辅助工作流报告'}",
        "",
        f"生成时间：{now}",
        "",
        "## 一、项目背景",
        background or "未填写。",
        "",
        "## 二、Token 预算分配",
        "| 环节 | 预算 token |",
        "|---|---:|",
    ]
    for k, v in token_plan.items():
        report.append(f"| {k} | {v} |")

    stage_titles = {
        "literature": "三、文献分析 Agent 输出",
        "experiment": "四、实验设计 Agent 输出",
        "data": "五、数据分析 Agent 输出",
        "writing": "六、论文写作 Agent 输出",
        "review": "七、质量检查 Agent 输出",
    }

    for key, title in stage_titles.items():
        report.extend(["", f"## {title}", outputs.get(key, "未生成。")])

    return "\n".join(report)


# =========================
# 3. Streamlit 页面
# =========================


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🧪", layout="wide")

    st.title("🧪 基于多 Agent 协同的研究生科研辅助工作流")
    st.caption("文献分析 → 实验设计 → 数据分析 → 论文写作 → 质量检查")

    with st.sidebar:
        st.header("运行设置")
        model = st.text_input("模型名称", value=DEFAULT_MODEL)
        temperature = st.slider("生成随机性 temperature", 0.0, 1.0, 0.3, 0.1)
        total_budget = st.number_input("本次 token 预算", min_value=1000, max_value=200000, value=12000, step=1000)
        token_plan = build_token_plan(int(total_budget))

        st.subheader("Token plan")
        for k, v in token_plan.items():
            st.write(f"{k}: {v}")

        if os.getenv("OPENAI_API_KEY", "").strip():
            st.success("已检测到 OPENAI_API_KEY，将调用模型。")
        else:
            st.warning("未检测到 OPENAI_API_KEY，当前为演示模式。")

    col1, col2 = st.columns([1.05, 0.95])

    with col1:
        st.subheader("1. 输入课题信息")
        topic = st.text_input(
            "课题名称",
            value="基于多 Agent 协同的研究生科研辅助工作流构建与应用",
        )
        background = st.text_area(
            "研究背景 / 项目需求",
            height=180,
            value=(
                "研究生科研过程中常需要完成文献阅读、实验方案设计、数据解释、论文写作和格式检查等任务。"
                "这些任务之间存在明显的上下游关系，但传统 AI 使用方式多停留在单次问答，难以形成连续工作流。"
                "本项目希望构建一个多 Agent 协同系统，提高科研材料整理和方案讨论效率。"
            ),
        )

        uploaded_text_file = st.file_uploader(
            "上传文献摘要/笔记文件，可选：txt、md、csv",
            type=["txt", "md", "csv"],
            key="literature_file",
        )
        literature_text = safe_read_uploaded_file(uploaded_text_file)

        uploaded_data_file = st.file_uploader(
            "上传实验数据 CSV，可选",
            type=["csv"],
            key="data_file",
        )

        data_summary = ""
        if uploaded_data_file is not None:
            try:
                df = pd.read_csv(uploaded_data_file)
                st.write("数据预览：")
                st.dataframe(df.head(20), use_container_width=True)
                data_summary = summarize_dataframe(df)
            except Exception as exc:
                st.error(f"CSV 读取失败：{exc}")

        combined_text = "\n".join([topic, background, literature_text, data_summary])
        st.info(f"当前输入内容粗略估算：约 {estimate_tokens(combined_text)} tokens")

        run_all = st.button("🚀 一键运行多 Agent 工作流", type="primary", use_container_width=True)

    with col2:
        st.subheader("2. Agent 分工")
        for key, agent in AGENTS.items():
            with st.expander(agent.name, expanded=False):
                st.write(f"**角色：** {agent.role}")
                st.write(agent.system_prompt)

    if "outputs" not in st.session_state:
        st.session_state.outputs = {}

    if run_all:
        if not topic.strip():
            st.error("请先填写课题名称。")
            return

        outputs: Dict[str, str] = {}
        stages = ["literature", "experiment", "data", "writing", "review"]
        progress = st.progress(0)
        status = st.empty()

        for idx, stage in enumerate(stages, start=1):
            agent = AGENTS[stage]
            status.write(f"正在运行：{agent.name} ...")
            prompt = build_agent_prompt(
                stage=stage,
                topic=topic,
                background=background,
                literature_text=literature_text,
                data_summary=data_summary,
                previous_outputs=outputs,
            )
            outputs[stage] = call_llm(
                agent_key=stage,
                user_prompt=prompt,
                model=model,
                temperature=float(temperature),
            )
            progress.progress(idx / len(stages))
            time.sleep(0.2)

        st.session_state.outputs = outputs
        status.success("全部 Agent 已完成。")

    if st.session_state.outputs:
        st.divider()
        st.subheader("3. 工作流输出结果")

        tabs = st.tabs([AGENTS[k].name for k in ["literature", "experiment", "data", "writing", "review"]])
        for tab, key in zip(tabs, ["literature", "experiment", "data", "writing", "review"]):
            with tab:
                st.markdown(st.session_state.outputs.get(key, "未生成。"))

        report_md = make_markdown_report(
            topic=topic,
            background=background,
            token_plan=token_plan,
            outputs=st.session_state.outputs,
        )

        st.download_button(
            label="📄 下载 Markdown 项目报告",
            data=report_md.encode("utf-8"),
            file_name="multi_agent_research_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

        with st.expander("查看完整 Markdown 报告源码"):
            st.code(report_md, language="markdown")


if __name__ == "__main__":
    main()
