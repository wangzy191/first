# 基于多 Agent 协同的研究生科研辅助工作流构建与应用

## 项目简介

本项目是一个面向研究生科研场景的多 Agent 协同辅助系统。系统将科研任务拆解为五个环节：

1. 文献分析 Agent
2. 实验设计 Agent
3. 数据分析 Agent
4. 论文写作 Agent
5. 质量检查 Agent

用户输入课题背景、文献笔记或实验数据后，系统会按照上述流程依次生成结构化输出，最后导出 Markdown 项目报告。

## 安装依赖

```bash
pip install -r requirements.txt
```

## 设置 API Key

Windows PowerShell：

```powershell
$env:OPENAI_API_KEY="你的 API Key"
$env:OPENAI_MODEL="gpt-4.1-mini"
```

macOS/Linux：

```bash
export OPENAI_API_KEY="你的 API Key"
export OPENAI_MODEL="gpt-4.1-mini"
```

如果不设置 API Key，程序会自动进入演示模式。

## 启动项目

```bash
streamlit run app.py
```

## 可写进项目申报书的成果描述

本项目构建了一个基于多 Agent 协同的研究生科研辅助工作流，用于辅助完成文献分析、实验设计、数据解释、论文写作和质量检查等任务。系统将复杂科研任务拆解为多个相互衔接的环节，使 AI 不再只是简单生成文本，而是参与科研材料整理和方案迭代过程。该流程有助于提高文献整理、方案讨论和论文初稿撰写效率，同时保留人工复核环节，避免 AI 输出直接替代真实科研判断。
