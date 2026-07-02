# 🚀 LangSmith Masterclass: LangChain, LangGraph & Groq

[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-orange.svg?style=for-the-badge&logo=chain)](https://github.com/langchain-ai/langchain)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.6-red.svg?style=for-the-badge)](https://github.com/langchain-ai/langgraph)
[![LangSmith](https://img.shields.io/badge/LangSmith-Enabled-green.svg?style=for-the-badge&logo=hubspot)](https://smith.langchain.com/)
[![Groq](https://img.shields.io/badge/Groq-Llama%203.3-pink.svg?style=for-the-badge)](https://groq.com/)

A comprehensive reference template repository showing how to build, trace, debug, and monitor state-of-the-art LLM applications. It covers everything from basic prompt chaining to RAG pipelines, ReAct agents, and parallel evaluation workflows using LangGraph and Groq, with full observability powered by LangSmith.

---

## 🗺️ System Workflows & Architecture

Here is how the key workflows in this repository are structured:

### 1. Sequential LLM Chain (`2_sequential_chain.py`)
```mermaid
graph LR
    Topic([Topic Input]) --> Prompt1[Report Prompt]
    Prompt1 --> LLM1(Llama 3.3 70B)
    LLM1 --> Parser1[Str Parser]
    Parser1 --> Prompt2[Summary Prompt]
    Prompt2 --> LLM2(Llama 3.3 70B)
    LLM2 --> Summary([5-Pointer Summary])
```

### 2. Parallel Essay Evaluator Graph (`5_langgraph.py`)
```mermaid
graph TD
    START([START]) --> LanguageNode[Evaluate Language Node]
    START --> AnalysisNode[Evaluate Analysis Node]
    START --> ThoughtNode[Evaluate Clarity Node]
    LanguageNode --> OverallNode[Overall Evaluation Node]
    AnalysisNode --> OverallNode
    ThoughtNode --> OverallNode
    OverallNode --> END([END])
```

---

## 📁 Repository Structure & Features

| File Name | Category | Description |
| :--- | :--- | :--- |
| 🚀 **[1_simple_llm_call.py](file:///d:/Agentic%20AI/LangSmith%20Master/1_simple_llm_call.py)** | Core | Basic Llama 3.3 model execution and string output parsing. |
| ⛓️ **[2_sequential_chain.py](file:///d:/Agentic%20AI/LangSmith%20Master/2_sequential_chain.py)** | Chaining | Sequential pipeline: Generates a detailed topic report and automatically summaries it into key points. |
| 📚 **[3_rag_v1.py](file:///d:/Agentic%20AI/LangSmith%20Master/3_rag_v1.py) - [3_rag_v4.py](file:///d:/Agentic%20AI/LangSmith%20Master/3_rag_v4.py)** | RAG | PDF ingestion (`islr.pdf`), chunking, vector indexing, retrieval, and trace-logging using custom feedback metrics. |
| 🤖 **[4_agent.py](file:///d:/Agentic%20AI/LangSmith%20Master/4_agent.py)** | Agents | ReAct agent equipped with DuckDuckGo Search and a free Geocoding weather tool powered by Open-Meteo. |
| 📊 **[5_langgraph.py](file:///d:/Agentic%20AI/LangSmith%20Master/5_langgraph.py)** | LangGraph | Parallel evaluation stategraph. Automatically extracts scores and detailed feedback dynamically. |
| 🛠️ **[requirements.txt](file:///d:/Agentic%20AI/LangSmith%20Master/requirements.txt)** | Config | Pip packages list mapped to compatible SDK versions. |

---

## ⚙️ Setup & Local Execution

### 1. Environment Setup
Create a `.env` file in the root folder and add your keys:
```env
GROQ_API_KEY=your_groq_api_key
OPENAI_API_KEY=your_openai_api_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=langsmith-demo
```

### 2. Activate Virtual Environment
Restore standard paths and activate:
```bash
source fix_path.sh
```
*(Or manually: `source myenv/Scripts/activate`)*

### 3. Run Scripts
```bash
# Test simple call
python 1_simple_llm_call.py

# Run sequential chain
python 2_sequential_chain.py

# Run ReAct weather agent
python 4_agent.py

# Run parallel graph evaluator
python 5_langgraph.py
```

---

## 📈 Observability & Tracing (LangSmith)

Each run automatically uploads trace statistics, tags, parameters, and outputs to the LangSmith backend:
* **Traceable Spans**: Granular latency and token counting per graph node.
* **Metadata Logging**: Model names, parameters, and temperature levels are stored for performance audits.
* **Runs List**: Navigate to your LangSmith Dashboard to monitor and debug errors in real-time.

---

*Developed by [@udayrastogi0531](https://github.com/udayrastogi0531)*
