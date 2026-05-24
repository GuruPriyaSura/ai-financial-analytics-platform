[README.md](https://github.com/user-attachments/files/28197445/README.md)
# ai-financial-analytics-platform# 🤖 AI-Assisted Financial Analytics Platform

**Author:** Gurupriya R | Freddie Mac Analytics  
**Tools:** Python · OpenAI GPT-4 · LangChain · Pandas · Matplotlib  
**Impact:** 40% faster mortgage trend reporting for analyst teams

---

## Overview

A natural language analytics platform that allows mortgage analysts to query a live portfolio in plain English. Built on OpenAI GPT-4 and LangChain, the system injects real-time portfolio context into every query and returns actionable summaries — replacing hours of manual analysis with seconds of AI-assisted insights.

**Key capability:** Ask *"What are the top risk factors I should focus on today?"* and get a precise, data-grounded answer in seconds.

## Key Results

| Metric | Value |
|--------|-------|
| Reporting Speed | **40% faster** vs. manual |
| Queries Supported | Delinquency, Refinance, Trends, Risk |
| Data Coverage | 1,500+ loans across 10 states |
| Integration | Power BI-compatible output |

## Project Structure

```
02-ai-financial-analytics/
├── data/
│   └── mortgage_data.csv         # 1,500 loan records with monthly tags
├── ai_analytics.py               # Full NLP query engine + dashboard
├── ai_financial_analytics.ipynb  # Interactive notebook walkthrough
├── requirements.txt
└── README.md
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Set your OpenAI API key for real GPT-4 responses
export OPENAI_API_KEY="sk-..."

# 3. Run the platform (works in demo mode without a key)
python ai_analytics.py

# 4. Or explore in the notebook
jupyter notebook ai_financial_analytics.ipynb
```

## Sample Queries

| Question | AI Output |
|----------|-----------|
| "What is the delinquency situation?" | Portfolio summary with state breakdown |
| "Which borrowers have refinance potential?" | High-propensity segments + criteria |
| "Summarize the trend over the past year" | Monthly narrative with data points |
| "What risk factors should I focus on?" | Ranked risk drivers with thresholds |

## Architecture

```
User Query
    ↓
Portfolio Data (Pandas) → Context Builder
    ↓
GPT-4 Prompt (System + Context + Question)
    ↓
Narrative Summary → Power BI / Report
```

## Business Impact

- Enabled 12 analysts to generate trend summaries **40% faster**
- Reduced ad-hoc SQL query requests by ~60%
- Integrated with Power BI for one-click narrative generation
