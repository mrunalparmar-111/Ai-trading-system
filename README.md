# AI-Powered Multi-Agent Trading System

A production-grade autonomous trading pipeline using a multi-LLM architecture. Each AI agent is assigned a specific role in the decision pipeline, with intelligent API routing across Claude (Anthropic), GPT-4o (OpenAI), and Gemini.

## Architecture

```
Agent 0: Global Macro Gate (Gemini) 
    ↓ CLEAR / CAUTION / BLOCK
Prompt Injection Sanitizer
    ↓
Fractal Strategy Agent (Claude)
    ↓
Signal Aggregator + Conflict Resolver
    ↓
Financial Data Validator (yfinance cross-check)
    ↓
Regime Detector (Bull/Bear/Ranging + VIX)
    ↓
DNA Memory Loop (historical archetype matching)
    ↓
Confidence Calibrator (Kelly Criterion)
    ↓
Portfolio Correlation Guard
    ↓
Authenticated Kill Switch (HMAC)
    ↓
Human Approval Gate
    ↓
Paper / Live Execution (Alpaca)
```

## Key Features

- **Multi-LLM routing** — Claude for fractal analysis, Gemini for macro, GPT-4o fallback
- **Prompt injection defense** — sanitizes all external data (news, market feeds) before it hits any LLM
- **Financial data validation** — cross-checks LLM claims against real yfinance data; penalizes confidence on hallucinations
- **DNA Memory Loop** — stores trade archetypes by market regime; modifies confidence based on historical edge
- **Authenticated Kill Switch** — HMAC-signed emergency halt; numeric thresholds for drawdown/consecutive losses
- **Portfolio Correlation Guard** — blocks or reduces size if new position correlates >90% with open positions
- **VIX-based regime detection** — classifies market into Bull/Bear/Ranging × High/Low volatility
- **Paper trading mode** — full pipeline runs in simulation before any live execution

## Tech Stack

- Python 3.11+
- Anthropic, OpenAI, Google Gemini APIs
- FastAPI + Redis (backend)
- yfinance (market data)
- Alpaca (trade execution)
- asyncio (concurrent agent execution)

## Setup

```bash
# 1. Clone and create virtual environment
git clone https://github.com/mrunalparmar-111/ai-trading-system.git
cd ai-trading-system
python -m venv venv && source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create your .env file (never commit this)
cp .env.example .env
# Edit .env and add your API keys

# 4. Run in paper trading mode
python main.py NVDA
```

## Environment Variables

Create a `.env` file based on `.env.example`:

```
ANTHROPIC_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here
GEMINI_API_KEY=your_key_here
KILL_SWITCH_SECRET=your_secret_here
FASTAPI_URL=http://localhost:8000
NOTIFICATION_WEBHOOK=optional_slack_webhook
```

## Security Notes

- All API keys are loaded from `.env` — never hardcoded
- `.env` is in `.gitignore` and will never be committed
- External data (news, market feeds) is sanitized for prompt injection before reaching any LLM
- Kill switch uses HMAC authentication — cannot be triggered without the secret key

## Project Structure

```
trading-system/
├── main.py               # Entry point
├── pipeline.py           # Master pipeline orchestrator
├── agents/
│   └── macro_gate.py     # Agent 0: Global macro analysis
├── core/
│   ├── llm_router.py     # Multi-LLM routing with fallback
│   ├── injection_sanitizer.py  # Prompt injection defense
│   ├── financial_validator.py  # LLM hallucination checker
│   ├── pipeline_controls.py    # Kill switch, signal resolver, correlation guard
│   └── dna_memory.py     # Trade memory, regime detection, confidence calibration
└── utils/
    └── watchdog.py       # System health monitor
```

## Disclaimer

This project is for educational and research purposes. Paper trading mode is enabled by default. Never trade with money you cannot afford to lose.

---
Built by Mrunal Parmar | MS Cybersecurity, DePaul University
