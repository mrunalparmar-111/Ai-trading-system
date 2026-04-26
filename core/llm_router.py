"""FIX L1 — LLM Router with Fallback, Retry, Per-Agent Defaults"""
import asyncio, logging, time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

AGENT_FALLBACK_DEFAULTS = {
    "macro_gate":        {"status": "CAUTION",  "reason": "api_timeout", "confidence": 0},
    "fractal_agent":     {"signal": "NO_TRADE", "reason": "api_timeout", "confidence": 0},
    "signal_aggregator": {"signal": "NO_TRADE", "confidence": 0, "reason": "api_timeout"},
    "risk_gate":         {"approved": False,    "reason": "api_timeout"},
    "news_reader":       {"summary": "",        "sentiment": "NEUTRAL",  "reason": "api_timeout"},
    "dna_memory":        {"archetypes": [],     "reason": "api_timeout"},
}
RETRY_CONFIG = {"max_retries": 3, "base_delay_seconds": 2.0, "timeout_seconds": 15.0}

class ModelProvider(Enum):
    CLAUDE = "claude"; OPENAI = "openai"; GEMINI = "gemini"

@dataclass
class LLMResponse:
    success: bool; content: str; model_used: str; latency_ms: float
    retries_used: int; fallback_triggered: bool; fallback_data: Optional[dict] = None

class LLMRouter:
    def __init__(self, anthropic_key=None, openai_key=None, gemini_key=None):
        self.clients = {}; self._keys = {}
        if anthropic_key:
            self._keys[ModelProvider.CLAUDE] = anthropic_key; self.clients[ModelProvider.CLAUDE] = True
        if openai_key:
            self._keys[ModelProvider.OPENAI] = openai_key; self.clients[ModelProvider.OPENAI] = True
        if gemini_key:
            self._keys[ModelProvider.GEMINI] = gemini_key; self.clients[ModelProvider.GEMINI] = True

    async def call(self, agent_name, prompt, preferred_model="claude", system_prompt="", max_tokens=1024):
        try: provider = ModelProvider(preferred_model)
        except ValueError: provider = ModelProvider.CLAUDE
        fallback_chain = self._get_fallback_chain(provider)
        start = time.time(); retries_used = 0
        for attempt_provider in fallback_chain:
            for attempt in range(RETRY_CONFIG["max_retries"]):
                try:
                    content = await asyncio.wait_for(
                        self._call_provider(attempt_provider, prompt, system_prompt, max_tokens),
                        timeout=RETRY_CONFIG["timeout_seconds"])
                    latency_ms = (time.time()-start)*1000
                    return LLMResponse(True, content, attempt_provider.value, latency_ms, retries_used, attempt_provider!=provider)
                except Exception as e:
                    retries_used += 1
                    delay = RETRY_CONFIG["base_delay_seconds"]*(2**attempt)
                    logger.warning(f"[{agent_name}] {attempt_provider.value} attempt {attempt+1} failed: {type(e).__name__}. Retry in {delay:.1f}s")
                    await asyncio.sleep(delay)
        latency_ms = (time.time()-start)*1000
        fallback_data = AGENT_FALLBACK_DEFAULTS.get(agent_name, {"status":"CAUTION","reason":"api_timeout"})
        logger.error(f"[{agent_name}] ALL providers failed. Safe default: {fallback_data}")
        return LLMResponse(False, "", "fallback", latency_ms, retries_used, True, fallback_data)

    def _get_fallback_chain(self, preferred):
        all_p = [ModelProvider.CLAUDE, ModelProvider.GEMINI, ModelProvider.OPENAI]
        available = [p for p in all_p if p in self.clients]
        chain = [preferred] if preferred in available else []
        chain += [p for p in available if p != preferred]
        return chain if chain else [preferred]

    async def _call_provider(self, provider, prompt, system_prompt, max_tokens):
        if provider == ModelProvider.CLAUDE:
            import anthropic
            client = anthropic.AsyncAnthropic(api_key=self._keys[ModelProvider.CLAUDE])
            r = await client.messages.create(model="claude-sonnet-4-6", max_tokens=max_tokens,
                system=system_prompt or "You are a precise financial analysis agent. Return only valid JSON.",
                messages=[{"role":"user","content":prompt}])
            return r.content[0].text
        elif provider == ModelProvider.OPENAI:
            import openai
            client = openai.AsyncOpenAI(api_key=self._keys[ModelProvider.OPENAI])
            msgs = ([{"role":"system","content":system_prompt}] if system_prompt else []) + [{"role":"user","content":prompt}]
            r = await client.chat.completions.create(model="gpt-4o", messages=msgs, max_tokens=max_tokens)
            return r.choices[0].message.content
        elif provider == ModelProvider.GEMINI:
            from google import genai
            client = genai.Client(api_key=self._keys[ModelProvider.GEMINI])
            full = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
            r = await asyncio.to_thread(client.models.generate_content, model="gemini-2.0-flash", contents=full)
            return r.text
        raise ValueError(f"Unknown provider: {provider}")
