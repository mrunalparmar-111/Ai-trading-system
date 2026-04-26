"""FIX L7 — Macro Gate with Timeout, Staleness Guard, Circuit Breaker"""
import asyncio, json, logging, time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

MACRO_GATE_TIMEOUT = 15.0
DATA_STALENESS_LIMIT = 30*60
CIRCUIT_BREAKER_THRESHOLD = 3

class MacroStatus(Enum):
    CLEAR="CLEAR"; CAUTION="CAUTION"; BLOCK="BLOCK"

@dataclass
class MacroIndicators:
    dxy: Optional[float]=None; ten_year_yield: Optional[float]=None
    nikkei: Optional[float]=None; ftse: Optional[float]=None; vix: Optional[float]=None
    spy_trend: Optional[str]=None; fetched_at: float=field(default_factory=time.time)
    def is_stale(self): return (time.time()-self.fetched_at)>DATA_STALENESS_LIMIT
    def completeness_pct(self):
        fields=[self.dxy,self.ten_year_yield,self.nikkei,self.ftse,self.vix]
        return sum(1 for f in fields if f is not None)/len(fields)

@dataclass
class MacroGateResult:
    status: MacroStatus; confidence: int; reasoning: str
    indicators: Optional[MacroIndicators]=None; timed_out: bool=False
    data_stale: bool=False; data_incomplete: bool=False; latency_ms: float=0.0

class MacroGate:
    def __init__(self, llm_router, sanitizer):
        self.llm_router=llm_router; self.sanitizer=sanitizer
        self._consecutive_failures=0; self._circuit_open=False; self._last_result=None

    async def evaluate(self):
        start = time.time()
        if self._circuit_open:
            logger.warning("[MACRO GATE] Circuit breaker OPEN — CAUTION")
            return MacroGateResult(MacroStatus.CAUTION,0,"Circuit breaker open",latency_ms=(time.time()-start)*1000)
        try:
            result = await asyncio.wait_for(self._evaluate_internal(), timeout=MACRO_GATE_TIMEOUT)
            self._consecutive_failures=0; self._circuit_open=False; self._last_result=result
            return result
        except asyncio.TimeoutError:
            self._consecutive_failures+=1
            logger.warning(f"[MACRO GATE] TIMEOUT (failure #{self._consecutive_failures})")
            self._check_circuit_breaker()
            return MacroGateResult(MacroStatus.CAUTION,0,f"Timeout after {MACRO_GATE_TIMEOUT}s",timed_out=True,latency_ms=(time.time()-start)*1000)
        except Exception as e:
            self._consecutive_failures+=1
            logger.error(f"[MACRO GATE] Error: {e}")
            self._check_circuit_breaker()
            return MacroGateResult(MacroStatus.CAUTION,0,f"Error: {type(e).__name__}",latency_ms=(time.time()-start)*1000)

    async def _evaluate_internal(self):
        start = time.time()
        indicators = await self._fetch_macro_indicators()
        if indicators.is_stale():
            return MacroGateResult(MacroStatus.CAUTION,20,"Macro data stale (>30 min)",indicators=indicators,data_stale=True,latency_ms=(time.time()-start)*1000)
        if indicators.completeness_pct()<0.6:
            return MacroGateResult(MacroStatus.CAUTION,10,f"Incomplete data ({indicators.completeness_pct():.0%})",indicators=indicators,data_incomplete=True,latency_ms=(time.time()-start)*1000)
        indicator_summary = self._format_indicators(indicators)
        safe_summary = self.sanitizer.sanitize(indicator_summary, source="market_data").clean_text
        prompt = f"""You are Agent 0: Global Macro Gate for a trading system.
Analyze these real-time macro indicators and return a JSON assessment.

{safe_summary}

Return ONLY valid JSON:
{{"status": "CLEAR" | "CAUTION" | "BLOCK",
  "confidence": <integer 0-100>,
  "primary_risk": "<string>",
  "reasoning": "<2-3 sentences>"}}

BLOCK if: major risk-off event, DXY spike >1%, 10Y spike >10bps intraday, VIX >30
CAUTION if: mixed signals, any uncertainty
CLEAR if: stable macro, no major risks"""
        llm_response = await self.llm_router.call(agent_name="macro_gate", prompt=prompt, preferred_model="gemini")
        if not llm_response.success:
            return MacroGateResult(MacroStatus.CAUTION,0,f"LLM failed",indicators=indicators,latency_ms=(time.time()-start)*1000)
        try:
            text = llm_response.content.strip()
            if "```" in text:
                text = text.split("```")[1].replace("json","").strip()
            parsed = json.loads(text)
            status = MacroStatus(parsed["status"]); confidence=int(parsed.get("confidence",50)); reasoning=str(parsed.get("reasoning",""))
        except Exception as e:
            logger.error(f"[MACRO GATE] Parse error: {e} | raw: {llm_response.content[:200]}")
            return MacroGateResult(MacroStatus.CAUTION,0,"Unparseable LLM response",indicators=indicators,latency_ms=(time.time()-start)*1000)
        return MacroGateResult(status,confidence,reasoning,indicators=indicators,latency_ms=(time.time()-start)*1000)

    async def _fetch_macro_indicators(self):
        import yfinance as yf
        indicators = MacroIndicators()
        ticker_map = {"DX-Y.NYB":"dxy","^TNX":"ten_year_yield","^N225":"nikkei","^FTSE":"ftse","^VIX":"vix"}
        async def fetch_one(symbol, field_name):
            try:
                hist = await asyncio.wait_for(asyncio.to_thread(lambda s=symbol: yf.Ticker(s).history(period="1d")), timeout=5.0)
                if not hist.empty: setattr(indicators, field_name, float(hist["Close"].iloc[-1]))
            except Exception as e:
                logger.warning(f"[MACRO GATE] Cannot fetch {symbol}: {e}")
        await asyncio.gather(*[fetch_one(s,f) for s,f in ticker_map.items()])
        return indicators

    def _format_indicators(self, ind):
        return (f"DXY: {ind.dxy}\n10Y Yield: {ind.ten_year_yield}%\nNikkei: {ind.nikkei}\n"
                f"FTSE: {ind.ftse}\nVIX: {ind.vix}\nFetched: {time.strftime('%H:%M:%S UTC',time.gmtime(ind.fetched_at))}")

    def _check_circuit_breaker(self):
        if self._consecutive_failures>=CIRCUIT_BREAKER_THRESHOLD:
            self._circuit_open=True
            logger.critical(f"[MACRO GATE] Circuit breaker OPENED after {self._consecutive_failures} failures")
