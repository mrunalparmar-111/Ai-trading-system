"""FIX L3 — Financial Data Validator"""
import logging, time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

TOLERANCE_PCT = {"price":0.02,"pe_ratio":0.20,"eps":0.15,"market_cap":0.05,"volume":0.30,"52_week_high":0.05,"52_week_low":0.05}
CONFIDENCE_PENALTY_UNVERIFIED = 30
CONFIDENCE_PENALTY_WRONG = 50

@dataclass
class ValidationResult:
    ticker: str; validated_data: dict; original_llm_data: dict
    confidence_penalty: int; errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list); unverified_fields: list = field(default_factory=list)
    wrong_fields: list = field(default_factory=list)
    @property
    def has_errors(self): return len(self.errors)>0 or len(self.wrong_fields)>0
    @property
    def is_safe_to_use(self): return self.confidence_penalty < 50

class FinancialDataValidator:
    def __init__(self):
        self._cache = {}; self._cache_timestamps = {}; self._cache_ttl = 300

    async def validate_llm_output(self, ticker, llm_data, strict=False):
        real_data = await self._fetch_real_data(ticker)
        validated_data = {}; errors = []; warnings = []; unverified = []; wrong = []; total_penalty = 0
        for field_name, llm_value in llm_data.items():
            if not isinstance(llm_value, (int, float)):
                validated_data[field_name] = llm_value; continue
            real_value = real_data.get(field_name)
            if real_value is None:
                unverified.append(field_name); total_penalty += CONFIDENCE_PENALTY_UNVERIFIED
                warnings.append(f"{field_name}: LLM={llm_value}, cannot verify")
                validated_data[field_name] = llm_value
            else:
                tolerance = TOLERANCE_PCT.get(field_name, 0.15)
                pct_diff = abs(llm_value-real_value)/abs(real_value) if real_value!=0 else (0 if llm_value==0 else 1.0)
                if pct_diff > tolerance:
                    wrong.append(field_name); total_penalty += CONFIDENCE_PENALTY_WRONG
                    errors.append(f"{field_name}: LLM={llm_value}, real={real_value:.2f}, diff={pct_diff*100:.1f}%")
                    validated_data[field_name] = real_value
                    logger.error(f"[VALIDATOR] {ticker}.{field_name} WRONG — replacing with real value {real_value:.2f}")
                else:
                    validated_data[field_name] = real_value
        return ValidationResult(ticker, validated_data, llm_data, min(total_penalty,100), errors, warnings, unverified, wrong)

    async def validate_signal_context(self, ticker, llm_claims, signal_confidence):
        result = await self.validate_llm_output(ticker, llm_claims)
        adjusted = max(0, signal_confidence - result.confidence_penalty)
        if result.has_errors:
            logger.warning(f"[VALIDATOR] {ticker} confidence {signal_confidence}→{adjusted} (penalty={result.confidence_penalty})")
        return result.validated_data, adjusted

    async def _fetch_real_data(self, ticker):
        import asyncio
        now = time.time()
        if ticker in self._cache and now-self._cache_timestamps.get(ticker,0) < self._cache_ttl:
            return self._cache[ticker]
        try:
            import yfinance as yf
            info = await asyncio.to_thread(lambda: yf.Ticker(ticker).info)
            real_data = {k:v for k,v in {
                "price": info.get("regularMarketPrice") or info.get("currentPrice"),
                "pe_ratio": info.get("trailingPE"), "eps": info.get("trailingEps"),
                "market_cap": info.get("marketCap"), "volume": info.get("regularMarketVolume"),
                "52_week_high": info.get("fiftyTwoWeekHigh"), "52_week_low": info.get("fiftyTwoWeekLow"),
            }.items() if v is not None}
            self._cache[ticker] = real_data; self._cache_timestamps[ticker] = now
            return real_data
        except Exception as e:
            logger.error(f"[VALIDATOR] Could not fetch {ticker}: {e}"); return {}
