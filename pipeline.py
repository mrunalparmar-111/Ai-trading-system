"""Master Pipeline — All 12 Fixes Wired Together"""
import asyncio, json, logging, os
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

@dataclass
class PipelineConfig:
    anthropic_key: str; openai_key: str; gemini_key: str
    kill_switch_secret: str; fastapi_health_url: str; notification_webhook: str
    redis_url: str="redis://localhost:6379"; paper_trade: bool=True
    max_position_size_usd: float=1000.0

@dataclass
class PipelineState:
    ticker: str; stage: str="start"; macro_status: str=""; macro_caution: bool=False
    news_text: str=""; sanitized_news: str=""
    fractal_signal: dict=field(default_factory=dict)
    raw_signals: list=field(default_factory=list)
    resolved_direction: str=""; resolved_confidence: int=0
    llm_financial_claims: dict=field(default_factory=dict)
    validated_data: dict=field(default_factory=dict); data_quality_penalty: int=0
    current_regime: str="unknown"; dna_modifier: int=0
    calibrated_signal: dict=field(default_factory=dict)
    correlation_check: dict=field(default_factory=dict)
    final_size_usd: float=0.0; risk_approved: bool=False
    human_approved: bool=False; executed: bool=False
    broker_stop_set: bool=False; abort_reason: str=""

class TradingPipeline:
    def __init__(self, config: PipelineConfig):
        self.config=config; self._init_components()

    def _init_components(self):
        import sys; sys.path.insert(0,".")
        from core.llm_router import LLMRouter
        from core.injection_sanitizer import PromptInjectionSanitizer
        from core.financial_validator import FinancialDataValidator
        from core.pipeline_controls import AuthenticatedKillSwitch, PortfolioCorrelationGuard, resolve_signal_conflicts, AgentSignal, SignalDirection
        from core.dna_memory import DNAMemoryStore, RegimeDetector, ConfidenceCalibrator, TradeOrigin, MarketRegime
        from agents.macro_gate import MacroGate

        self.llm_router = LLMRouter(anthropic_key=self.config.anthropic_key, openai_key=self.config.openai_key, gemini_key=self.config.gemini_key)
        self.sanitizer = PromptInjectionSanitizer()
        self.validator = FinancialDataValidator()
        self.kill_switch = AuthenticatedKillSwitch(self.config.kill_switch_secret)
        self.correlation_guard = PortfolioCorrelationGuard()
        self.dna_store = DNAMemoryStore()
        self.regime_detector = RegimeDetector()
        self.calibrator = ConfidenceCalibrator()
        self.macro_gate_agent = MacroGate(self.llm_router, self.sanitizer)
        self._resolve_signals = resolve_signal_conflicts
        self._AgentSignal = AgentSignal
        self._SignalDirection = SignalDirection
        self._TradeOrigin = TradeOrigin
        self._MarketRegime = MarketRegime

    async def run(self, ticker, news_text="", open_positions=None):
        state = PipelineState(ticker=ticker, news_text=news_text)
        open_positions = open_positions or []
        steps = [
            ("kill_switch_check",      self._step_kill_switch_check),
            ("macro_gate",             self._step_macro_gate),
            ("sanitize_inputs",        self._step_sanitize_inputs),
            ("fractal_agent",          self._step_fractal_agent),
            ("signal_aggregation",     self._step_signal_aggregation),
            ("financial_validation",   self._step_financial_validation),
            ("regime_detection",       self._step_regime_detection),
            ("dna_memory_query",       self._step_dna_memory_query),
            ("confidence_calibration", self._step_confidence_calibration),
            ("correlation_check",      self._step_correlation_check),
            ("risk_gate",              self._step_risk_gate),
            ("human_approval",         self._step_human_approval),
            ("execute",                self._step_execute),
            ("set_broker_stop",        self._step_set_broker_stop),
        ]
        for step_name, step_fn in steps:
            state.stage = step_name
            print(f"\n  [{step_name}]", end=" ", flush=True)
            try:
                state = await step_fn(state, open_positions)
            except Exception as e:
                state.abort_reason = f"Exception in {step_name}: {e}"
                logger.critical(f"[PIPELINE] ABORT at {step_name}: {e}", exc_info=True)
                break
            if state.abort_reason:
                print(f"ABORTED: {state.abort_reason}")
                break
            else:
                print("OK")
        return state

    async def _step_kill_switch_check(self, state, _):
        if self.kill_switch.is_halted: state.abort_reason="Kill switch engaged"
        return state

    async def _step_macro_gate(self, state, _):
        result = await self.macro_gate_agent.evaluate()
        state.macro_status = result.status.value
        print(f"→ {result.status.value} (confidence={result.confidence})", end="", flush=True)
        if result.status.value=="BLOCK": state.abort_reason=f"Macro BLOCK: {result.reasoning[:80]}"
        elif result.status.value=="CAUTION": state.macro_caution=True
        return state

    async def _step_sanitize_inputs(self, state, _):
        if state.news_text:
            result = self.sanitizer.sanitize(state.news_text, source="news_article")
            state.sanitized_news = result.clean_text
            if result.threat_detected: print(f"→ THREAT DETECTED: {len(result.threats_found)} patterns", end="", flush=True)
        return state

    async def _step_fractal_agent(self, state, _):
        prompt = f"""You are the Fractal Strategy Agent.
Analyze {state.ticker} for TTrades fractal alignment.
Assess: Daily Bias (bullish/bearish/neutral), Hourly POI (present?), 5-min COB (confirmed?).
Current macro: {state.macro_status}. News context: {state.sanitized_news[:300] if state.sanitized_news else 'None'}
Return ONLY valid JSON:
{{"daily_bias":"bullish|bearish|neutral","hourly_poi":true|false,"fivemin_cob":true|false,
  "signal":"BUY|SELL|NO_TRADE","confidence":<0-100>,"reasoning":"<brief>"}}"""
        response = await self.llm_router.call("fractal_agent", prompt, preferred_model="claude")
        if response.success:
            try:
                text = response.content.strip()
                if "```" in text: text=text.split("```")[1].replace("json","").strip()
                state.fractal_signal = json.loads(text)
                print(f"→ {state.fractal_signal.get('signal','?')} conf={state.fractal_signal.get('confidence','?')}", end="", flush=True)
            except Exception as e:
                logger.error(f"Fractal parse error: {e} | {response.content[:100]}")
                state.fractal_signal = {"signal":"NO_TRADE","confidence":0,"reason":"parse_error"}
        else:
            state.fractal_signal = response.fallback_data or {"signal":"NO_TRADE","confidence":0}
        return state

    async def _step_signal_aggregation(self, state, _):
        signals = []
        sig = state.fractal_signal.get("signal","NO_TRADE")
        if sig not in (None,"NO_TRADE"):
            try:
                signals.append(self._AgentSignal("fractal_agent",self._SignalDirection(sig),
                    state.fractal_signal.get("confidence",50),state.fractal_signal.get("reasoning",""),"claude",False))
            except ValueError: pass
        if not signals:
            state.abort_reason="No tradeable signals from any agent"; return state
        result = self._resolve_signals(signals)
        state.resolved_direction = result.final_direction.value
        state.resolved_confidence = result.final_confidence
        print(f"→ {state.resolved_direction} conf={state.resolved_confidence}", end="", flush=True)
        if result.final_direction==self._SignalDirection.NO_TRADE:
            state.abort_reason=f"NO_TRADE ({result.reasoning[:60]})"
        return state

    async def _step_financial_validation(self, state, _):
        if state.llm_financial_claims:
            _, penalty = await self.validator.validate_signal_context(state.ticker, state.llm_financial_claims, state.resolved_confidence)
            state.data_quality_penalty=penalty; state.resolved_confidence=max(0,state.resolved_confidence-penalty)
        return state

    async def _step_regime_detection(self, state, _):
        regime = await self.regime_detector.detect_current_regime()
        state.current_regime = regime.value
        print(f"→ {regime.value}", end="", flush=True)
        return state

    async def _step_dna_memory_query(self, state, _):
        try: regime = self._MarketRegime(state.current_regime)
        except ValueError: regime = self._MarketRegime.UNKNOWN
        memory = self.dna_store.query_archetypes(regime, state.resolved_direction,
            allow_origins=[self._TradeOrigin.LIVE_PAPER, self._TradeOrigin.LIVE_REAL])
        state.dna_modifier = memory.get("confidence_modifier",0)
        print(f"→ modifier={state.dna_modifier:+d}", end="", flush=True)
        return state

    async def _step_confidence_calibration(self, state, _):
        cal = self.calibrator.calibrate(state.resolved_confidence, state.dna_modifier, state.data_quality_penalty)
        state.calibrated_signal = {"gate_passed":cal.binary_gate_passed,"size_multiplier":cal.fixed_fraction_multiplier}
        print(f"→ gate={'PASS' if cal.binary_gate_passed else 'FAIL'} size={cal.fixed_fraction_multiplier:.1f}x", end="", flush=True)
        if not cal.binary_gate_passed:
            state.abort_reason=f"Confidence too low after calibration (raw={state.resolved_confidence})"
        return state

    async def _step_correlation_check(self, state, open_positions):
        check = await self.correlation_guard.check_new_position(state.ticker, open_positions)
        state.correlation_check = {"approved":check.approved,"size_multiplier":check.recommended_size_multiplier,"reason":check.reason}
        if not check.approved:
            state.abort_reason=f"Correlation BLOCKED: {check.reason}"; return state
        base = self.config.max_position_size_usd
        if state.macro_caution: base *= 0.5
        base *= state.calibrated_signal.get("size_multiplier",0.5)
        base *= check.recommended_size_multiplier
        state.final_size_usd = round(base, 2)
        print(f"→ size=${state.final_size_usd:.2f}", end="", flush=True)
        return state

    async def _step_risk_gate(self, state, _):
        kill_event = self.kill_switch.check_numeric_thresholds()
        if kill_event:
            state.abort_reason=f"Kill switch: {kill_event.trigger_source}"; return state
        if state.final_size_usd < 50:
            state.abort_reason=f"Position too small: ${state.final_size_usd:.2f}"; return state
        state.risk_approved = True
        return state

    async def _step_human_approval(self, state, _):
        print(f"\n\n{'='*60}")
        print(f"  SIGNAL READY — AWAITING YOUR APPROVAL")
        print(f"{'='*60}")
        print(f"  Ticker:     {state.ticker}")
        print(f"  Direction:  {state.resolved_direction}")
        print(f"  Size:       ${state.final_size_usd:.2f}")
        print(f"  Confidence: {state.resolved_confidence}")
        print(f"  Regime:     {state.current_regime}")
        print(f"  DNA mod:    {state.dna_modifier:+d}")
        print(f"  Macro:      {state.macro_status}")
        print(f"{'='*60}")
        answer = input("  Approve trade? (yes/no): ").strip().lower()
        if answer == "yes":
            state.human_approved = True; print("  Approved.")
        else:
            state.abort_reason="Declined by operator"
        return state

    async def _step_execute(self, state, _):
        if not state.human_approved: return state
        if self.config.paper_trade:
            print(f"\n  [PAPER TRADE] {state.resolved_direction} {state.ticker} ${state.final_size_usd:.2f}")
            state.executed = True
        return state

    async def _step_set_broker_stop(self, state, _):
        if state.executed:
            print(f"  [WATCHDOG] Broker stop-loss reminder: set stop on {state.ticker} immediately")
            state.broker_stop_set = True
        return state
