"""FIX L4 + L8 + L11 — Signal Conflict Resolution, Authenticated Kill Switch, Correlation Guard"""
import hashlib, hmac, logging, time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

# ── L4 Signal Conflict Resolution ──
class SignalDirection(Enum):
    BUY="BUY"; SELL="SELL"; HOLD="HOLD"; NO_TRADE="NO_TRADE"

@dataclass
class AgentSignal:
    agent_name: str; direction: SignalDirection; confidence: int
    reasoning: str; model_used: str
    timestamp: float = field(default_factory=time.time); is_risk_agent: bool = False

@dataclass
class ConflictResolutionResult:
    final_direction: SignalDirection; final_confidence: int
    method_used: str; dissenting_agents: list; reasoning: str

def resolve_signal_conflicts(signals):
    if not signals:
        return ConflictResolutionResult(SignalDirection.NO_TRADE,0,"empty_signals",[],"No signals")
    risk_vetoes = [s for s in signals if s.is_risk_agent and s.direction in {SignalDirection.SELL,SignalDirection.NO_TRADE}]
    if risk_vetoes:
        veto = risk_vetoes[0]
        non_vetoing = [s.agent_name for s in signals if s.direction not in {SignalDirection.SELL,SignalDirection.NO_TRADE}]
        logger.warning(f"[CONFLICT] Risk veto by {veto.agent_name}: {veto.direction.value}")
        return ConflictResolutionResult(veto.direction,veto.confidence,"risk_veto",non_vetoing,f"Risk veto: {veto.reasoning}")
    direction_weights = {}
    for sig in signals:
        direction_weights[sig.direction] = direction_weights.get(sig.direction,0) + sig.confidence
    winner = max(direction_weights, key=direction_weights.get)
    total_weight = sum(direction_weights.values())
    sorted_weights = sorted(direction_weights.values(), reverse=True)
    if len(sorted_weights)>=2 and (sorted_weights[0]-sorted_weights[1])<=5:
        logger.warning("[CONFLICT] Tie → NO_TRADE")
        return ConflictResolutionResult(SignalDirection.NO_TRADE,0,"tie_default",[s.agent_name for s in signals],f"Tied: {direction_weights}")
    dissenters = [s.agent_name for s in signals if s.direction!=winner]
    final_confidence = int((direction_weights[winner]/max(total_weight,1))*100)
    return ConflictResolutionResult(winner,final_confidence,"weighted_vote",dissenters,f"Weighted vote: {direction_weights}")

# ── L8 Authenticated Kill Switch ──
class KillSwitchError(Exception): pass

@dataclass
class KillSwitchEvent:
    triggered: bool; trigger_source: str; trigger_value: float
    threshold: float; authenticated: bool; timestamp: float = field(default_factory=time.time)

class AuthenticatedKillSwitch:
    THRESHOLDS = {"max_daily_drawdown_pct":-3.0,"max_consecutive_losses":4,"max_open_loss_pct":-5.0,"max_hourly_loss_pct":-1.5}

    def __init__(self, secret_key):
        self._secret_key = secret_key.encode(); self._is_halted = False; self._halt_event = None

    def check_numeric_thresholds(self, daily_pnl_pct=0.0, consecutive_losses=0, worst_position_pct=0.0, hourly_pnl_pct=0.0):
        checks = [("max_daily_drawdown_pct",daily_pnl_pct,self.THRESHOLDS["max_daily_drawdown_pct"]),
                  ("max_consecutive_losses",consecutive_losses,self.THRESHOLDS["max_consecutive_losses"]),
                  ("max_open_loss_pct",worst_position_pct,self.THRESHOLDS["max_open_loss_pct"]),
                  ("max_hourly_loss_pct",hourly_pnl_pct,self.THRESHOLDS["max_hourly_loss_pct"])]
        for metric_name, current_value, threshold in checks:
            if current_value <= threshold:
                event = KillSwitchEvent(True,metric_name,current_value,threshold,True)
                self._engage(event); return event
        return None

    def manual_trigger(self, auth_token):
        expected = self._generate_token_internal()
        if not hmac.compare_digest(auth_token.strip(), expected):
            logger.error("[KILL SWITCH] Manual trigger REJECTED — invalid token")
            raise KillSwitchError("Invalid authentication token")
        event = KillSwitchEvent(True,"manual_auth",0,0,True)
        self._engage(event); return event

    def generate_token(self): return self._generate_token_internal()

    def _generate_token_internal(self):
        window = str(int(time.time())//60)
        return hmac.new(self._secret_key, window.encode(), hashlib.sha256).hexdigest()

    def _engage(self, event):
        self._is_halted = True; self._halt_event = event
        logger.critical(f"[KILL SWITCH ENGAGED] source={event.trigger_source} value={event.trigger_value}")

    @property
    def is_halted(self): return self._is_halted

    def reset(self, auth_token):
        expected = self._generate_token_internal()
        if not hmac.compare_digest(auth_token.strip(), expected):
            raise KillSwitchError("Invalid token for reset")
        self._is_halted = False; self._halt_event = None
        logger.warning("[KILL SWITCH] Reset by authenticated operator")

# ── L11 Portfolio Correlation Guard ──
@dataclass
class CorrelationCheckResult:
    approved: bool; proposed_ticker: str; correlated_positions: list
    max_correlation_found: float; recommended_size_multiplier: float; reason: str

class PortfolioCorrelationGuard:
    CORRELATION_THRESHOLDS = {"block":0.90,"half_size":0.75,"quarter_size":0.60}

    def __init__(self, price_history_days=30):
        self.price_history_days = price_history_days; self._price_cache = {}

    async def check_new_position(self, proposed_ticker, open_positions, proposed_size_usd=1000.0):
        if not open_positions:
            return CorrelationCheckResult(True,proposed_ticker,[],0.0,1.0,"No existing positions")
        price_data = await self._fetch_price_history([proposed_ticker]+open_positions)
        if proposed_ticker not in price_data:
            return CorrelationCheckResult(True,proposed_ticker,[],0.0,0.5,"Cannot verify — halving size")
        proposed_returns = np.diff(np.log(price_data[proposed_ticker]))
        correlated_positions = []; max_corr = 0.0
        for pos_ticker in open_positions:
            if pos_ticker not in price_data: continue
            pos_returns = np.diff(np.log(price_data[pos_ticker]))
            min_len = min(len(proposed_returns),len(pos_returns))
            if min_len < 5: continue
            corr = float(np.corrcoef(proposed_returns[-min_len:],pos_returns[-min_len:])[0,1])
            if abs(corr) > self.CORRELATION_THRESHOLDS["quarter_size"]:
                correlated_positions.append(pos_ticker); max_corr = max(max_corr, abs(corr))
        if max_corr >= self.CORRELATION_THRESHOLDS["block"]:
            return CorrelationCheckResult(False,proposed_ticker,correlated_positions,max_corr,0.0,f"BLOCKED: {max_corr:.0%} correlation")
        elif max_corr >= self.CORRELATION_THRESHOLDS["half_size"]: multiplier=0.5
        elif max_corr >= self.CORRELATION_THRESHOLDS["quarter_size"]: multiplier=0.25
        else: multiplier=1.0
        reason = f"Approved {multiplier:.0%} size. Max corr: {max_corr:.0%}" if correlated_positions else "Full size. No correlations."
        return CorrelationCheckResult(True,proposed_ticker,correlated_positions,max_corr,multiplier,reason)

    async def _fetch_price_history(self, tickers):
        import asyncio, yfinance as yf
        result = {}
        for ticker in tickers:
            if ticker in self._price_cache: result[ticker]=self._price_cache[ticker]; continue
            try:
                hist = await asyncio.to_thread(lambda t=ticker: yf.Ticker(t).history(period=f"{self.price_history_days}d"))
                if not hist.empty:
                    closes = hist["Close"].tolist(); self._price_cache[ticker]=closes; result[ticker]=closes
            except Exception as e:
                logger.warning(f"[CORRELATION] Cannot fetch {ticker}: {e}")
        return result
