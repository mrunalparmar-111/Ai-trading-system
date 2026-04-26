"""FIX L5 + L6 + L12 — DNA Memory, Regime Detection, Calibrated Confidence"""
import json, logging, time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

class TradeOrigin(Enum):
    BACKTEST="backtest"; LIVE_PAPER="live_paper"; LIVE_REAL="live_real"

class MarketRegime(Enum):
    BULL_LOW_VOL="bull_low_vol"; BULL_HIGH_VOL="bull_high_vol"
    BEAR_LOW_VOL="bear_low_vol"; BEAR_HIGH_VOL="bear_high_vol"
    RANGING="ranging"; UNKNOWN="unknown"

@dataclass
class TradeArchetype:
    archetype_id: str; ticker: str; direction: str; outcome: str; pnl_r: float
    origin: TradeOrigin; regime: MarketRegime
    macro_context: dict = field(default_factory=dict)
    fractal_context: dict = field(default_factory=dict)
    entry_confidence: int = 0; timestamp: float = field(default_factory=time.time)

class DNAMemoryStore:
    def __init__(self, redis_client=None):
        self._redis = redis_client; self._local_store = []

    def store_archetype(self, archetype):
        logger.info(f"[DNA] Storing {archetype.origin.value} archetype {archetype.archetype_id} regime={archetype.regime.value}")
        if self._redis:
            key = f"dna:archetype:{archetype.archetype_id}"
            self._redis.hset(key, mapping={"archetype_id":archetype.archetype_id,"ticker":archetype.ticker,
                "direction":archetype.direction,"outcome":archetype.outcome,"pnl_r":archetype.pnl_r,
                "origin":archetype.origin.value,"regime":archetype.regime.value,
                "entry_confidence":archetype.entry_confidence,"timestamp":archetype.timestamp})
            self._redis.sadd(f"dna:by_regime:{archetype.regime.value}", archetype.archetype_id)
            self._redis.sadd(f"dna:by_origin:{archetype.origin.value}", archetype.archetype_id)
        else:
            self._local_store.append(archetype)

    def query_archetypes(self, current_regime, direction, allow_origins=None, min_trades=5):
        if allow_origins is None:
            allow_origins = [TradeOrigin.LIVE_PAPER, TradeOrigin.LIVE_REAL]
        archetypes = self._load_from_store(current_regime, allow_origins)
        matching = [a for a in archetypes if a.direction==direction]
        if len(matching) < min_trades:
            return {"sufficient_data":False,"sample_size":len(matching),"min_required":min_trades,
                    "message":f"Only {len(matching)} live trades — insufficient","regime_win_rate":None,"confidence_modifier":0}
        wins = [a for a in matching if a.outcome=="WIN"]
        win_rate = len(wins)/len(matching)
        avg_pnl = np.mean([a.pnl_r for a in matching])
        all_live = self._load_from_store(MarketRegime.UNKNOWN, allow_origins)
        all_same = [a for a in all_live if a.direction==direction]
        overall_wr = len([a for a in all_same if a.outcome=="WIN"])/max(len(all_same),1)
        regime_edge = win_rate - overall_wr
        return {"sufficient_data":True,"sample_size":len(matching),"regime":current_regime.value,
                "regime_win_rate":round(win_rate,3),"overall_win_rate":round(overall_wr,3),
                "avg_pnl_r":round(avg_pnl,2),"regime_edge":round(regime_edge,3),
                "confidence_modifier":int(regime_edge*20),"origins_used":[o.value for o in allow_origins]}

    def _load_from_store(self, regime, origins):
        result = []
        for a in self._local_store:
            if a.origin in origins:
                if regime==MarketRegime.UNKNOWN or a.regime==regime:
                    result.append(a)
        return result

class RegimeDetector:
    VIX_HIGH_THRESHOLD = 25.0

    async def detect_current_regime(self):
        import asyncio, yfinance as yf
        try:
            spy_hist = await asyncio.to_thread(lambda: yf.Ticker("SPY").history(period="200d"))
            vix_hist = await asyncio.to_thread(lambda: yf.Ticker("^VIX").history(period="5d"))
            if spy_hist.empty or vix_hist.empty: return MarketRegime.UNKNOWN
            closes = spy_hist["Close"]
            sma50 = closes.tail(50).mean(); sma200 = closes.mean()
            current = closes.iloc[-1]; vix = vix_hist["Close"].iloc[-1]
            is_high_vol = vix > self.VIX_HIGH_THRESHOLD
            is_up = current>sma50>sma200; is_down = current<sma50<sma200
            if is_up and not is_high_vol: regime = MarketRegime.BULL_LOW_VOL
            elif is_up and is_high_vol: regime = MarketRegime.BULL_HIGH_VOL
            elif is_down and not is_high_vol: regime = MarketRegime.BEAR_LOW_VOL
            elif is_down and is_high_vol: regime = MarketRegime.BEAR_HIGH_VOL
            else: regime = MarketRegime.RANGING
            logger.info(f"[REGIME] SPY={current:.2f} SMA50={sma50:.2f} VIX={vix:.1f} → {regime.value}")
            return regime
        except Exception as e:
            logger.error(f"[REGIME] Detection failed: {e}"); return MarketRegime.UNKNOWN

@dataclass
class CalibratedSignal:
    raw_llm_confidence: int; binary_gate_passed: bool; fixed_fraction_multiplier: float
    calibrated_win_rate: Optional[float] = None; kelly_fraction: Optional[float] = None

class ConfidenceCalibrator:
    CONFIDENCE_THRESHOLD = 65; FIXED_FRACTION = 0.5; KELLY_MAX_FRACTION = 0.25
    calibration_curve = {(65,75):0.52,(75,85):0.55,(85,100):0.58}

    def __init__(self, phase=1, live_trade_count=0):
        self.phase=phase; self.live_trade_count=live_trade_count

    def calibrate(self, llm_confidence, dna_modifier=0, data_quality_penalty=0):
        adjusted = max(0,min(100, llm_confidence+dna_modifier-data_quality_penalty))
        if adjusted < self.CONFIDENCE_THRESHOLD:
            return CalibratedSignal(llm_confidence,False,0.0)
        if self.phase==1 or self.live_trade_count<200:
            return CalibratedSignal(llm_confidence,True,self.FIXED_FRACTION)
        win_rate = self._lookup_calibrated_win_rate(adjusted)
        kelly = self._kelly_fraction(win_rate)
        return CalibratedSignal(llm_confidence,True,kelly/self.KELLY_MAX_FRACTION,win_rate,kelly)

    def update_calibration_curve(self, completed_trades):
        if len(completed_trades)<200: return
        buckets = {(65,75):[],(75,85):[],(85,100):[]}
        for trade in completed_trades:
            for (lo,hi),results in buckets.items():
                if lo<=trade["confidence"]<hi: results.append(1 if trade["outcome"]=="WIN" else 0)
        for bucket,results in buckets.items():
            if len(results)>=10: self.calibration_curve[bucket]=sum(results)/len(results)
        self.live_trade_count=len(completed_trades)
        if self.live_trade_count>=200: self.phase=2

    def _lookup_calibrated_win_rate(self, confidence):
        for (lo,hi),wr in self.calibration_curve.items():
            if lo<=confidence<hi: return wr
        return 0.52

    def _kelly_fraction(self, win_rate, win_loss_ratio=2.0):
        p=win_rate; q=1-p; b=win_loss_ratio
        kelly = max(0,(b*p-q)/b)*0.5
        return min(kelly, self.KELLY_MAX_FRACTION)
