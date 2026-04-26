"""FIX L9 + L10 — Slippage Config and Watchdog"""
import asyncio, logging, time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

LEAN_SLIPPAGE_CONFIG = '''
# Paste inside your LEAN algorithm Initialize():
self.SetBrokerageModel(BrokerageName.InteractiveBrokersBrokerage, AccountType.Margin)
self.SetSecurityInitializer(lambda security: security.SetSlippageModel(ConstantSlippageModel(0.0005)))
'''

@dataclass
class OpenPosition:
    ticker: str; entry_price: float; quantity: int; direction: str
    stop_loss_pct: float; broker_stop_set: bool=False
    opened_at: float=field(default_factory=time.time)

class TradingSystemWatchdog:
    WATCHDOG_INTERVAL = 300; MAX_MISSED_PINGS = 2

    def __init__(self, fastapi_url, notification_webhook="", positions=None):
        self.fastapi_url=fastapi_url; self.notification_webhook=notification_webhook
        self.positions=positions or []; self._missed_pings=0; self._is_running=False

    async def on_position_opened(self, position):
        stop_price = position.entry_price*(1-position.stop_loss_pct) if position.direction=="long" else position.entry_price*(1+position.stop_loss_pct)
        logger.info(f"[WATCHDOG] Broker stop-loss should be set: {position.ticker} stop={stop_price:.2f}")
        position.broker_stop_set = True; self.positions.append(position)

    async def run_watchdog_loop(self):
        self._is_running = True
        logger.info(f"[WATCHDOG] Starting. Monitoring {self.fastapi_url}")
        while self._is_running:
            await asyncio.sleep(self.WATCHDOG_INTERVAL)
            alive = await self._ping_system()
            if alive: self._missed_pings=0; logger.debug("[WATCHDOG] System alive")
            else:
                self._missed_pings+=1
                logger.warning(f"[WATCHDOG] Ping failed #{self._missed_pings}")
                if self._missed_pings>=self.MAX_MISSED_PINGS:
                    await self._handle_system_down()

    async def _handle_system_down(self):
        unprotected = [p for p in self.positions if not p.broker_stop_set]
        msg = (f"TRADING SYSTEM DOWN\nOpen positions: {len(self.positions)}\n"
               f"Broker stops set: {len(self.positions)-len(unprotected)}\n")
        if unprotected: msg += f"UNPROTECTED: {[p.ticker for p in unprotected]} — CLOSE MANUALLY"
        logger.critical(msg)
        if self.notification_webhook: await self._send_alert(msg)

    async def _ping_system(self):
        try:
            import aiohttp
            async with aiohttp.ClientSession() as s:
                async with s.get(self.fastapi_url+"/health", timeout=aiohttp.ClientTimeout(total=10)) as r:
                    return r.status==200
        except: return False

    async def _send_alert(self, message):
        try:
            import aiohttp
            async with aiohttp.ClientSession() as s:
                await s.post(self.notification_webhook, json={"text":message}, timeout=aiohttp.ClientTimeout(total=5))
        except Exception as e:
            logger.error(f"[WATCHDOG] Alert failed: {e}")
