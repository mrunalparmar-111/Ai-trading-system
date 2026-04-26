"""Entry point — loads .env and runs the pipeline"""
import asyncio, sys, os, logging
sys.path.insert(0, ".")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

from dotenv import load_dotenv
load_dotenv()

from pipeline import TradingPipeline, PipelineConfig

async def run(ticker="NVDA"):
    missing = [k for k in ["ANTHROPIC_API_KEY","OPENAI_API_KEY","GEMINI_API_KEY","KILL_SWITCH_SECRET"] if not os.environ.get(k)]
    if missing:
        print(f"ERROR: Missing env vars: {missing}")
        print("Make sure your .env file is in ~/Desktop/AI/trading-system/.env")
        return

    config = PipelineConfig(
        anthropic_key=os.environ["ANTHROPIC_API_KEY"],
        openai_key=os.environ["OPENAI_API_KEY"],
        gemini_key=os.environ["GEMINI_API_KEY"],
        kill_switch_secret=os.environ["KILL_SWITCH_SECRET"],
        fastapi_health_url=os.environ.get("FASTAPI_URL","http://localhost:8000"),
        notification_webhook=os.environ.get("NOTIFICATION_WEBHOOK",""),
        paper_trade=True,
        max_position_size_usd=1000.0,
    )
    print(f"\nStarting pipeline for {ticker} (paper mode)...")
    pipeline = TradingPipeline(config)
    result = await pipeline.run(ticker=ticker)

    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE")
    print(f"  Last stage:   {result.stage}")
    print(f"  Executed:     {result.executed}")
    print(f"  Abort reason: {result.abort_reason or 'none'}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv)>1 else "NVDA"
    asyncio.run(run(ticker))
