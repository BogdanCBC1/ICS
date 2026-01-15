import uvicorn
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

from schemas import ScanRequest, ScanResponse
import engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        engine.load_models()
    except Exception as e:
        print(f"Startup Error: {e}")
        raise e
    yield
    # Clean up when server stops
    engine.cleanup_models()


app = FastAPI(title="CyberSec Intelligent Agent", lifespan=lifespan)


@app.get("/")
def health_check():
    return {"status": "running"}


@app.post("/scan", response_model=ScanResponse)
def scan_endpoint(request: ScanRequest):
    try:
        result = engine.process_scan(request.text)

        return ScanResponse(
            status=result["status"],
            threat_type=result["threat_type"],
            confidence=round(result["confidence"], 4),
            router_decision=result["router_decision"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)