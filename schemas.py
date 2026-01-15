from pydantic import BaseModel

class ScanRequest(BaseModel):
    text: str

class ScanResponse(BaseModel):
    status: str
    threat_type: str
    confidence: float
    router_decision: str