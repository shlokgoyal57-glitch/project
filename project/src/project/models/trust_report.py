from pydantic import BaseModel, Field
from typing import List, Optional

class AgentVote(BaseModel):
    agent_name: str
    decision: str = Field(..., description="APPROVED or FLAGGED")
    confidence: float
    reason: str

class SafetyFlags(BaseModel):
    is_emergency: bool = False
    has_drug_interaction: bool = False
    requires_doctor: bool = False

class TrustReport(BaseModel):
    trust_score: float = Field(..., description="0-100 score")
    consensus_level: str = Field(..., description="HIGH, MODERATE, LOW")
    safety_flags: SafetyFlags
    agent_votes: List[AgentVote]
    disclaimer: str
