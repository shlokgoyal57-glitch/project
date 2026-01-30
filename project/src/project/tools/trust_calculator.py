import json
from crewai.tools import BaseTool
from typing import Type
from pydantic import BaseModel, Field

class TrustScoreInput(BaseModel):
    """Input schema for TrustCalculator."""
    agent_votes: dict = Field(..., description="Dictionary of agent confidence scores (0-100).")

class TrustCalculator(BaseTool):
    name: str = "Trust Score Calculator"
    description: str = (
        "Calculates the final trust score based on agent consensus. "
        "Returns a weighted score and confidence level."
    )
    args_schema: Type[BaseModel] = TrustScoreInput

    def _run(self, agent_votes: dict) -> str:
        if not agent_votes:
            return json.dumps({"score": 0, "level": "UNKNOWN"})

        # Simple average for now, could be weighted
        scores = [float(v) for v in agent_votes.values()]
        avg_score = sum(scores) / len(scores)
        
        level = "LOW"
        if avg_score >= 90:
            level = "HIGH"
        elif avg_score >= 70:
            level = "MODERATE"
            
        return json.dumps({
            "score": round(avg_score, 1),
            "level": level,
            "counts": len(scores)
        })
