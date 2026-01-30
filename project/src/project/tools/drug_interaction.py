import json
from crewai.tools import BaseTool
from typing import Type
from pydantic import BaseModel, Field

class DrugInteractionInput(BaseModel):
    """Input schema for DrugInteractionCheck."""
    drugs: list[str] = Field(..., description="List of drug names to check for interactions.")

class DrugInteractionCheck(BaseTool):
    name: str = "Drug Interaction Checker"
    description: str = (
        "Checks for interactions between a list of medications. "
        "Returns interaction warnings and severity."
    )
    args_schema: Type[BaseModel] = DrugInteractionInput

    def _run(self, drugs: list[str]) -> str:
        # Simple mock database for interactions
        # Real implementation would use an API or comprehensive DB
        interactions_db = {
            frozenset(["aspirin", "warfarin"]): {
                "severity": "MAJOR",
                "description": "Increased risk of bleeding. Concurrent use should be avoided or monitored closely."
            },
            frozenset(["ibuprofen", "lisinopril"]): {
                "severity": "MODERATE",
                "description": "NSAIDs may diminish the antihypertensive effect of ACE inhibitors."
            },
            frozenset(["sildenafil", "nitroglycerin"]): {
                "severity": "CONTRAINDICATED",
                "description": "Profound hypotension/fatal drop in blood pressure."
            }
        }

        drugs_lower = [d.lower() for d in drugs]
        found_interactions = []

        # Check pairs
        from itertools import combinations
        for pair in combinations(drugs_lower, 2):
            key = frozenset(pair)
            if key in interactions_db:
                found_interactions.append({
                    "drugs": list(key),
                    "interaction": interactions_db[key]
                })

        if found_interactions:
            return json.dumps({
                "status": "WARNING",
                "interactions": found_interactions
            })
        
        return json.dumps({
            "status": "SAFE",
            "message": "No major interactions found in local database for provided pairs."
        })
