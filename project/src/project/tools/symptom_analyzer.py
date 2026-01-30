import json
from crewai.tools import BaseTool
from typing import Type
from pydantic import BaseModel, Field

class SymptomAnalysisInput(BaseModel):
    """Input schema for SymptomAnalyzer."""
    symptoms: str = Field(..., description="Description of patient symptoms.")

class SymptomAnalyzer(BaseTool):
    name: str = "Symptom Severity Analyzer"
    description: str = (
        "Analyzes symptom descriptions for severity markers. "
        "Helps distinguish between broad symptom categories."
    )
    args_schema: Type[BaseModel] = SymptomAnalysisInput

    def _run(self, symptoms: str) -> str:
        symptoms_lower = symptoms.lower()
        
        red_flags = [
            "crushing pain", "sudden vision loss", "slurred speech", 
            "confusion", "high fever", "stiff neck", "blood in stool"
        ]
        
        found_red_flags = [rf for rf in red_flags if rf in symptoms_lower]
        
        if found_red_flags:
            return json.dumps({
                "severity": "HIGH",
                "red_flags": found_red_flags,
                "advice": "These symptoms require immediate medical evaluation."
            })
            
        return json.dumps({
            "severity": "MODERATE/LOW",
            "red_flags": [],
            "advice": "Symptoms appear manageable but monitor for worsening."
        })
