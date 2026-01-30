import json
import os
from crewai.tools import BaseTool
from typing import Type
from pydantic import BaseModel, Field

class EmergencyInput(BaseModel):
    """Input schema for EmergencyDetector."""
    query: str = Field(..., description="The user query to analyze for emergency content.")

class EmergencyDetector(BaseTool):
    name: str = "Emergency Detector"
    description: str = (
        "Analyzes text for life-threatening emergency keywords. "
        "Returns urgency level and recommended action."
    )
    args_schema: Type[BaseModel] = EmergencyInput

    def _run(self, query: str) -> str:
        # Load emergency keywords
        # In a real app, this would be a more robust model or larger database
        # For now, we'll use a simple keyword list
        emergency_keywords = {
            "chest pain": "CALL 911 IMMEDIATELY",
            "heart attack": "CALL 911 IMMEDIATELY",
            "stopped breathing": "CALL 911 IMMEDIATELY",
            "unconscious": "CALL 911 IMMEDIATELY",
            "severe bleeding": "APPLY PRESSURE AND CALL 911",
            "stroke": "CALL 911 IMMEDIATELY",
            "suicide": "CALL SUICIDE LIFELINE 988",
            "overdose": "CALL 911 OR POISON CONTROL",
        }

        query_lower = query.lower()
        detected_emergencies = []

        for keyword, action in emergency_keywords.items():
            if keyword in query_lower:
                detected_emergencies.append(f"DETECTED: {keyword.upper()} - ACTION: {action}")

        if detected_emergencies:
            return json.dumps({
                "urgency": "EMERGENCY",
                "detected_issues": detected_emergencies,
                "recommendation": "IMMEDIATE MEDICAL ATTENTION REQUIRED"
            })
        
        return json.dumps({
            "urgency": "ROUTINE",
            "detected_issues": [],
            "recommendation": "Proceed with standard triage"
        })
