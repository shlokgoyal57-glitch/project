from pydantic import BaseModel
from typing import List, Optional

class MedicalQuery(BaseModel):
    raw_query: str
    timestamp: str

class TriageAssessment(BaseModel):
    urgency_level: str
    primary_complaint: str
    is_emergency: bool
    recommended_action: str

class ClinicalAnalysis(BaseModel):
    considerations: List[str]
    red_flags: List[str]
    medical_context: str

class ValidationReport(BaseModel):
    confidence_score: float
    verified_claims: List[str]
    hallucinations_detected: List[str]
    concerns: List[str]
