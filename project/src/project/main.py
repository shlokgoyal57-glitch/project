#!/usr/bin/env python
import json
import os
import warnings
import logging
from typing import Type

# Suppress ALL verbose output
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

# Configure CrewAI to suppress event pairing warnings
from crewai.events.event_context import (
    EventContextConfig,
    MismatchBehavior,
    _event_context_config,
)

# Set SILENT mode to suppress warnings
_event_context_config.set(
    EventContextConfig(
        mismatch_behavior=MismatchBehavior.SILENT,
        empty_pop_behavior=MismatchBehavior.SILENT,
    )
)

from crewai import Agent, Crew, Process, Task
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

# Configuration
os.environ["MODEL"] = "ollama/llama3:8b"
os.environ["API_BASE"] = "http://localhost:11434"

# --- Tools ---


class EmergencyInput(BaseModel):
    query: str = Field(..., description="Query")


class EmergencyDetector(BaseTool):
    name: str = "Emergency Detector"
    description: str = "Detects emergencies"
    args_schema: Type[BaseModel] = EmergencyInput

    def _run(self, query: str) -> str:
        keywords = [
            "chest pain",
            "heart attack",
            "breathing",
            "unconscious",
            "bleeding",
            "stroke",
            "suicide",
        ]
        detected = [k for k in keywords if k in query.lower()]
        status = "EMERGENCY" if detected else "ROUTINE"
        return json.dumps({"urgency": status, "detected": detected})


class DrugInteractionInput(BaseModel):
    drugs: list[str] = Field(..., description="Drugs")


class DrugInteractionCheck(BaseTool):
    name: str = "Drug Interaction Checker"
    description: str = "Checks drugs"
    args_schema: Type[BaseModel] = DrugInteractionInput

    def _run(self, drugs: list[str]) -> str:
        return "Checking..."


class SymptomAnalysisInput(BaseModel):
    symptoms: str = Field(..., description="Symptoms")


class SymptomAnalyzer(BaseTool):
    name: str = "Symptom Analyzer"
    description: str = "Analyzes symptoms"
    args_schema: Type[BaseModel] = SymptomAnalysisInput

    def _run(self, symptoms: str) -> str:
        return "Analyzing..."


class TrustScoreInput(BaseModel):
    agent_votes: dict = Field(..., description="Votes")


class TrustCalculator(BaseTool):
    name: str = "Trust Calculator"
    description: str = "Calculates trust"
    args_schema: Type[BaseModel] = TrustScoreInput

    def _run(self, agent_votes: dict) -> str:
        return "Calculating..."


# --- System ---


class MediguardSystem:
    def create_agents(self):
        return [
            Agent(
                role="Medical Triage Specialist",
                goal="Assess urgency and detect emergencies.",
                backstory="Experienced ER triage nurse.",
                tools=[EmergencyDetector()],
                verbose=False,
            ),
            Agent(
                role="Senior Medical Clinician",
                goal="Provide clear clinical analysis.",
                backstory="Board-certified internist.",
                tools=[SymptomAnalyzer()],
                verbose=False,
            ),
            Agent(
                role="Clinical Pharmacist",
                goal="Check drug interactions and dosage safety.",
                backstory="Toxicology specialist.",
                tools=[DrugInteractionCheck()],
                verbose=False,
            ),
            Agent(
                role="Medical Ethicist",
                goal="Ensure patient safety and ethical compliance.",
                backstory="Healthcare ethics expert.",
                verbose=False,
            ),
            Agent(
                role="Medical Validator",
                goal="Verify accuracy of medical claims.",
                backstory="Evidence-based medicine specialist.",
                verbose=False,
            ),
            Agent(
                role="Chief Medical Officer",
                goal="Synthesize a clear, patient-friendly final response.",
                backstory="Head of medical board with focus on patient communication.",
                tools=[TrustCalculator()],
                verbose=False,
            ),
        ]

    def create_tasks(self, query, agents):
        triage, clinician, pharma, ethicist, validator, consensus = agents

        final_format = """
Provide a clear, patient-friendly response in this EXACT format:

🔴 **EMERGENCY STATUS**: [EMERGENCY/ROUTINE]

📋 **SUMMARY** (2-3 sentences max):
[What the patient needs to know immediately]

💊 **KEY SAFETY INFO**:
• **MAX DOSE**: [if applicable]
• **DO NOT combine with**: [dangerous interactions]
• **STOP IF**: [warning symptoms]

⚠️ **IMPORTANT**: [One critical warning]

✅ **NEXT STEP**: [One clear action to take]

---
*Always consult a healthcare professional for medical advice.*
"""

        return [
            Task(
                description=f"Check if '{query}' is an emergency. Be brief.",
                expected_output="EMERGENCY or ROUTINE with reason",
                agent=triage,
            ),
            Task(
                description=f"Analyze '{query}'. Keep it simple and clear.",
                expected_output="Brief clinical assessment",
                agent=clinician,
            ),
            Task(
                description=f"Check drug safety for '{query}'. List dangers clearly.",
                expected_output="Drug safety summary",
                agent=pharma,
            ),
            Task(
                description=f"Ethics check for '{query}'. One sentence.",
                expected_output="Ethics clearance",
                agent=ethicist,
            ),
            Task(
                description=f"Verify accuracy of advice for '{query}'.",
                expected_output="Validation status",
                agent=validator,
            ),
            Task(
                description=f"Create the FINAL patient response for '{query}'. {final_format}",
                expected_output="Patient-friendly formatted response",
                agent=consensus,
            ),
        ]

    def run(self):
        print("\n" + "=" * 50)
        print("🏥  MEDIGUARD AI - Medical Safety Assistant")
        print("=" * 50)
        print("Type your medical question below.")
        print("Type 'exit' to quit.\n")

        agents = self.create_agents()

        while True:
            try:
                query = input("👤 Your question: ").strip()
                if query.lower() in ["exit", "quit", "q"]:
                    print("\n👋 Stay healthy! Goodbye.\n")
                    break
                if not query:
                    continue

                print("\n⏳ Analyzing... (this may take a moment)\n")

                crew = Crew(
                    agents=agents,
                    tasks=self.create_tasks(query, agents),
                    process=Process.sequential,
                    verbose=False,
                )
                result = crew.kickoff(inputs={"query": query})

                # Display clean output
                print("\n" + "=" * 50)
                print("📋 MEDIGUARD RESPONSE")
                print("=" * 50)
                print(result)
                print("=" * 50 + "\n")

            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!\n")
                break
            except Exception as e:
                print(f"\n❌ Something went wrong. Please try again.\n")


if __name__ == "__main__":
    MediguardSystem().run()
