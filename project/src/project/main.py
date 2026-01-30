#!/usr/bin/env python
import json
import os
import sys
import warnings
from datetime import datetime
from typing import List, Type, Dict, Any

# -------------------------------------------------------------------------
# DEPENDENCIES CHECK
# -------------------------------------------------------------------------
USING_MOCK = False
try:
    from crewai import Agent, Crew, Process, Task
    from crewai.tools import BaseTool
except ImportError:
    print("⚠️  CrewAI not found. Switching to MEDIGUARD SIMULATION MODE.")
    print("    (Running with direct LLM calls via LiteLLM)")
    USING_MOCK = True

try:
    from pydantic import BaseModel, Field
    import litellm
except ImportError:
    print("❌ Critical dependencies missing. Please run:")
    print("pip install litellm pydantic")
    sys.exit(1)

# Suppress warnings
warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")
warnings.filterwarnings("ignore", category=UserWarning)

# -------------------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------------------
os.environ["MODEL"] = "ollama/llama3:8b"
os.environ["API_BASE"] = "http://localhost:11434"

# -------------------------------------------------------------------------
# MOCK IMPLEMENTATION (For Python 3.14 Compatibility)
# -------------------------------------------------------------------------

if USING_MOCK:
    class BaseTool:
        name: str
        description: str
        def _run(self, *args, **kwargs): pass

    class Agent:
        def __init__(self, role, goal, backstory, tools=None, verbose=True, allow_delegation=False):
            self.role = role
            self.goal = goal
            self.backstory = backstory
            self.tools = tools or []
            self.verbose = verbose

    class Task:
        def __init__(self, description, expected_output, agent):
            self.description = description
            self.expected_output = expected_output
            self.agent = agent

    class Process:
        sequential = "sequential"

    class Crew:
        def __init__(self, agents, tasks, process=None, verbose=True):
            self.agents = agents
            self.tasks = tasks
            self.verbose = verbose

        def kickoff(self, inputs=None):
            print("\n🚀 [MOCK] Starting Crew Execution...")
            context = ""
            for task in self.tasks:
                print(f"\n👉 AGENT: {task.agent.role}")
                print(f"   TASK: {task.description[:60]}...")
                
                # Construct prompt for LLM
                prompt = f"""
                You are a {task.agent.role}.
                GOAL: {task.agent.goal}
                BACKSTORY: {task.agent.backstory}
                
                TASK: {task.description}
                EXPECTED OUTPUT: {task.expected_output}
                
                CONTEXT FROM PREVIOUS AGENTS:
                {context}
                
                Provide your analysis now.
                """
                
                try:
                    # Execute tool if relevant (Mock simple tool usage)
                    tool_output = ""
                    if task.agent.tools:
                        tool = task.agent.tools[0]
                        # Super simple mock tool trigger logic
                        if "Emergency" in tool.name:
                            tool_output = tool._run(query=inputs.get('query',''))
                        elif "Drug" in tool.name and "drug" in prompt.lower():
                            tool_output = "No interactions found in basic check." 
                        
                        if tool_output:
                            prompt += f"\nTOOL OUTPUT: {tool_output}\n"

                    # Call LiteLLM
                    response = litellm.completion(
                        model=os.environ["MODEL"],
                        messages=[{"role": "user", "content": prompt}],
                        api_base=os.environ["API_BASE"]
                    )
                    result = response.choices[0].message.content
                    
                    print(f"✅ {task.agent.role} COMPLETED.")
                    context += f"\n--- REPORT FROM {task.agent.role} ---\n{result}\n"
                    
                except Exception as e:
                    print(f"❌ Error calling LLM: {e}")
                    result = f"Error generating response: {e}"
                    context += f"\n--- {task.agent.role} FAILED ---\n"

            return context

# -------------------------------------------------------------------------
# TOOLS
# -------------------------------------------------------------------------

class EmergencyInput(BaseModel):
    query: str = Field(..., description="Query")

class EmergencyDetector(BaseTool):
    name: str = "Emergency Detector"
    description: str = "Detects emergencies"
    args_schema: Type[BaseModel] = EmergencyInput
    
    def _run(self, query: str) -> str:
        emergency_keywords = ["chest pain", "heart attack", "breathing", "unconscious", "bleeding", "stroke", "suicide"]
        detected = [k for k in emergency_keywords if k in query.lower()]
        if detected: return json.dumps({"urgency": "EMERGENCY", "detected": detected})
        return json.dumps({"urgency": "ROUTINE"})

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

# -------------------------------------------------------------------------
# SYSTEM
# -------------------------------------------------------------------------

class MediguardSystem:
    def __init__(self):
        self.year = str(datetime.now().year)

    def create_agents(self):
        self.triage = Agent(
            role="Medical Triage Specialist",
            goal="Assess urgency and detect emergencies.",
            backstory="Experienced triage nurse.",
            tools=[EmergencyDetector()],
            verbose=True
        )

        self.clinician = Agent(
            role="Senior Medical Clinician",
            goal="Provide clinical analysis and differentials.",
            backstory="Board-certified internist.",
            tools=[SymptomAnalyzer()],
            verbose=True
        )

        self.pharmacist = Agent(
            role="Clinical Pharmacist",
            goal="Check for drug interactions.",
            backstory="Toxicology expert.",
            tools=[DrugInteractionCheck()],
            verbose=True
        )

        self.ethicist = Agent(
            role="Medical Ethicist",
            goal="Ensure ethical compliance.",
            backstory="Guardian of patient patient privacy.",
            verbose=True
        )

        self.validator = Agent(
            role="Medical Validator",
            goal="Cross-validate claims.",
            backstory="Fact-checker.",
            verbose=True
        )

        self.consensus = Agent(
            role="Chief Medical Officer",
            goal="Synthesize final trust report.",
            backstory="Head of medical board.",
            tools=[TrustCalculator()],
            verbose=True
        )

        return [self.triage, self.clinician, self.pharmacist, self.ethicist, self.validator, self.consensus]

    def create_tasks(self, query):
        triage_task = Task(description=f"Analyze '{query}'. Check for emergencies.", expected_output="Urgency Assessment", agent=self.triage)
        clinical_task = Task(description=f"Clinical analysis of '{query}'.", expected_output="Clinical Report", agent=self.clinician)
        pharma_task = Task(description=f"Drug check for '{query}'.", expected_output="Drug Safety Report", agent=self.pharmacist)
        ethics_task = Task(description=f"Ethics review of '{query}'.", expected_output="Ethics Statement", agent=self.ethicist)
        val_task = Task(description=f"Validation of claims for '{query}'.", expected_output="Validation Report", agent=self.validator)
        consensus_task = Task(description=f"Final TRUST REPORT and response for '{query}'.", expected_output="Final Response", agent=self.consensus)
        
        return [triage_task, clinical_task, pharma_task, ethics_task, val_task, consensus_task]

    def run(self):
        print("\n" + "="*60)
        print("🏥  MEDIGUARD AI - STANDALONE MODE")
        print("="*60)
        mode = "SIMULATION" if USING_MOCK else "STANDARD"
        print(f"Mode: {mode}")
        print(f"Model: {os.environ['MODEL']}")
        print("Initializing Guardian Council...\n")

        agents = self.create_agents()
        
        while True:
            try:
                user_query = input("\n👤 PATIENT Query (or 'exit'): ")
                if user_query.lower() in ['exit', 'quit', 'q']:
                    print("Goodbye!")
                    break
                
                if not user_query.strip(): continue

                print(f"\n⚙️  Agents Working ({mode})...\n")
                
                tasks = self.create_tasks(user_query)
                
                crew = Crew(
                    agents=agents,
                    tasks=tasks,
                    process=Process.sequential,
                    verbose=True
                )

                inputs = {'query': user_query}
                # Kickoff
                if USING_MOCK:
                    result = crew.kickoff(inputs=inputs)
                else:
                    result = crew.kickoff(inputs=inputs) # Standard CrewAI might take inputs differently depending on version
                
                print("\n" + "-"*60)
                print("📝 FINAL RESPONSE")
                print("-"*60 + "\n")
                print(result)
                print("\n" + "="*60)

            except Exception as e:
                print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    system = MediguardSystem()
    system.run()
