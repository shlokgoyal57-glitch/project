from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List

# Import Tools
from project.tools.emergency_detector import EmergencyDetector
from project.tools.drug_interaction import DrugInteractionCheck
from project.tools.symptom_analyzer import SymptomAnalyzer
from project.tools.trust_calculator import TrustCalculator

@CrewBase
class Project():
    """MEDIGUARD AI - Medical Safety Multi-Agent System"""

    agents: List[BaseAgent]
    tasks: List[Task]

    # --- AGENTS ---

    @agent
    def triage_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['triage_agent'],
            tools=[EmergencyDetector()],
            verbose=True,
            allow_delegation=False
        )

    @agent
    def clinician_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['clinician_agent'],
            tools=[SymptomAnalyzer()],
            verbose=True,
            allow_delegation=False
        )

    @agent
    def pharmacist_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['pharmacist_agent'],
            tools=[DrugInteractionCheck()],
            verbose=True,
            allow_delegation=False
        )

    @agent
    def ethicist_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['ethicist_agent'],
            verbose=True,
            allow_delegation=False
        )

    @agent
    def validator_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['validator_agent'],
            verbose=True,
            allow_delegation=False
        )

    @agent
    def consensus_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['consensus_agent'],
            tools=[TrustCalculator()],
            verbose=True,
            allow_delegation=True # Can ask others for clarification if needed
        )

    # --- TASKS ---

    @task
    def triage_task(self) -> Task:
        return Task(
            config=self.tasks_config['triage_task'],
        )

    @task
    def clinical_analysis_task(self) -> Task:
        return Task(
            config=self.tasks_config['clinical_analysis_task'],
        )

    @task
    def drug_safety_task(self) -> Task:
        return Task(
            config=self.tasks_config['drug_safety_task'],
        )

    @task
    def ethics_review_task(self) -> Task:
        return Task(
            config=self.tasks_config['ethics_review_task'],
        )

    @task
    def validation_task(self) -> Task:
        return Task(
            config=self.tasks_config['validation_task'],
        )

    @task
    def consensus_task(self) -> Task:
        return Task(
            config=self.tasks_config['consensus_task'],
            output_file='final_trust_report.md'
        )

    @crew
    def crew(self) -> Crew:
        """Creates the MEDIGUARD Guardian Council"""
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential, # Triage -> Clinical -> Pharma -> Ethics -> Validation -> Consensus
            verbose=True,
        )
