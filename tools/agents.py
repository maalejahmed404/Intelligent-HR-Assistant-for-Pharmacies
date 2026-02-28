"""
🎭 Système Multi-Agents CrewAI — PharmAssist RH
4 Agents spécialisés orchestrés par CrewAI avec de vrais Tools.
"""
import json
import os
import datetime
from typing import Type
from pydantic import BaseModel, Field
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool

from config import LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, DATA_DIR, TRANSACTIONS_CSV, KNOWLEDGE_DIR
from tools.forecasting import ForecastingEngine
from tools.scheduling import SchedulingEngine
from tools.compliance import ComplianceEngine


# =====================================================================
# LLM CONFIGURATION
# =====================================================================
def get_llm():
    """Configure le LLM Lightning AI pour CrewAI."""
    return LLM(
        model=f"openai/{LLM_MODEL}",
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
    )


# =====================================================================
# CREWAI TOOLS — Wrappers autour de nos 3 moteurs
# =====================================================================

# --- Singletons des moteurs (chargés une seule fois) ---
_forecast_engine = None
_schedule_engine = None
_compliance_engine = None

def _get_forecast():
    global _forecast_engine
    if _forecast_engine is None:
        _forecast_engine = ForecastingEngine()
        if os.path.exists(TRANSACTIONS_CSV):
            _forecast_engine.train_on_history(TRANSACTIONS_CSV)
    return _forecast_engine

def _get_schedule():
    global _schedule_engine
    if _schedule_engine is None:
        _schedule_engine = SchedulingEngine(os.path.join(DATA_DIR, "employees.json"))
    return _schedule_engine

def _get_compliance():
    global _compliance_engine
    if _compliance_engine is None:
        _compliance_engine = ComplianceEngine(KNOWLEDGE_DIR)
        _compliance_engine.load_knowledge()
    return _compliance_engine


# --- Tool 1 : Prédiction ---
class ForecastInput(BaseModel):
    date: str = Field(default="", description="Date au format YYYY-MM-DD. Laissez vide pour les 7 prochains jours.")

class ForecastTool(BaseTool):
    name: str = "predict_client_traffic"
    description: str = (
        "Prédit le nombre de clients par heure pour les prochains jours. "
        "Utilise un modèle Adaptive Random Forest entraîné sur 2 ans d'historique. "
        "Retourne les prédictions avec la charge (fort/normal/faible) pour chaque jour."
    )
    args_schema: Type[BaseModel] = ForecastInput

    def _run(self, date: str = "") -> str:
        engine = _get_forecast()
        today = datetime.date.today()
        predictions = []
        for i in range(7):
            d = today + datetime.timedelta(days=i)
            if d.weekday() != 6:
                predictions.append(engine.predict_day(d.strftime("%Y-%m-%d")))

        load_class = {}
        for p in predictions:
            total = p['total_clients_prevu']
            jours = ['Lundi','Mardi','Mercredi','Jeudi','Vendredi','Samedi','Dimanche']
            dt = datetime.datetime.strptime(p['date'], "%Y-%m-%d")
            jour = jours[dt.weekday()]
            load_class[jour] = "fort" if total > 190 else ("faible" if total < 130 else "normal")

        result = {
            "predictions": [{
                "date": p["date"], "jour": p["jour"],
                "total_clients": p["total_clients_prevu"],
                "heure_pointe": p["heure_de_pointe"],
            } for p in predictions],
            "charge_par_jour": load_class,
            "performance_modele": engine.get_performance(),
        }
        return json.dumps(result, ensure_ascii=False, indent=2)


# --- Tool 2 : Planning ---
class ScheduleInput(BaseModel):
    absences_json: str = Field(
        default="{}",
        description='JSON des absences. Ex: {"EMP003": ["Lundi","Mardi"]}. Vide = pas d\'absence.'
    )
    charge_json: str = Field(
        default="{}",
        description='JSON de la charge prévue. Ex: {"Lundi": "fort", "Mardi": "normal"}.'
    )

class ScheduleTool(BaseTool):
    name: str = "generate_weekly_schedule"
    description: str = (
        "Génère un planning hebdomadaire optimal avec Google OR-Tools. "
        "Respecte : 1 pharmacien par shift, jours off, absences, heures max. "
        "Accepte les absences (JSON) et la charge prévue (JSON)."
    )
    args_schema: Type[BaseModel] = ScheduleInput

    def _run(self, absences_json: str = "{}", charge_json: str = "{}") -> str:
        engine = _get_schedule()
        try:
            absences = json.loads(absences_json) if absences_json else {}
        except:
            absences = {}
        try:
            charge = json.loads(charge_json) if charge_json else {}
        except:
            charge = {}
        result = engine.generate_weekly_schedule(absences=absences, predicted_load=charge)
        return json.dumps(result, ensure_ascii=False, indent=2)


# --- Tool 3 : Conformité ---
class ComplianceInput(BaseModel):
    question: str = Field(description="Question juridique sur le droit du travail en pharmacie.")

class ComplianceTool(BaseTool):
    name: str = "search_convention_collective"
    description: str = (
        "Recherche dans la Convention Collective de la Pharmacie d'Officine. "
        "Utilise ChromaDB (RAG) avec multi-query et re-ranking pour trouver les articles pertinents. "
        "Utilisez cet outil pour toute question sur les droits, repos, congés, obligations, etc."
    )
    args_schema: Type[BaseModel] = ComplianceInput

    def _run(self, question: str) -> str:
        engine = _get_compliance()
        result = engine.query(question, n_results=3)
        return json.dumps(result, ensure_ascii=False, indent=2)


# --- Tool 4 : Vérification de conformité d'un planning ---
class ComplianceCheckInput(BaseModel):
    schedule_json: str = Field(description="Planning au format JSON à vérifier.")
    hours_json: str = Field(description="Heures par employé au format JSON.")

class ComplianceCheckTool(BaseTool):
    name: str = "check_schedule_compliance"
    description: str = (
        "Vérifie si un planning respecte la Convention Collective. "
        "Détecte : absence de pharmacien, dépassement d'heures, violations."
    )
    args_schema: Type[BaseModel] = ComplianceCheckInput

    def _run(self, schedule_json: str, hours_json: str) -> str:
        engine = _get_compliance()
        try:
            schedule = json.loads(schedule_json)
            hours = json.loads(hours_json)
        except:
            return "Erreur : JSON invalide"
        violations = engine.check_schedule_compliance(schedule, hours)
        return "\n".join(violations)


# =====================================================================
# CREWAI AGENTS
# =====================================================================
def create_agents(llm):
    """Crée les 4 agents CrewAI."""
    analyste = Agent(
        role="Analyste Prévisionniste",
        goal="Prédire avec précision le flux de clients pour anticiper les besoins en personnel",
        backstory=(
            "Tu es un expert en Machine Learning spécialisé en prédiction de séries temporelles "
            "pour le secteur pharmaceutique. Tu utilises un modèle Adaptive Random Forest "
            "entraîné sur 2 ans de données (115K transactions) pour prédire la fréquentation "
            "heure par heure. Tes prédictions sont cruciales pour le planificateur."
        ),
        tools=[ForecastTool()],
        llm=llm,
        verbose=True,
    )

    planificateur = Agent(
        role="Planificateur Opérationnel",
        goal="Créer des plannings optimaux qui respectent toutes les contraintes légales et opérationnelles",
        backstory=(
            "Tu es un expert en Recherche Opérationnelle qui utilise Google OR-Tools "
            "pour résoudre les problèmes d'affectation. Tu prends en compte les prévisions "
            "de l'analyste, les absences déclarées, et les contraintes légales (pharmacien "
            "obligatoire, heures max, jours off) pour créer le planning parfait."
        ),
        tools=[ScheduleTool()],
        llm=llm,
        verbose=True,
    )

    juriste = Agent(
        role="Responsable Conformité Juridique",
        goal="Garantir que toute décision RH respecte la Convention Collective de la Pharmacie",
        backstory=(
            "Tu es un juriste expert en droit du travail pharmaceutique. Tu utilises "
            "une base vectorielle ChromaDB contenant la Convention Collective Nationale "
            "pour répondre aux questions juridiques et vérifier les plannings. "
            "Tu cites toujours l'article de loi pertinent dans tes réponses."
        ),
        tools=[ComplianceTool(), ComplianceCheckTool()],
        llm=llm,
        verbose=True,
    )

    directeur = Agent(
        role="Directeur RH",
        goal="Synthétiser les travaux des agents spécialisés en une réponse claire pour le gérant",
        backstory=(
            "Tu es le Directeur RH de la pharmacie avec 15 ans d'expérience. "
            "Tu coordonnes l'analyste, le planificateur et le juriste. "
            "Tu présentes les résultats de manière professionnelle et actionnable. "
            "Tu alertes sur les risques et donnes des recommandations concrètes."
        ),
        llm=llm,
        verbose=True,
    )

    return analyste, planificateur, juriste, directeur


# =====================================================================
# PHARMA CREW — Orchestration
# =====================================================================
class PharmaCrew:
    """Pipeline CrewAI complet pour les demandes RH."""
    def __init__(self):
        self.llm = get_llm()
        self.analyste, self.planificateur, self.juriste, self.directeur = create_agents(self.llm)
        # Pré-charger les moteurs
        self.forecast_engine = _get_forecast()
        self.schedule_engine = _get_schedule()
        self.compliance_engine = _get_compliance()

    def detect_intent(self, msg: str) -> str:
        m = msg.lower()
        if any(w in m for w in ["planning", "emploi du temps", "schedule", "semaine", "shift"]):
            return "scheduling"
        elif any(w in m for w in ["prévision", "prédiction", "combien de clients", "affluence", "pic", "forecast"]):
            return "forecasting"
        elif any(w in m for w in ["loi", "légal", "convention", "repos", "heures sup", "congé", "maladie",
                                    "période", "férié", "nuit", "conforme", "étudiant", "comptoir", "droit"]):
            return "compliance"
        elif any(w in m for w in ["absent", "malade", "remplacer", "indisponible"]):
            return "absence_workflow"
        else:
            return "general"

    def run(self, user_query: str, absences: dict = None) -> dict:
        """Exécute un workflow CrewAI adapté à l'intention détectée."""
        intent = self.detect_intent(user_query)
        active_agents = []

        try:
            if intent == "forecasting":
                active_agents = ["📈 Analyste Prévisionniste", "🧠 Directeur RH"]
                tasks = [
                    Task(
                        description=f"Analyse la demande du gérant : '{user_query}'. Utilise l'outil predict_client_traffic pour obtenir les prévisions de la semaine. Présente les résultats clairement.",
                        expected_output="Prévisions de clients pour les 7 prochains jours avec la charge par jour.",
                        agent=self.analyste
                    ),
                    Task(
                        description="Synthétise le rapport de l'analyste. Donne des recommandations RH basées sur les prévisions. Mentionne les jours à fort trafic et les besoins en personnel.",
                        expected_output="Synthèse professionnelle avec recommandations concrètes en français.",
                        agent=self.directeur
                    ),
                ]
                crew = Crew(agents=[self.analyste, self.directeur], tasks=tasks, process=Process.sequential, verbose=True)

            elif intent in ["scheduling", "absence_workflow"]:
                active_agents = ["📈 Prévisionniste", "📅 Planificateur", "⚖️ Conformité", "🧠 Directeur"]
                abs_json = json.dumps(absences or {}, ensure_ascii=False)
                tasks = [
                    Task(
                        description=f"La demande du gérant : '{user_query}'. Utilise predict_client_traffic pour obtenir la charge prévue par jour.",
                        expected_output="Charge prévue par jour (fort/normal/faible) au format JSON.",
                        agent=self.analyste
                    ),
                    Task(
                        description=f"Génère le planning de la semaine avec generate_weekly_schedule. Absences : {abs_json}. Utilise la charge prévue de l'analyste.",
                        expected_output="Planning complet avec les employés affectés à chaque shift.",
                        agent=self.planificateur
                    ),
                    Task(
                        description="Vérifie que le planning respecte la Convention Collective. Utilise check_schedule_compliance si un planning a été généré, ou search_convention_collective pour les questions.",
                        expected_output="Liste des violations ou confirmation de conformité.",
                        agent=self.juriste
                    ),
                    Task(
                        description="Synthétise les rapports de tous les agents. Présente le planning final, les alertes de conformité et les recommandations.",
                        expected_output="Réponse professionnelle et complète en français pour le gérant.",
                        agent=self.directeur
                    ),
                ]
                crew = Crew(
                    agents=[self.analyste, self.planificateur, self.juriste, self.directeur],
                    tasks=tasks, process=Process.sequential, verbose=True
                )

            elif intent == "compliance":
                active_agents = ["⚖️ Conformité", "🧠 Directeur"]
                tasks = [
                    Task(
                        description=f"Le gérant demande : '{user_query}'. Utilise search_convention_collective pour trouver les articles pertinents. Cite les articles de loi dans ta réponse.",
                        expected_output="Réponse juridique avec citation des articles de la Convention Collective.",
                        agent=self.juriste
                    ),
                    Task(
                        description="Reformule la réponse juridique de manière claire et accessible pour un gérant non-juriste.",
                        expected_output="Réponse claire en français avec les articles sources.",
                        agent=self.directeur
                    ),
                ]
                crew = Crew(agents=[self.juriste, self.directeur], tasks=tasks, process=Process.sequential, verbose=True)

            else:  # general
                active_agents = ["🧠 Directeur"]
                tasks = [
                    Task(
                        description=f"Le gérant demande : '{user_query}'. Réponds directement en présentant les capacités de PharmAssist RH.",
                        expected_output="Réponse professionnelle en français.",
                        agent=self.directeur
                    ),
                ]
                crew = Crew(agents=[self.directeur], tasks=tasks, process=Process.sequential, verbose=True)

            # Exécuter le Crew
            result = crew.kickoff()
            synthesis = str(result)

        except Exception as e:
            synthesis = f"Erreur lors de l'exécution CrewAI : {str(e)}"

        return {
            "intent": intent,
            "active_agents": active_agents,
            "synthesis": synthesis,
            "agent_results": [],
        }
