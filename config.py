"""
Configuration centrale — charge les variables depuis .env
"""
import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM ---
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://lightning.ai/api/v1/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-5-nano")

# --- Chemins ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge")
TRANSACTIONS_CSV = os.path.join(BASE_DIR, "pharmacy_transactions_raw.csv")

# --- Pharmacie ---
PHARMACY_CONFIG = {
    "nom": "Pharmacie du Centre",
    "horaires_ouverture": "08:00",
    "horaires_fermeture": "20:00",
    "jours_ouverture": ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi"],
    "nb_pharmaciens_minimum": 1,
}
