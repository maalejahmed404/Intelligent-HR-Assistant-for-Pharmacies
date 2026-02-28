"""
🏥 PharmAssist RH — Assistant RH Intelligent pour Pharmacies
Interface Streamlit : Chat conversationnel + Dashboard décisionnel
Backend : Pipeline Multi-Agents CrewAI
"""
import streamlit as st
import json, os, datetime
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# --- Page config ---
st.set_page_config(
    page_title="PharmAssist RH — Assistant Intelligent",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Init engines directly (not CrewAI for the UI — CrewAI is used for the orchestration logic) ---
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import TRANSACTIONS_CSV, KNOWLEDGE_DIR, DATA_DIR, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
from tools.forecasting import ForecastingEngine
from tools.scheduling import SchedulingEngine
from tools.compliance import ComplianceEngine
from openai import OpenAI


@st.cache_resource
def init_engines():
    """Initialise les 3 moteurs IA + LLM."""
    fc = ForecastingEngine()
    if os.path.exists(TRANSACTIONS_CSV):
        fc.train_on_history(TRANSACTIONS_CSV)
    sc = SchedulingEngine(os.path.join(DATA_DIR, "employees.json"))
    co = ComplianceEngine(KNOWLEDGE_DIR)
    co.load_knowledge()
    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    return fc, sc, co, client


# --- CSS Premium ---
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
.main-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 1.8rem 2rem; border-radius: 16px; color: white; margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
}
.main-header h1 { margin: 0; font-size: 2rem; font-weight: 700; }
.main-header p { margin: 0.3rem 0 0 0; opacity: 0.9; font-size: 0.95rem; }
.agent-badge {
    display: inline-block; padding: 4px 14px; border-radius: 20px;
    font-size: 0.78rem; font-weight: 600; margin: 2px 3px;
}
.badge-forecast { background: #e3f2fd; color: #1565c0; }
.badge-schedule { background: #e8f5e9; color: #2e7d32; }
.badge-legal    { background: #fff3e0; color: #e65100; }
.badge-manager  { background: #f3e5f5; color: #7b1fa2; }
.metric-box {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    border-radius: 12px; padding: 1rem; text-align: center; margin-bottom: 0.8rem;
}
.stChatMessage { border-radius: 12px !important; }
</style>""", unsafe_allow_html=True)

# --- Header ---
st.markdown("""<div class="main-header">
<h1>🏥 PharmAssist RH</h1>
<p>Assistant RH Intelligent — Architecture Multi-Agents CrewAI (Prédiction · Planification · Conformité)</p>
</div>""", unsafe_allow_html=True)

# --- Init ---
try:
    fc_engine, sc_engine, co_engine, llm_client = init_engines()
    ready = True
except Exception as e:
    st.error(f"Erreur d'initialisation : {e}")
    ready = False

# --- Intent Detection ---
def detect_intent(msg):
    m = msg.lower()
    if any(w in m for w in ["planning", "emploi du temps", "schedule", "semaine", "shift", "organiser"]):
        return "scheduling"
    elif any(w in m for w in ["prévision", "prédiction", "combien de clients", "affluence", "pic", "anticiper", "forecast", "fréquentation"]):
        return "forecasting"
    elif any(w in m for w in ["loi", "légal", "convention", "repos", "heures sup", "congé", "maladie",
                                "période", "férié", "nuit", "conforme", "étudiant", "comptoir", "droit",
                                "obligation", "durée max", "rayonniste"]):
        return "compliance"
    elif any(w in m for w in ["absent", "malade", "remplacer", "indisponible"]):
        return "absence_workflow"
    elif any(w in m for w in ["équipe", "employé", "qui travaille", "staff", "personnel"]):
        return "team_info"
    else:
        return "general"

def detect_absences(msg):
    """Détecte les absences mentionnées dans le message."""
    absences = {}
    m = msg.lower()
    emp_map = {"sophie": "EMP001", "lucas": "EMP002", "nadia": "EMP007",
               "marie": "EMP003", "ahmed": "EMP004", "chloé": "EMP005", "julien": "EMP006"}
    all_days = ["Lundi","Mardi","Mercredi","Jeudi","Vendredi","Samedi"]
    for name, eid in emp_map.items():
        if name in m and any(w in m for w in ["absent","malade","congé","indisponible","pas là"]):
            absences[eid] = all_days
    return absences

def process_query(msg, fc, sc, co, client):
    """Traite une requête via le pipeline agentique."""
    intent = detect_intent(msg)
    agent_results = []
    active_agents = []
    viz_data = {}

    if intent == "forecasting":
        active_agents = ["📈 Prévisionniste"]
        today = datetime.date.today()
        predictions = []
        for i in range(7):
            d = today + datetime.timedelta(days=i)
            if d.weekday() != 6:
                predictions.append(fc.predict_day(d.strftime("%Y-%m-%d")))
        agent_results.append({"type": "forecast", "predictions": predictions, "perf": fc.get_performance()})
        viz_data["predictions"] = predictions

    elif intent in ["scheduling", "absence_workflow"]:
        active_agents = ["📈 Prévisionniste", "📅 Planificateur", "⚖️ Conformité"]
        # 1. Prévision
        today = datetime.date.today()
        predictions = []
        load_class = {}
        for i in range(7):
            d = today + datetime.timedelta(days=i)
            if d.weekday() != 6:
                p = fc.predict_day(d.strftime("%Y-%m-%d"))
                predictions.append(p)
                jours = ['Lundi','Mardi','Mercredi','Jeudi','Vendredi','Samedi','Dimanche']
                jour = jours[d.weekday()]
                total = p['total_clients_prevu']
                load_class[jour] = "fort" if total > 190 else ("faible" if total < 130 else "normal")
        # 2. Planning
        absences = detect_absences(msg)
        result = sc.generate_weekly_schedule(absences=absences, predicted_load=load_class)
        agent_results.append({"type": "schedule", "result": result})
        viz_data["schedule"] = result
        viz_data["predictions"] = predictions
        # 3. Conformité
        if "planning" in result:
            violations = co.check_schedule_compliance(result["planning"], result.get("heures_par_employe", {}))
            agent_results.append({"type": "compliance_check", "violations": violations})

    elif intent == "compliance":
        active_agents = ["⚖️ Conformité"]
        result = co.query(msg, n_results=3)
        agent_results.append({"type": "rag", "result": result})
        viz_data["rag"] = result

    elif intent == "team_info":
        active_agents = ["🧠 Directeur RH"]
        with open(os.path.join(DATA_DIR, "employees.json"), 'r', encoding='utf-8') as f:
            emps = json.load(f)
        agent_results.append({"type": "team", "employees": emps})

    else:
        active_agents = ["🧠 Directeur RH"]

    # --- LLM Synthesis ---
    context = json.dumps(agent_results, ensure_ascii=False, default=str, indent=2)[:3000]
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": """Tu es PharmAssist RH, un assistant RH intelligent spécialisé pour les pharmacies d'officine.
Tu dois :
- Répondre en français, de manière professionnelle et chaleureuse
- Synthétiser les données des agents (prévisions, plannings, articles juridiques) en langage clair
- Donner des recommandations concrètes et actionnables
- Citer les articles de la Convention Collective quand pertinent
- Mentionner les alertes (sous-effectif, heures sup, violations)
- Utiliser des émojis pour structurer la réponse
Tu ne dois JAMAIS inventer des données. Utilise uniquement les informations fournies par les agents."""},
                {"role": "user", "content": f"Question du gérant : {msg}\n\nRapports des agents :\n{context}\n\nSynthétise en une réponse claire."}
            ]
        )
        synthesis = response.choices[0].message.content
    except Exception as e:
        synthesis = f"⚠️ Le LLM n'est pas disponible. Voici les données brutes des agents :\n\n```\n{context[:1500]}\n```"

    return {
        "intent": intent,
        "active_agents": active_agents,
        "synthesis": synthesis,
        "viz_data": viz_data,
    }


# =====================================================================
# SIDEBAR
# =====================================================================
if ready:
    with st.sidebar:
        st.header("📊 Tableau de Bord")
        perf = fc_engine.get_performance()

        col1, col2 = st.columns(2)
        with col1:
            st.metric("🎯 R²", f"{perf['R2']:.3f}" if isinstance(perf['R2'], float) else "N/A")
        with col2:
            st.metric("📉 MAE", f"±{perf['MAE']}")

        st.caption(f"Modèle : ARF (15 arbres) | {perf['n_learned']} échantillons")

        st.divider()
        st.subheader("🎭 Agents CrewAI")
        agents_info = [
            ("📈", "Prévisionniste", "River ARF"),
            ("📅", "Planificateur", "OR-Tools"),
            ("⚖️", "Juriste", "ChromaDB RAG"),
            ("🧠", "Directeur RH", "LLM gpt-5-nano"),
        ]
        for emoji, name, tech in agents_info:
            st.markdown(f"**{emoji} {name}**  \n`{tech}`")

        st.divider()
        st.subheader("👥 Équipe")
        with open(os.path.join(DATA_DIR, "employees.json"), 'r', encoding='utf-8') as f:
            emps = json.load(f)
        for e in emps:
            icon = "👨‍⚕️" if "Pharmacien" in e.get("diplome","") else ("💊" if "Préparateur" in e.get("diplome","") else "📦")
            role_short = e["role"].split("(")[0].strip()
            st.markdown(f"{icon} **{e['nom']}**  \n{role_short}")

# =====================================================================
# MAIN CONTENT
# =====================================================================
if ready:
    col_chat, col_viz = st.columns([1, 1])

    with col_chat:
        st.subheader("💬 Assistant RH")

        if "messages" not in st.session_state:
            st.session_state.messages = [
                {"role": "assistant", "content": """👋 Bonjour ! Je suis **PharmAssist RH**, votre assistant intelligent.

Je peux vous aider avec :

📈 **Prévisions** — *"Combien de clients cette semaine ?"*
📅 **Plannings** — *"Génère le planning de la semaine"*
⚖️ **Conformité** — *"Un étudiant peut-il être seul au comptoir ?"*
👥 **Absences** — *"Marie est malade, refais le planning"*
🏥 **Équipe** — *"Qui fait partie de l'équipe ?"*

Comment puis-je vous aider ?"""}
            ]
        if "viz_data" not in st.session_state:
            st.session_state.viz_data = {}

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Posez votre question RH..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("🤖 Les agents travaillent..."):
                    result = process_query(prompt, fc_engine, sc_engine, co_engine, llm_client)

                    # Agent badges
                    badges_html = " ".join([
                        f'<span class="agent-badge {"badge-forecast" if "Prév" in a else "badge-schedule" if "Plan" in a else "badge-legal" if "Conf" in a else "badge-manager"}">{a}</span>'
                        for a in result.get("active_agents", [])
                    ])
                    if badges_html:
                        st.markdown(badges_html, unsafe_allow_html=True)

                    st.markdown(result["synthesis"])
                    st.session_state.messages.append({"role": "assistant", "content": result["synthesis"]})

                    # Update viz
                    st.session_state.viz_data.update(result.get("viz_data", {}))

    with col_viz:
        st.subheader("📊 Dashboard")
        tab1, tab2, tab3 = st.tabs(["📈 Prévisions", "📅 Planning", "⚖️ Conformité"])

        with tab1:
            if "predictions" in st.session_state.viz_data:
                preds = st.session_state.viz_data["predictions"]
                fig = go.Figure()
                for p in preds:
                    hrs = list(p["predictions_par_heure"].keys())
                    vals = list(p["predictions_par_heure"].values())
                    fig.add_trace(go.Scatter(x=hrs, y=vals, mode='lines+markers',
                                            name=p['date'][:10], line=dict(width=2)))
                fig.update_layout(
                    title="Prévision de Fréquentation (clients/heure)",
                    xaxis_title="Heure", yaxis_title="Clients",
                    height=400, template="plotly_white",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02)
                )
                st.plotly_chart(fig, use_container_width=True)

                recap = [{"Date": p["date"], "Total": p["total_clients_prevu"],
                          "Pic": p["heure_de_pointe"], "Charge": "🔴 Fort" if p["total_clients_prevu"]>190 else ("🟢 Faible" if p["total_clients_prevu"]<130 else "🟡 Normal")}
                         for p in preds]
                st.dataframe(pd.DataFrame(recap), use_container_width=True, hide_index=True)
            else:
                st.info("💡 Demandez : *\"Prévision de clients cette semaine\"*")

        with tab2:
            if "schedule" in st.session_state.viz_data:
                sched = st.session_state.viz_data["schedule"]
                st.markdown(f"**Status :** {sched['status']}")
                if "planning" in sched:
                    rows = []
                    for jour, shifts in sched["planning"].items():
                        for shift, staff in shifts.items():
                            names = ", ".join([s.split(" (")[0] for s in staff])
                            rows.append({"Jour": jour, "Shift": shift, "Effectif": len(staff), "Personnel": names})
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=400)

                    if "heures_par_employe" in sched:
                        fig = px.bar(
                            x=list(sched["heures_par_employe"].keys()),
                            y=list(sched["heures_par_employe"].values()),
                            labels={"x": "Employé", "y": "Heures"},
                            title="Répartition des Heures",
                            color_discrete_sequence=["#667eea"]
                        )
                        fig.add_hline(y=35, line_dash="dash", line_color="red", annotation_text="35h légal")
                        fig.update_layout(template="plotly_white", height=350)
                        st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("💡 Demandez : *\"Génère le planning de la semaine\"*")

        with tab3:
            if "rag" in st.session_state.viz_data:
                rag = st.session_state.viz_data["rag"]
                st.metric("Articles trouvés", rag["nb_articles_trouves"])
                for art in rag.get("articles", []):
                    with st.expander(f"📄 {art['article']} — Pertinence : {art['pertinence']}"):
                        st.markdown(art["contenu"])
            else:
                st.info("💡 Demandez : *\"Un étudiant peut-il être seul au comptoir ?\"*")
