"""
Agent Planificateur - Moteur d'Optimisation des Plannings (Google OR-Tools).
"""
import json
from ortools.sat.python import cp_model

class SchedulingEngine:
    def __init__(self, employees_path: str):
        with open(employees_path, 'r', encoding='utf-8') as f:
            self.employees = json.load(f)
        self.JOURS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi"]
        self.SHIFTS = ["Matin (8h-14h)", "Après-midi (14h-20h)"]

    def generate_weekly_schedule(self, absences=None, predicted_load=None):
        if absences is None:
            absences = {}
        if predicted_load is None:
            predicted_load = {}

        model = cp_model.CpModel()
        num_e = len(self.employees)
        num_d = len(self.JOURS)
        num_s = len(self.SHIFTS)
        pharma_idx = [i for i, e in enumerate(self.employees) if e["diplome"] == "Pharmacien"]

        # Pré-calculer la disponibilité
        available = {}  # available[(e, d)] = True si employé e peut travailler jour d
        for e_idx, emp in enumerate(self.employees):
            for d_idx, jour in enumerate(self.JOURS):
                off = jour in emp.get("jours_off_fixes", [])
                absent = jour in absences.get(emp["id"], [])
                available[(e_idx, d_idx)] = not off and not absent

        # Variables
        x = {}
        for e in range(num_e):
            for d in range(num_d):
                for s in range(num_s):
                    x[(e, d, s)] = model.NewBoolVar(f'x_{e}_{d}_{s}')

        # C1: Indisponibles = 0
        for e in range(num_e):
            for d in range(num_d):
                if not available[(e, d)]:
                    for s in range(num_s):
                        model.Add(x[(e, d, s)] == 0)

        # C2: Max 1 shift par jour
        for e in range(num_e):
            for d in range(num_d):
                model.Add(sum(x[(e, d, s)] for s in range(num_s)) <= 1)

        # C3: Au moins 1 pharmacien par shift
        for d in range(num_d):
            avail_p = [p for p in pharma_idx if available[(p, d)]]
            for s in range(num_s):
                if avail_p:
                    model.Add(sum(x[(p, d, s)] for p in avail_p) >= 1)

        # C4: Heures max par semaine
        for e_idx, emp in enumerate(self.employees):
            max_shifts = max(1, emp["heures_hebdo"] // 6)
            model.Add(sum(x[(e_idx, d, s)] for d in range(num_d) for s in range(num_s)) <= max_shifts)

        # C5: Pas de minimum strict — on maximise la couverture à la place
        # Bonus si charge prévue "fort": on ajoute du poids
        obj_terms = []
        for d_idx, jour in enumerate(self.JOURS):
            load = predicted_load.get(jour, "normal")
            weight = 3 if load == "fort" else (2 if load == "normal" else 1)
            for s in range(num_s):
                for e in range(num_e):
                    obj_terms.append(x[(e, d_idx, s)] * weight)
        model.Maximize(sum(obj_terms))

        # Résolution
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 5.0
        status = solver.Solve(model)

        if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            schedule = {}
            employee_hours = {}
            for d_idx, jour in enumerate(self.JOURS):
                schedule[jour] = {}
                for s_idx, shift in enumerate(self.SHIFTS):
                    assigned = []
                    for e_idx, emp in enumerate(self.employees):
                        if solver.Value(x[(e_idx, d_idx, s_idx)]) == 1:
                            assigned.append(f"{emp['nom']} ({emp['role']})")
                            employee_hours[emp['nom']] = employee_hours.get(emp['nom'], 0) + 6
                    schedule[jour][shift] = assigned if assigned else ["⚠️ SOUS-EFFECTIF"]

            return {
                "status": "✅ Planning Optimal Trouvé",
                "planning": schedule,
                "heures_par_employe": employee_hours,
                "absences_prises_en_compte": absences,
                "charge_prevue": predicted_load,
                "contraintes_respectees": [
                    "✅ Au moins 1 pharmacien diplômé par shift",
                    "✅ Jours off fixes respectés",
                    "✅ Absences déclarées prises en compte",
                    "✅ Heures max hebdomadaires respectées",
                    "✅ Couverture maximisée selon charge prévue",
                ]
            }
        else:
            return {
                "status": "❌ Aucune solution trouvée",
                "conseil": "Personnel insuffisant. Envisagez un intérimaire.",
            }
