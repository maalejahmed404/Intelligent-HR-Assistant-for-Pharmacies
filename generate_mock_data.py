"""
Générateur de données synthétiques V2 — Patterns plus marqués
Saisonnalité forte, patterns hebdomadaires nets, profil horaire bimodal clair.
"""
import pandas as pd
import numpy as np
from datetime import datetime

def generate_lgo_raw_transactions(start_date_str, end_date_str, file_name="pharmacy_transactions_raw.csv"):
    print(f"Génération V2 : {start_date_str} → {end_date_str}")
    np.random.seed(42)

    start = datetime.strptime(start_date_str, "%Y-%m-%d")
    end = datetime.strptime(end_date_str, "%Y-%m-%d")
    date_range = pd.date_range(start=start, end=end, freq='D')

    transactions = []
    ticket_id = 100000

    for day in date_range:
        if day.weekday() == 6:
            continue

        month, weekday = day.month, day.weekday()

        # --- Multiplicateurs FORTS pour que le ML puisse les capturer ---
        # Jour de semaine (écart amplifié)
        dow_mult = {0: 1.35, 1: 1.05, 2: 0.90, 3: 1.05, 4: 1.15, 5: 0.70}[weekday]

        # Saison (écarts TRÈS marqués pour le ML)
        if month in [12, 1, 2]:
            season_mult = 1.50  # Hiver
        elif month in [4, 5]:
            season_mult = 1.20  # Printemps allergies
        elif month in [7, 8]:
            season_mult = 0.60  # Été
        elif month in [3, 6]:
            season_mult = 1.0
        elif month in [9, 10]:
            season_mult = 1.05  # Rentrée
        else:
            season_mult = 1.10  # Nov

        # Événements
        event_type = "normal"
        event_mult = 1.0
        if np.random.rand() < 0.04:
            event_mult = np.random.uniform(1.4, 2.0)
            event_type = "epidemie"
        if np.random.rand() < 0.02:
            event_mult = 0.2
            event_type = "ferie"

        # Nombre de clients — noise RÉDUIT (σ=12 au lieu de 25) pour que le ML apprenne mieux
        base = np.random.normal(160, 12)
        daily_clients = int(max(15, base * dow_mult * season_mult * event_mult))

        for _ in range(daily_clients):
            # Profil bimodal PLUS PRONONCÉ
            r = np.random.rand()
            if r < 0.40:  # 40% pic matin
                hour = int(np.clip(np.random.normal(10.3, 0.9), 8, 19))
            elif r < 0.75:  # 35% pic après-midi
                hour = int(np.clip(np.random.normal(17.2, 0.9), 8, 19))
            else:  # 25% reste de la journée
                hour = np.random.choice([8,9,12,13,14,15,19], p=[0.12,0.15,0.08,0.06,0.08,0.18,0.33])

            minute = np.random.randint(0, 60)
            second = np.random.randint(0, 60)
            ts = day.replace(hour=hour, minute=minute, second=second)

            prob_ordo = 0.72 if month in [12,1,2] else (0.62 if month in [4,5] else 0.55)
            if np.random.rand() < prob_ordo:
                type_vente = "Ordonnance"
                nb_articles = int(max(1, np.random.normal(4, 2)))
                montant = round(nb_articles * np.random.uniform(5.0, 25.0), 2)
            else:
                type_vente = "Comptoir/Parapharmacie"
                nb_articles = int(max(1, np.random.normal(2, 1)))
                montant = round(np.random.uniform(3.0, 50.0), 2)

            ticket_id += 1
            transactions.append({
                "ticket_id": f"TX-{ticket_id}",
                "date_transaction": ts.strftime("%Y-%m-%d"),
                "heure_transaction": ts.strftime("%H:%M:%S"),
                "type_vente": type_vente,
                "nb_articles": nb_articles,
                "montant_eur": montant,
                "conseil_pharmacien": np.random.rand() < 0.15,
                "evenement": event_type,
            })

    df = pd.DataFrame(transactions).sort_values(["date_transaction","heure_transaction"]).reset_index(drop=True)
    df.to_csv(file_name, index=False, encoding='utf-8')
    print(f"✅ {len(df)} transactions → {file_name}")
    return df

if __name__ == "__main__":
    import os
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pharmacy_transactions_raw.csv")
    df = generate_lgo_raw_transactions("2023-03-01", "2025-03-01", out)
    print(f"Période : {df['date_transaction'].min()} → {df['date_transaction'].max()}")

    # Stats de vérification
    df['datetime'] = pd.to_datetime(df['date_transaction'] + ' ' + df['heure_transaction'])
    df['month'] = df['datetime'].dt.month
    monthly = df.groupby('month').size()
    print("\nTransactions par mois :")
    for m, v in monthly.items():
        bar = "█" * (v // 400)
        print(f"  Mois {m:2d} : {v:6d} {bar}")
