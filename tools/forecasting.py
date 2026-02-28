"""
Agent Prévisionniste — Moteur de Prédiction Continue (River Online ML)
Features: Lag features, rolling stats, encodage cyclique, interactions.
Modèle: AdaptiveRandomForest avec features temporelles avancées.
"""
import pandas as pd
import numpy as np
from collections import defaultdict, deque
from river import forest, metrics, dummy, stats

class ForecastingEngine:
    """
    Online ML avec feature engineering de niveau production.
    Maintient un buffer glissant pour calculer des lags et des rolling stats.
    """
    def __init__(self):
        self.model = forest.ARFRegressor(n_models=15, seed=42)
        self.baseline = dummy.StatisticRegressor(statistic=stats.Mean())

        # Métriques — modèle vs baseline
        self.mae = metrics.MAE()
        self.rmse = metrics.RMSE()
        self.r2 = metrics.R2()
        self.base_mae = metrics.MAE()
        self.base_rmse = metrics.RMSE()
        self.base_r2 = metrics.R2()

        # Buffers pour lag features — clé: (hour, day_of_week)
        self.hourly_history = defaultdict(lambda: deque(maxlen=8))  # 8 semaines
        # Buffer global pour rolling stats
        self.recent_daily_totals = deque(maxlen=30)  # 30 derniers jours
        self.last_day_total = 0
        self.current_day = None
        self.current_day_count = 0
        self.n_learned = 0
        self.warmup = 500  # Échantillons avant de commencer à évaluer

    def _get_features(self, hour, dow, month, y_lag_key=None):
        """Feature engineering avancé."""
        # --- Temporel cyclique ---
        h_sin = np.sin(2 * np.pi * hour / 24)
        h_cos = np.cos(2 * np.pi * hour / 24)
        m_sin = np.sin(2 * np.pi * month / 12)
        m_cos = np.cos(2 * np.pi * month / 12)
        d_sin = np.sin(2 * np.pi * dow / 7)
        d_cos = np.cos(2 * np.pi * dow / 7)

        # --- Lag features ---
        history = self.hourly_history.get((hour, dow), deque())
        lag_1w = float(history[-1]) if len(history) >= 1 else 0.0
        lag_2w = float(history[-2]) if len(history) >= 2 else 0.0
        lag_3w = float(history[-3]) if len(history) >= 3 else 0.0
        lag_4w = float(history[-4]) if len(history) >= 4 else 0.0
        lag_mean = float(np.mean(list(history))) if len(history) > 0 else 0.0
        lag_std = float(np.std(list(history))) if len(history) > 1 else 0.0

        # --- Rolling daily stats ---
        daily_list = list(self.recent_daily_totals)
        daily_mean_7 = float(np.mean(daily_list[-7:])) if len(daily_list) >= 7 else 0.0
        daily_mean_30 = float(np.mean(daily_list)) if len(daily_list) > 0 else 0.0

        # --- Indicateurs métier ---
        features = {
            'hour': float(hour),
            'h_sin': float(h_sin), 'h_cos': float(h_cos),
            'dow': float(dow),
            'd_sin': float(d_sin), 'd_cos': float(d_cos),
            'month': float(month),
            'm_sin': float(m_sin), 'm_cos': float(m_cos),
            # Binaires métier
            'is_monday': 1.0 if dow == 0 else 0.0,
            'is_friday': 1.0 if dow == 4 else 0.0,
            'is_saturday': 1.0 if dow == 5 else 0.0,
            'is_winter': 1.0 if month in [12, 1, 2] else 0.0,
            'is_spring': 1.0 if month in [3, 4, 5] else 0.0,
            'is_summer': 1.0 if month in [7, 8] else 0.0,
            'is_peak_am': 1.0 if hour in [10, 11] else 0.0,
            'is_peak_pm': 1.0 if hour in [17, 18] else 0.0,
            'is_lunch': 1.0 if hour in [12, 13] else 0.0,
            'is_early': 1.0 if hour in [8, 9] else 0.0,
            # Lag features (clé du R²)
            'lag_1w': lag_1w,
            'lag_2w': lag_2w,
            'lag_3w': lag_3w,
            'lag_4w': lag_4w,
            'lag_mean': lag_mean,
            'lag_std': lag_std,
            # Contexte daily
            'daily_mean_7': daily_mean_7,
            'daily_mean_30': daily_mean_30,
            'last_day_total': float(self.last_day_total),
            # Interactions
            'hour_x_winter': float(hour) * (1.0 if month in [12, 1, 2] else 0.0),
            'hour_x_summer': float(hour) * (1.0 if month in [7, 8] else 0.0),
            'dow_x_month': float(dow * month),
        }
        return features

    def train_on_history(self, csv_path: str):
        """Entraîne en mode prequential (test-then-train) sur l'historique."""
        df = pd.read_csv(csv_path)
        df['datetime'] = pd.to_datetime(df['date_transaction'] + ' ' + df['heure_transaction'])
        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['month'] = df['datetime'].dt.month

        hourly = df.groupby(
            [df['date_transaction'], df['hour'], df['day_of_week'], df['month']]
        ).size().reset_index(name='nb_clients')
        hourly = hourly.sort_values(['date_transaction', 'hour']).reset_index(drop=True)

        for _, row in hourly.iterrows():
            date_str = row['date_transaction']
            h, dow, m = int(row['hour']), int(row['day_of_week']), int(row['month'])
            y = float(row['nb_clients'])

            # Track daily totals
            if date_str != self.current_day:
                if self.current_day is not None:
                    self.recent_daily_totals.append(self.current_day_count)
                    self.last_day_total = self.current_day_count
                self.current_day = date_str
                self.current_day_count = 0
            self.current_day_count += y

            x = self._get_features(h, dow, m)

            # Prédiction AVANT apprentissage (prequential)
            y_pred = self.model.predict_one(x)
            y_base = self.baseline.predict_one(x)

            if self.n_learned > self.warmup and y_pred is not None:
                self.mae.update(y, y_pred)
                self.rmse.update(y, y_pred)
                self.r2.update(y, y_pred)
                self.base_mae.update(y, y_base)
                self.base_rmse.update(y, y_base)
                self.base_r2.update(y, y_base)

            # Apprendre
            self.model.learn_one(x, y)
            self.baseline.learn_one(x, y)
            self.n_learned += 1

            # Mettre à jour le buffer de lags
            self.hourly_history[(h, dow)].append(y)

        # Flush dernier jour
        if self.current_day_count > 0:
            self.recent_daily_totals.append(self.current_day_count)

        return {
            "n_learned": self.n_learned,
            "model_mae": round(self.mae.get(), 2),
            "model_rmse": round(self.rmse.get(), 2),
            "model_r2": round(self.r2.get(), 4),
            "baseline_mae": round(self.base_mae.get(), 2),
            "baseline_r2": round(self.base_r2.get(), 4),
        }

    def predict_day(self, date_str: str):
        """Prédit le flux de clients heure par heure."""
        t = pd.to_datetime(date_str)
        preds = {}
        for hour in range(8, 20):
            x = self._get_features(hour, t.dayofweek, t.month)
            p = self.model.predict_one(x)
            preds[f"{hour:02d}:00"] = max(0, round(p)) if p else 0
        total = sum(preds.values())
        peak = max(preds, key=preds.get) if preds else "N/A"
        return {
            "date": date_str, "jour": t.strftime("%A"),
            "predictions_par_heure": preds,
            "total_clients_prevu": total,
            "heure_de_pointe": peak,
            "clients_pointe": preds.get(peak, 0),
        }

    def get_performance(self):
        return {
            "modele": "AdaptiveRandomForest (15 arbres, lag features)",
            "n_learned": self.n_learned,
            "MAE": round(self.mae.get(), 2),
            "RMSE": round(self.rmse.get(), 2),
            "R2": round(self.r2.get(), 4),
            "baseline_MAE": round(self.base_mae.get(), 2),
            "baseline_R2": round(self.base_r2.get(), 4),
            "improvement_over_baseline": f"{(1 - self.mae.get()/self.base_mae.get())*100:.1f}%"
        }
