"""Flight delay prediction with logistic regression from scratch.

Synthetic flights: delay probability rises with evening departure, bad
weather, airport congestion and tight turnaround. The model learns those
effects and outputs a probability, not just a yes/no label.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

FEATURES = ["departure_hour", "distance_km", "weather_severity",
            "congestion", "turnaround_min"]


@dataclass
class Flight:
    flight_id: str
    departure_hour: float   # 0-23
    distance_km: float
    weather_severity: float  # 0 calm .. 1 storm
    congestion: float        # 0 quiet .. 1 very busy airport
    turnaround_min: float    # scheduled ground time before departure
    delayed: int = 0         # 1 if delayed 30+ minutes

    def feature_vector(self) -> list[float]:
        # Evening effect is non-linear, so add it as an engineered feature.
        evening = 1.0 if self.departure_hour >= 17 else 0.0
        return [self.departure_hour / 24, self.distance_km / 5000,
                self.weather_severity, self.congestion,
                self.turnaround_min / 180, evening]


def generate_flights(n: int = 1200, seed: int = 42) -> list[Flight]:
    rng = random.Random(seed)
    flights = []
    for i in range(n):
        hour = rng.uniform(5, 23)
        distance = rng.uniform(300, 5000)
        weather = rng.betavariate(2, 5)
        congestion = rng.betavariate(2, 3)
        turnaround = rng.uniform(30, 180)
        logit = (-2.2 + 1.4 * (hour >= 17) + 2.4 * weather + 1.8 * congestion
                 - 0.012 * turnaround + 0.00008 * distance)
        probability = 1 / (1 + math.exp(-logit))
        delayed = 1 if rng.random() < probability else 0
        flights.append(Flight(f"F{i:04d}", hour, distance, weather,
                              congestion, turnaround, delayed))
    return flights


class LogisticRegressionGD:
    def __init__(self, learning_rate: float = 0.3, epochs: int = 500):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights: list[float] = []
        self.bias = 0.0

    @staticmethod
    def _sigmoid(z: float) -> float:
        return 1 / (1 + math.exp(-max(min(z, 30), -30)))

    def fit(self, rows: list[list[float]], labels: list[int]) -> "LogisticRegressionGD":
        n, d = len(rows), len(rows[0])
        self.weights = [0.0] * d
        self.bias = 0.0
        for _ in range(self.epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            for row, y in zip(rows, labels):
                p = self.predict_proba(row)
                error = p - y
                for j in range(d):
                    grad_w[j] += error * row[j] / n
                grad_b += error / n
            self.weights = [w - self.learning_rate * g
                            for w, g in zip(self.weights, grad_w)]
            self.bias -= self.learning_rate * grad_b
        return self

    def predict_proba(self, row: list[float]) -> float:
        return self._sigmoid(self.bias + sum(w * v for w, v in zip(self.weights, row)))

    def predict(self, row: list[float], threshold: float = 0.5) -> int:
        return 1 if self.predict_proba(row) >= threshold else 0


def train_test_split(flights: list[Flight], test_ratio: float = 0.25,
                     seed: int = 7) -> tuple[list[Flight], list[Flight]]:
    shuffled = flights[:]
    random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * (1 - test_ratio))
    return shuffled[:cut], shuffled[cut:]


def evaluate(model: LogisticRegressionGD, flights: list[Flight]) -> dict:
    labels = [f.delayed for f in flights]
    probs = [model.predict_proba(f.feature_vector()) for f in flights]
    preds = [1 if p >= 0.5 else 0 for p in probs]
    accuracy = sum(p == y for p, y in zip(preds, labels)) / len(labels)
    # AUC by the rank method: P(random delayed flight scores higher).
    pos = [p for p, y in zip(probs, labels) if y == 1]
    neg = [p for p, y in zip(probs, labels) if y == 0]
    wins = sum(1 for a in pos for b in neg if a > b) + \
        0.5 * sum(1 for a in pos for b in neg if a == b)
    auc = wins / (len(pos) * len(neg)) if pos and neg else 0.0
    return {"accuracy": round(accuracy, 4), "auc": round(auc, 4),
            "delay_rate": round(sum(labels) / len(labels), 4)}
