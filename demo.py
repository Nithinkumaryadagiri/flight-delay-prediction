"""Demo: train delay model on synthetic flights, score two example flights."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from flight_delay import Flight, LogisticRegressionGD, evaluate, generate_flights, train_test_split  # noqa: E402

flights = generate_flights()
train, test = train_test_split(flights)
model = LogisticRegressionGD().fit([f.feature_vector() for f in train],
                                   [f.delayed for f in train])
print(f"Train flights: {len(train)}   Test flights: {len(test)}")
print("Test metrics:", evaluate(model, test))
examples = [
    Flight("morning-calm", 8, 900, 0.1, 0.2, 120),
    Flight("evening-storm", 20, 3500, 0.9, 0.9, 35),
]
for flight in examples:
    p = model.predict_proba(flight.feature_vector())
    print(f"{flight.flight_id}: delay probability = {p:.1%}")
