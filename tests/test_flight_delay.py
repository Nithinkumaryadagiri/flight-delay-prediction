import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from flight_delay import (Flight, LogisticRegressionGD, evaluate,  # noqa: E402
                          generate_flights, train_test_split)


class TestFlightDelay(unittest.TestCase):
    def setUp(self):
        flights = generate_flights(800, seed=3)
        train, self.test = train_test_split(flights)
        self.model = LogisticRegressionGD(epochs=300).fit(
            [f.feature_vector() for f in train], [f.delayed for f in train])

    def test_auc_above_chance(self):
        self.assertGreater(evaluate(self.model, self.test)["auc"], 0.65)

    def test_storm_evening_riskier_than_calm_morning(self):
        calm = Flight("a", 8, 900, 0.1, 0.2, 120)
        storm = Flight("b", 20, 3500, 0.9, 0.9, 35)
        self.assertGreater(self.model.predict_proba(storm.feature_vector()),
                           self.model.predict_proba(calm.feature_vector()))

    def test_probability_in_range(self):
        p = self.model.predict_proba(self.test[0].feature_vector())
        self.assertTrue(0.0 <= p <= 1.0)


if __name__ == "__main__":
    unittest.main()
