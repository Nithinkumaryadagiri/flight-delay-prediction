# Flight Delay Prediction

Predicts the **probability** that a flight is delayed by 30+ minutes using
**logistic regression implemented from scratch** (gradient descent, sigmoid
output). Standard library only — no installation needed.

> Learning project with synthetic flights. Delay probability in the data
> generator rises with evening departure, bad weather and airport
> congestion, and falls with longer turnaround time. Metrics printed by
> the demo come from that synthetic data.

## Run it

```bash
python3 demo.py
python3 -m unittest discover -s tests -v
```

Requires Python 3.10+. No dependencies.

## Structure

```
src/flight_delay.py   synthetic flights, LogisticRegressionGD, accuracy / AUC
demo.py               trains the model, scores a calm morning vs. storm evening flight
tests/                unit tests (AUC above chance, risk ordering, probability range)
```

## Features

Departure hour (plus an engineered *evening* flag), distance, weather
severity, airport congestion and scheduled turnaround minutes.

## Learning notes

- **Probability, not just a label**: a 0.8 delay probability supports
  different decisions than 0.55, even though both predict "delayed".
- **Feature engineering**: the evening effect is non-linear, so it is added
  as its own binary feature instead of relying on the raw hour.
- **AUC vs. accuracy**: with imbalanced data (most flights on time),
  accuracy can look good while the model ranks poorly. AUC measures ranking
  quality across all thresholds.
- Natural next steps: real flight data (e.g. BTS / Aviationstack), gradient
  boosting, calibration curves, and a streaming pipeline with Kafka.
