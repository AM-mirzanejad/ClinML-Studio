"""Built-in clinical benchmark datasets and CSV loader."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def load_clinical_dataset(name: str = "heart_failure", csv_path: str = "", target_col: str = "target") -> tuple[pd.DataFrame, str]:
    if csv_path:
        df = pd.read_csv(Path(csv_path))
        return df, target_col

    rng = np.random.default_rng(42)
    n = 360
    if name == "stroke_risk":
        age = rng.normal(61, 13, n).clip(20, 92)
        hypertension = rng.binomial(1, 0.32, n)
        glucose = rng.normal(115, 38, n).clip(65, 280)
        bmi = rng.normal(28.5, 5.2, n).clip(16, 48)
        smoking = rng.choice(["never", "former", "smokes"], size=n, p=[0.5, 0.25, 0.25])
        logit = -5.2 + 0.055 * age + 0.9 * hypertension + 0.012 * glucose + 0.03 * bmi + 0.55 * (smoking == "smokes")
        prob = 1.0 / (1.0 + np.exp(-logit))
        stroke = rng.binomial(1, prob)
        return (
            pd.DataFrame(
                {
                    "age": np.round(age, 1),
                    "hypertension": hypertension,
                    "avg_glucose_level": np.round(glucose, 1),
                    "bmi": np.round(bmi, 1),
                    "smoking_status": smoking,
                    "stroke": stroke,
                }
            ),
            "stroke",
        )

    # Default: heart_failure clinical benchmark
    age = rng.normal(60, 12, n).clip(35, 90)
    ejection_fraction = rng.normal(38, 11, n).clip(14, 70)
    serum_creatinine = rng.lognormal(0.15, 0.45, n).clip(0.5, 6.0)
    serum_sodium = rng.normal(136, 4.5, n).clip(118, 148)
    anaemia = rng.binomial(1, 0.43, n)
    logit = -1.1 + 0.045 * (age - 55) - 0.08 * (ejection_fraction - 38) + 1.15 * (serum_creatinine - 1.2) - 0.08 * (serum_sodium - 136) + 0.45 * anaemia
    prob = 1.0 / (1.0 + np.exp(-logit))
    death_event = rng.binomial(1, prob)
    return (
        pd.DataFrame(
            {
                "age": np.round(age, 1),
                "ejection_fraction": np.round(ejection_fraction, 1),
                "serum_creatinine": np.round(serum_creatinine, 2),
                "serum_sodium": np.round(serum_sodium, 1),
                "anaemia": anaemia,
                "death_event": death_event,
            }
        ),
        "death_event",
    )
