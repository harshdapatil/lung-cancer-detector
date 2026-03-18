# utils.py
def heuristic_inference(age, smoker, pack_years, air_pollution, radon_exposure, family_history, symptoms_count):
    """
    Simple heuristic to estimate probability and cause distribution.
    NOT a medical diagnosis. Purely demonstrative for demo app.
    """
    base = 0.05 + max(0, (age - 40)) * 0.005

    # Smoking contribution
    smoke_score = 0.0
    if smoker:
        smoke_score = min(0.6, 0.01 * pack_years + 0.2)

    # Air pollution (scale 0-10)
    pollution_score = min(0.25, air_pollution * 0.02)

    # Radon
    radon_score = min(0.15, radon_exposure * 0.01)

    # Family history
    fam_score = 0.08 if family_history else 0.02

    # Symptoms bump
    symptom_bump = min(0.2, symptoms_count * 0.05)

    # Combine
    prob = base + smoke_score + pollution_score + radon_score + fam_score + symptom_bump
    prob = max(0.0, min(0.99, prob))

    contributions = {
        "Tobacco / Smoking": smoke_score,
        "Air Pollution": pollution_score,
    }
    total = sum(contributions.values()) or 1.0
    cause_pct = {k: int(round((v/total) * 100)) for k, v in contributions.items()}

    # Adjust rounding to sum to 100
    s = sum(cause_pct.values())
    if s != 100:
        max_k = max(cause_pct, key=cause_pct.get)
        cause_pct[max_k] += 100 - s

    return prob, cause_pct
