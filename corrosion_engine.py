import numpy as np

def calculate_corrosion_score(composition, vec_val, s_mix, delta_x):
    """
    Calculates a physics-informed corrosion readiness score (0-100) based on:
    - Passivating elements (Cr, Al, Ti, Ni)
    - Mixing entropy (suppression of segregation)
    - Phase stability (single phase vs mixed phase)
    - Electronegativity mismatch (local galvanic cells)
    """
    if not composition:
        return 0.0

    # Extract concentrations (defaulting to 0.0 if not present)
    c_cr = composition.get('Cr', 0.0)
    c_al = composition.get('Al', 0.0)
    c_ti = composition.get('Ti', 0.0)
    c_ni = composition.get('Ni', 0.0)

    # 1. Passivating elements contribution (Max 85 points)
    # Chromium: primary passivation element for general/acid corrosion (Max 40 points)
    cr_contrib = min(c_cr / 0.20, 1.0) * 40.0
    
    # Aluminum: forms stable alumina layer (Max 15 points)
    al_contrib = min(c_al / 0.20, 1.0) * 15.0
    
    # Titanium: forms titanium oxide passive film (Max 15 points)
    ti_contrib = min(c_ti / 0.15, 1.0) * 15.0
    
    # Nickel: aids in general stability and acid resistance (Max 15 points)
    ni_contrib = min(c_ni / 0.20, 1.0) * 15.0
    
    elements_score = cr_contrib + al_contrib + ti_contrib + ni_contrib

    # 2. Entropy Contribution (Max 5 points)
    # High entropy suppresses local phase segregation which prevents galvanic corrosion.
    # Max S_mix for 5 elements is ~8.314 * ln(5) = 13.38 J/(mol*K)
    entropy_contrib = min(s_mix / 13.38, 1.0) * 5.0

    # 3. Phase Stability (Max 5 points)
    # Single phase structures (FCC or BCC) are less susceptible to galvanic cells than Mixed phases.
    is_single_phase = vec_val > 8.0 or vec_val < 6.87
    phase_contrib = 5.0 if is_single_phase else 0.0

    # 4. Electronegativity Homogeneity (Max 5 points)
    # Lower delta_x (electronegativity difference) means less local galvanic mismatch.
    xdiff_contrib = max(0.0, 1.0 - (delta_x / 0.4)) * 5.0

    # Total Score
    total_score = elements_score + entropy_contrib + phase_contrib + xdiff_contrib
    return float(np.clip(total_score, 0.0, 100.0))

def get_passive_films(composition):
    """
    Analyzes composition to identify active passive films formed on the alloy surface.
    """
    films = []
    if composition.get('Cr', 0.0) >= 0.05:
        films.append({
            "element": "Chromium (Cr)",
            "compound": "Cr₂O₃",
            "desc": "Forms a dense, highly protective chromium oxide passive film that drastically slows down anodic dissolution in acidic and oxidizing environments."
        })
    if composition.get('Al', 0.0) >= 0.05:
        films.append({
            "element": "Aluminum (Al)",
            "compound": "Al₂O₃",
            "desc": "Creates a stable, highly adherent alumina barrier, providing excellent protection against high-temperature oxidation and hot corrosion."
        })
    if composition.get('Ti', 0.0) >= 0.05:
        films.append({
            "element": "Titanium (Ti)",
            "compound": "TiO₂",
            "desc": "Generates a stable titanium dioxide layer, imparting exceptional resistance to chloride-induced pitting and seawater environments."
        })
    if composition.get('Ni', 0.0) >= 0.05:
        films.append({
            "element": "Nickel (Ni)",
            "compound": "NiO / Ni(OH)₂",
            "desc": "Improves overall passivation stability, enhancing resistance to reducing acids (e.g., sulfuric/hydrochloric) and alkaline media."
        })
    return films

def get_risk_level(score):
    if score >= 65.0:
        return "LOW RISK", "green"
    elif score >= 40.0:
        return "MODERATE RISK", "orange"
    else:
        return "HIGH RISK", "red"

def generate_expert_assessment(yield_strength, phase_label, corrosion_score, composition):
    """
    Generates a structured metallurgical and engineering assessment of the alloy.
    """
    risk, _ = get_risk_level(corrosion_score)
    
    # Analyze mechanical/corrosion properties to form an assessment
    assessment = []
    
    # 1. Mechanical Behavior
    if yield_strength > 1000:
        assessment.append(f"Featuring an ultra-high yield strength of {yield_strength:.0f} MPa, this alloy exhibits exceptional load-bearing capability.")
    elif yield_strength > 500:
        assessment.append(f"With a moderate-to-high yield strength of {yield_strength:.0f} MPa, it is well-suited for standard structural components.")
    else:
        assessment.append(f"The predicted yield strength is relatively low ({yield_strength:.0f} MPa), indicating high ductility but limited structural load capacity.")

    # 2. Phase assessment
    if "Mixed" in phase_label:
        assessment.append("The coexistence of FCC and BCC phases indicates a balanced combination of high strength (BCC-driven) and reasonable toughness (FCC-driven).")
    elif "BCC" in phase_label:
        assessment.append("The single-phase BCC structure yields high hardness and strength, though it may be prone to low-temperature brittleness.")
    else:
        assessment.append("The single-phase FCC structure provides superior ductility and impact toughness, making it easy to process.")

    # 3. Corrosion Assessment
    if risk == "LOW RISK":
        assessment.append(f"Corrosion assessment shows low risk ({corrosion_score:.1f}/100) due to strong passivating elements, making it suitable for marine, acidic, or harsh industrial environments.")
    elif risk == "MODERATE RISK":
        assessment.append(f"Corrosion readiness is moderate ({corrosion_score:.1f}/100). The alloy offers acceptable protection in mild environments, but may require surface coating or composition optimization for extreme environments.")
    else:
        assessment.append(f"Corrosion risk is high ({corrosion_score:.1f}/100). It lacks sufficient passivating agents, making it susceptible to rapid degradation or pitting in aggressive chemical/chloride media.")

    # 4. Suitable Applications
    apps = []
    if yield_strength > 800 and risk == "LOW RISK":
        apps.append("Marine structural components, aerospace parts, and downhole oil/gas equipment.")
    elif yield_strength > 800 and risk == "MODERATE RISK":
        apps.append("High-strength structural fittings and heavy machinery components operating in non-corrosive environments.")
    elif risk == "LOW RISK":
        apps.append("Chemical processing valves, heat exchangers, and marine pipelines where corrosion resistance takes priority over high strength.")
    else:
        apps.append("General structural engineering components where cost or ductility is favored and environment is mild.")

    assessment.append("Suggested Applications: " + ", ".join(apps))
    
    return "\n\n".join(assessment)
