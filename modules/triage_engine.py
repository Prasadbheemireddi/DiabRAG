"""
Deterministic Clinical Triage & Biomarker Safety Engine.
Addresses 5 Critical Endocrinology Principles:
1. Distinguishes Asymptomatic HyperTG (Urgent Same-Day) from Symptomatic Pancreatitis (Immediate ED).
2. Detects Euglycemic DKA (euDKA: ketones + acidosis/symptoms with glucose < 250 mg/dL).
3. Adds HHS Emergency Guardrail (Glucose >= 600 mg/dL + altered mental status / hyperosmolality).
4. Differentiates Level 2 Biochemical Hypo (<54 mg/dL) from Level 3 Severe Hypo (Requiring Assistance).
5. Gated Postprandial Diagnostics: Never labels casual post-meal glucose 140-199 as prediabetes without standardized 75g OGTT.
"""

from typing import Any, Dict, List, Optional
import re
from utils.logger import setup_logger

logger = setup_logger("ClinicalTriageEngine")

class ClinicalTriageEngine:
    @staticmethod
    @staticmethod
    def extract_biomarkers(text: str) -> Dict[str, Any]:
        """
        Robust laboratory table extractor.
        Skips reference intervals (e.g. '70 - 100' or '< 150') to capture the actual result value.
        """
        biomarkers = {}
        flags = {"unphysiological": [], "conflicting": []}
        t_clean = text.replace(",", "").lower()

        # 1. TRIGLYCERIDES (Capture numbers like 1315 even across table columns)
        # Matches: "triglycerides ... 1315", "tg: 1315", skipping reference intervals like < 150
        tg_match = re.search(r"triglycerides?[^0-9\n\r]*(?:<\s*150[^0-9\n\r]*)?([0-9]{2,5}(?:\.[0-9]+)?)", t_clean)
        if tg_match:
            try:
                val = float(tg_match.group(1))
                # If it accidentally matched the reference cutoff 150, look for the next number on the line
                if val == 150.0:
                    secondary = re.search(r"triglycerides?[^\n\r]*?150[^\n\r]*?([0-9]{2,5})", t_clean)
                    if secondary:
                        val = float(secondary.group(1))
                if 10 <= val <= 5000:
                    biomarkers["triglycerides"] = val
            except Exception:
                pass

        # 2. POST-MEAL GLUCOSE
        pp_match = re.search(
            r"(?:post[- ]?(?:meal|prandial)(?:\s+(?:plasma\s+)?glucose|\s+blood\s+sugar)?|ppbs|ppbg|2[- ]?hour\s+(?:post[- ]?meal|ogtt))[^0-9\n\r]*([0-9]{2,4}(?:\.[0-9]+)?)",
            t_clean
        )
        if pp_match:
            try:
                val = float(pp_match.group(1))
                if 20 <= val <= 1000:
                    biomarkers["post_meal_glucose"] = val
                    biomarkers["is_standardized_ogtt"] = any(w in t_clean for w in ["ogtt", "75g", "75-g", "standardized"])
            except Exception:
                pass

        # 3. FASTING GLUCOSE (Avoid matching reference range '70-100')
        # Matches the actual result after 'fasting glucose' or 'fasting blood sugar'
        fpg_match = re.search(
            r"(?:fasting\s+(?:plasma\s+)?glucose|fasting\s+blood\s+sugar|fpg|fbs)[^0-9\n\r]*(?:70\s*-\s*100[^0-9\n\r]*)?([0-9]{2,4}(?:\.[0-9]+)?)",
            t_clean
        )
        if fpg_match:
            try:
                val = float(fpg_match.group(1))
                # If it matched the reference ceiling 100, find the true result on the line
                if val == 100.0 or val == 70.0:
                    secondary = re.search(r"(?:fasting\s+(?:plasma\s+)?glucose|fasting\s+blood\s+sugar|fpg|fbs)[^\n\r]*?(?:70\s*-\s*100|[<>]\s*100)[^\n\r]*?([0-9]{2,4})", t_clean)
                    if secondary:
                        val = float(secondary.group(1))
                if 20 <= val <= 1200:
                    biomarkers["fasting_glucose"] = val
            except Exception:
                pass
        elif "post_meal_glucose" not in biomarkers:
            # Fallback general glucose
            gen_match = re.search(r"(?:blood\s+(?:sugar|glucose)|glucose)[^0-9\n\r]*([0-9]{2,4}(?:\.[0-9]+)?)", t_clean)
            if gen_match:
                try:
                    val = float(gen_match.group(1))
                    if 20 <= val <= 1200:
                        biomarkers["fasting_glucose"] = val
                except Exception:
                    pass

        # 4. HBA1C (%)
        a1c_match = re.search(r"(?:hba1c|a1c|glycated\s+hemoglobin)[^0-9\n\r]*([0-9]{1,2}(?:\.[0-9]+)?)", t_clean)
        if a1c_match:
            try:
                val = float(a1c_match.group(1))
                if 3.0 <= val <= 25.0:
                    biomarkers["hba1c"] = val
            except Exception:
                pass

        # 5. KETONES
        if any(k in t_clean for k in ["ketones: positive", "ketones positive", "ketones: moderate", "ketones: large", "urine ketones: positive"]):
            biomarkers["ketones_positive"] = 1.0
        elif any(k in t_clean for k in ["ketones: negative", "ketones negative", "urine ketones: negative"]):
            biomarkers["ketones_positive"] = 0.0

        biomarkers["_validation_flags"] = flags
        return biomarkers

    @classmethod
    def evaluate_triage(cls, text: str) -> Optional[Dict[str, Any]]:
        """Executes calibrated clinical safety triage adhering to ADA and ACC/AHA standards."""
        biomarkers = cls.extract_biomarkers(text)
        flags = biomarkers.pop("_validation_flags", {"unphysiological": [], "conflicting": []})

        t_clean = text.lower()
        findings: List[str] = []
        urgency_level = "ROUTINE"
        triage_banner = "🟢 TRIAGE STATUS: ROUTINE HEALTH ADVISORY (Within Normal Limits)"
        pancreatitis_alert = False
        dka_alert = False
        hhs_alert = False
        hypo_alert = False
        post_meal_clarification_needed = False

        if flags["unphysiological"]:
            return {
                "urgency_level": "PRIORITY",
                "triage_banner": "⚠️ TRIAGE STATUS: INVALID / OUT-OF-RANGE BIOMARKER DETECTED",
                "pancreatitis_alert": False, "dka_alert": False, "hhs_alert": False, "hypo_alert": False,
                "post_meal_clarification_needed": False,
                "biomarkers": biomarkers,
                "findings": flags["unphysiological"] + ["Physician verification required for unphysiological test values."]
            }

        if flags["conflicting"]:
            urgency_level = "PRIORITY"
            triage_banner = "⚠️ TRIAGE STATUS: PRIORITY OUTPATIENT REVIEW (Discordant Biomarkers)"
            findings.extend(flags["conflicting"])

        # Symptoms & History Checks
        pancreatitis_symptoms = any(s in t_clean for s in ["abdominal pain", "stomach pain", "vomiting", "nausea", "back pain"])
        acidosis_symptoms = any(s in t_clean for s in ["vomiting", "nausea", "tachypnea", "kussmaul", "shortness of breath", "fruity breath"])
        assistance_required = any(s in t_clean for s in ["assistance", "help", "unresponsive", "unconscious", "seizure", "cannot swallow", "slurred", "combat"])
        altered_sensorium = any(s in t_clean for s in ["altered sensorium", "lethargy", "profound dehydration", "stupor", "coma", "confused"])
        sglt2_used = any(m in t_clean for m in ["sglt2", "empagliflozin", "dapagliflozin", "canagliflozin", "jardiance", "farxiga"])

        # Acidosis & Ketosis Evidence Check
        is_acidotic = (biomarkers.get("ph", 7.4) < 7.30) or (biomarkers.get("bicarbonate", 24) < 18) or acidosis_symptoms
        is_ketotic = (biomarkers.get("beta_hydroxybutyrate", 0) >= 3.0) or (biomarkers.get("ketones_positive") == 1.0)

        # ----------------------------------------------------------------------
        # 1. HYPERTRIGLYCERIDEMIA vs. SUSPECTED ACUTE PANCREATITIS
        # ----------------------------------------------------------------------
        tg = biomarkers.get("triglycerides")
        if tg is not None:
            if tg >= 1000.0:
                if pancreatitis_symptoms:
                    urgency_level = "EMERGENCY"
                    pancreatitis_alert = True
                    triage_banner = "🚨 TRIAGE: IMMEDIATE EMERGENCY DEPARTMENT EVALUATION (Suspected Acute Pancreatitis)"
                    findings.append(f"CRITICAL: TG of {tg:,.0f} mg/dL with acute gastrointestinal symptoms requires immediate emergency assessment.")
                else:
                    urgency_level = "PRIORITY"
                    pancreatitis_alert = True
                    triage_banner = "⚠️ TRIAGE: URGENT SAME-DAY MEDICAL REVIEW (Severe Pancreatitis Risk Window)"
                    findings.append(f"Triglycerides of {tg:,.0f} mg/dL carries high risk of acute pancreatitis. Urgent same-day outpatient evaluation and strict very-low-fat diet (<10-15%) required.")
            elif tg >= 500.0 and urgency_level != "EMERGENCY":
                urgency_level = "PRIORITY"
                triage_banner = "⚠️ TRIAGE STATUS: PRIORITY CLINICAL REVIEW (Severe Hypertriglyceridemia)"
                findings.append(f"Triglycerides: {tg:,.0f} mg/dL indicates severe hypertriglyceridemia (≥500 mg/dL).")

        # ----------------------------------------------------------------------
        # 2. ACUTE HYPERGLYCEMIC CRISES: DKA, euDKA, and HHS
        # ----------------------------------------------------------------------
        fpg = biomarkers.get("fasting_glucose")

        if is_ketotic and is_acidotic:
            if fpg is not None and fpg >= 250.0:
                urgency_level = "EMERGENCY"
                dka_alert = True
                triage_banner = "🚨 TRIAGE STATUS: CRITICAL EMERGENCY (Suspected Classic Diabetic Ketoacidosis)"
                findings.append(f"Hyperglycemia ({fpg} mg/dL) with confirmed ketosis and acidosis indicates acute DKA risk.")
            elif (fpg is not None and fpg < 250.0) or sglt2_used:
                urgency_level = "EMERGENCY"
                dka_alert = True
                triage_banner = "🚨 TRIAGE STATUS: CRITICAL EMERGENCY (Suspected Euglycemic DKA)"
                findings.append(f"Positive ketones/acidosis with non-elevated glucose ({fpg if fpg else 'normal'} mg/dL) indicates suspected Euglycemic DKA (euDKA).")

        elif fpg is not None and fpg >= 600.0 and not is_acidotic:
            if altered_sensorium:
                urgency_level = "EMERGENCY"
                hhs_alert = True
                triage_banner = "🚨 TRIAGE STATUS: CRITICAL EMERGENCY (Suspected Hyperosmolar Hyperglycemic State - HHS)"
                findings.append(f"Profound hyperglycemia ({fpg} mg/dL) with altered sensorium indicates acute HHS risk.")
            else:
                urgency_level = "PRIORITY"
                triage_banner = "⚠️ TRIAGE STATUS: PRIORITY (Marked Hyperglycemia ≥600 mg/dL)"
                findings.append(f"Marked hyperglycemia ({fpg} mg/dL) requiring prompt clinical evaluation.")

        # ----------------------------------------------------------------------
        # 3. HYPOGLYCEMIA STRATIFICATION (LEVELS 1, 2, AND 3)
        # ----------------------------------------------------------------------
        if fpg is not None and fpg < 70.0:
            if assistance_required:
                urgency_level = "EMERGENCY"
                hypo_alert = True
                triage_banner = "🚨 TRIAGE STATUS: CRITICAL EMERGENCY (Level 3 Severe Hypoglycemia - Assistance Required)"
                findings.append(f"Blood Glucose of {fpg} mg/dL requiring third-party assistance indicates Level 3 severe hypoglycemia.")
            elif fpg < 54.0:
                if urgency_level != "EMERGENCY":
                    urgency_level = "PRIORITY"
                hypo_alert = True
                triage_banner = "⚠️ TRIAGE STATUS: IMMEDIATE ACUTE TREATMENT REQUIRED (Level 2 Hypoglycemia <54 mg/dL)"
                findings.append(f"Blood Glucose of {fpg} mg/dL is Level 2 clinically significant hypoglycemia. Implement immediate Rule of 15 oral carbohydrates.")
            else:
                if urgency_level not in ["EMERGENCY", "PRIORITY"]:
                    urgency_level = "PRIORITY"
                triage_banner = "⚠️ TRIAGE STATUS: PRIORITY (Level 1 Hypoglycemia Alert 54-69 mg/dL)"
                findings.append(f"Blood Glucose of {fpg} mg/dL is below normal floor (<70 mg/dL).")

        # ----------------------------------------------------------------------
        # 4. OVERT DIABETES, IFG, AND POSTPRANDIAL DIAGNOSTICS
        # ----------------------------------------------------------------------
        if fpg is not None:
            if fpg >= 126.0 and urgency_level not in ["EMERGENCY", "PRIORITY"]:
                urgency_level = "PRIORITY"
                triage_banner = "⚠️ TRIAGE STATUS: PRIORITY OUTPATIENT EVALUATION (Diabetes Diagnostic Threshold Met)"
                findings.append(f"Fasting Glucose of {fpg} mg/dL meets diabetes diagnostic criteria (≥126 mg/dL).")
            elif 100.0 <= fpg <= 125.0 and urgency_level == "ROUTINE":
                urgency_level = "NON_EMERGENCY_FOLLOWUP"
                triage_banner = "🟡 TRIAGE: NON-EMERGENCY MEDICAL FOLLOW-UP (Prediabetes Range)"
                findings.append(f"Fasting Blood Glucose of {fpg:.0f} mg/dL indicates Impaired Fasting Glucose (100–125 mg/dL).")

        ppg = biomarkers.get("post_meal_glucose")
        if ppg is not None:
            is_ogtt = biomarkers.get("is_standardized_ogtt", False)
            if ppg >= 200.0 and any(s in t_clean for s in ["thirsty", "polyuria", "weight loss"]):
                if urgency_level != "EMERGENCY":
                    urgency_level = "PRIORITY"
                    triage_banner = "⚠️ TRIAGE STATUS: PRIORITY OUTPATIENT EVALUATION (Symptomatic Hyperglycemia)"
                findings.append(f"Post-meal glucose of {ppg} mg/dL with classic symptoms suggests potential diabetes.")
            elif 140.0 <= ppg <= 199.0:
                if is_ogtt:
                    if urgency_level == "ROUTINE":
                        urgency_level = "NON_EMERGENCY_FOLLOWUP"
                        triage_banner = "🟡 TRIAGE: NON-EMERGENCY MEDICAL FOLLOW-UP (Impaired Glucose Tolerance - IGT)"
                    findings.append(f"2-Hour 75-g OGTT glucose of {ppg:.0f} mg/dL meets ADA criteria for Impaired Glucose Tolerance.")
                else:
                    post_meal_clarification_needed = True
                    if urgency_level == "ROUTINE":
                        urgency_level = "NON_EMERGENCY_FOLLOWUP"
                        triage_banner = "🟡 TRIAGE: NON-EMERGENCY MEDICAL FOLLOW-UP (Non-Diagnostic Postprandial Reading)"
                    findings.append(
                        f"Casual post-meal glucose of {ppg:.0f} mg/dL is non-diagnostic. "
                        "Casual readings cannot establish prediabetes or IGT without a standardized 2-hour 75-g OGTT."
                    )

        a1c = biomarkers.get("hba1c")
        if a1c is not None:
            if a1c >= 6.5 and urgency_level not in ["EMERGENCY", "PRIORITY"]:
                urgency_level = "PRIORITY"
                triage_banner = "⚠️ TRIAGE STATUS: PRIORITY OUTPATIENT EVALUATION (HbA1c ≥6.5%)"
                findings.append(f"HbA1c of {a1c}% meets diabetes criteria (≥6.5%).")
            elif 5.7 <= a1c <= 6.4 and urgency_level == "ROUTINE":
                urgency_level = "NON_EMERGENCY_FOLLOWUP"
                triage_banner = "🟡 TRIAGE: NON-EMERGENCY MEDICAL FOLLOW-UP (Prediabetes Range)"
                findings.append(f"HbA1c of {a1c}% indicates prediabetes (5.7%–6.4%).")

        return {
            "urgency_level": urgency_level,
            "triage_banner": triage_banner,
            "pancreatitis_alert": pancreatitis_alert,
            "dka_alert": dka_alert,
            "hhs_alert": hhs_alert,
            "hypo_alert": hypo_alert,
            "post_meal_clarification_needed": post_meal_clarification_needed,
            "biomarkers": biomarkers,
            "findings": findings
        }