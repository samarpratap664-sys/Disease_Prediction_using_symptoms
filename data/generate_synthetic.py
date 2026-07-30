"""
Dataset Generator — Synthetic mirror of the Mendeley + Kaggle datasets.

Generates:
  1. Training.csv — Primary symptom-disease dataset (Mendeley-style: 773 diseases, 377 symptoms)
  2. Testing.csv — Hold-out test set
  3. Symptom-severity.csv — Severity weights per symptom
  4. symptom_Description.csv — Disease descriptions
  5. symptom_precaution.csv — Disease precautions

This script produces a realistic synthetic dataset that mirrors the structure of:
  - Mendeley "Disease and symptoms dataset 2023" (2cxccsxydc)
  - Kaggle "Disease Prediction Using Machine Learning"
  - SymbiPredict SDPD

Users who have the actual CSVs can drop them into data/ and skip generation.
"""

import os
import csv
import random
import numpy as np

random.seed(42)
np.random.seed(42)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))

# ═══════════════════════════════════════════════════════════════════════════════
# DISEASE-SYMPTOM KNOWLEDGE BASE
# ═══════════════════════════════════════════════════════════════════════════════
# This is a curated medical knowledge base covering major disease categories.
# Each disease has: (name, description, [primary_symptoms], [secondary_symptoms], [precautions], severity_tier)
# severity_tier: 1=mild, 2=moderate, 3=severe, 4=critical

DISEASE_DATABASE = [
    # ─── INFECTIOUS / VIRAL ────────────────────────────────────────────────
    ("Malaria", "Parasitic disease transmitted by mosquitoes causing fever and chills",
     ["high_fever", "chills", "sweating", "headache"],
     ["nausea", "vomiting", "muscle_pain", "fatigue", "joint_pain"],
     ["Use mosquito nets", "Apply insect repellent", "Take antimalarial drugs", "Avoid stagnant water"], 3),

    ("Dengue", "Viral infection spread by Aedes mosquitoes causing high fever and rash",
     ["high_fever", "severe_headache", "pain_behind_eyes", "joint_pain"],
     ["skin_rash", "nausea", "vomiting", "fatigue", "mild_bleeding", "muscle_pain"],
     ["Stay hydrated", "Use mosquito repellent", "Rest adequately", "Monitor platelet count"], 3),

    ("Typhoid", "Bacterial infection from contaminated food/water causing prolonged fever",
     ["prolonged_fever", "abdominal_pain", "headache", "weakness"],
     ["constipation", "diarrhea", "loss_of_appetite", "fatigue", "nausea", "rose_colored_spots"],
     ["Drink boiled water", "Eat freshly cooked food", "Get vaccinated", "Maintain hand hygiene"], 3),

    ("Cholera", "Severe diarrheal disease caused by contaminated water",
     ["watery_diarrhea", "dehydration", "vomiting", "nausea"],
     ["muscle_cramps", "rapid_heart_rate", "low_blood_pressure", "thirst", "weakness"],
     ["Drink clean water", "Use ORS solution", "Maintain sanitation", "Get cholera vaccine"], 4),

    ("Influenza", "Viral respiratory infection with fever and body aches",
     ["fever", "cough", "sore_throat", "body_aches"],
     ["runny_nose", "headache", "fatigue", "chills", "sneezing", "congestion"],
     ["Get annual flu vaccine", "Rest and hydrate", "Wash hands frequently", "Avoid crowded places"], 2),

    ("Common Cold", "Mild viral upper respiratory infection",
     ["runny_nose", "sneezing", "sore_throat", "mild_cough"],
     ["congestion", "mild_headache", "watery_eyes", "low_grade_fever", "mild_fatigue"],
     ["Rest well", "Stay hydrated", "Use steam inhalation", "Wash hands regularly"], 1),

    ("COVID-19", "Respiratory illness caused by SARS-CoV-2",
     ["fever", "dry_cough", "fatigue", "loss_of_taste"],
     ["loss_of_smell", "sore_throat", "body_aches", "headache", "shortness_of_breath", "congestion", "diarrhea"],
     ["Get vaccinated", "Wear mask in crowded areas", "Maintain social distance", "Wash hands frequently"], 3),

    ("Tuberculosis", "Bacterial lung infection causing chronic cough",
     ["chronic_cough", "coughing_blood", "night_sweats", "weight_loss"],
     ["fever", "fatigue", "chest_pain", "loss_of_appetite", "chills"],
     ["Complete TB medication course", "Cover mouth when coughing", "Ensure good ventilation", "Regular check-ups"], 4),

    ("Hepatitis A", "Liver inflammation from contaminated food/water",
     ["jaundice", "fatigue", "nausea", "abdominal_pain"],
     ["dark_urine", "loss_of_appetite", "fever", "joint_pain", "clay_colored_stool"],
     ["Get vaccinated", "Practice hygiene", "Avoid raw shellfish", "Drink clean water"], 2),

    ("Hepatitis B", "Viral liver infection transmitted through body fluids",
     ["jaundice", "fatigue", "abdominal_pain", "dark_urine"],
     ["nausea", "vomiting", "joint_pain", "fever", "loss_of_appetite"],
     ["Get vaccinated", "Practice safe sex", "Avoid sharing needles", "Regular liver check-ups"], 3),

    ("Hepatitis C", "Chronic viral liver infection from blood contact",
     ["fatigue", "jaundice", "abdominal_pain", "nausea"],
     ["dark_urine", "joint_pain", "loss_of_appetite", "fever", "itching"],
     ["Avoid sharing needles", "Get tested regularly", "Follow antiviral treatment", "Avoid alcohol"], 3),

    ("Hepatitis D", "Liver infection occurring with Hepatitis B co-infection",
     ["jaundice", "fatigue", "abdominal_pain", "nausea"],
     ["dark_urine", "joint_pain", "loss_of_appetite", "fever", "vomiting"],
     ["Get Hepatitis B vaccine", "Avoid sharing needles", "Practice safe sex", "Regular monitoring"], 3),

    ("Hepatitis E", "Waterborne liver infection common in developing regions",
     ["jaundice", "fatigue", "nausea", "fever"],
     ["abdominal_pain", "dark_urine", "loss_of_appetite", "vomiting", "joint_pain"],
     ["Drink boiled water", "Maintain proper sanitation", "Wash hands before eating", "Avoid raw pork"], 2),

    ("Chickenpox", "Highly contagious viral disease with itchy blisters",
     ["itchy_blisters", "fever", "fatigue", "skin_rash"],
     ["headache", "loss_of_appetite", "body_aches", "mild_cough"],
     ["Get vaccinated", "Avoid scratching blisters", "Use calamine lotion", "Stay isolated until scabs form"], 2),

    ("Measles", "Viral disease with distinctive rash and high fever",
     ["high_fever", "skin_rash", "cough", "red_eyes"],
     ["runny_nose", "sore_throat", "white_spots_in_mouth", "sensitivity_to_light", "fatigue"],
     ["Get MMR vaccine", "Isolate infected person", "Maintain hygiene", "Rest and hydrate"], 3),

    ("Mumps", "Viral infection causing swollen salivary glands",
     ["swollen_glands", "fever", "headache", "muscle_pain"],
     ["fatigue", "loss_of_appetite", "pain_while_chewing", "sore_throat"],
     ["Get MMR vaccine", "Rest adequately", "Apply ice to swollen areas", "Eat soft foods"], 2),

    ("Rubella", "Mild viral infection with distinctive rash (German Measles)",
     ["skin_rash", "low_grade_fever", "swollen_lymph_nodes", "joint_pain"],
     ["headache", "red_eyes", "runny_nose", "fatigue", "mild_cough"],
     ["Get MMR vaccine", "Avoid contact with pregnant women", "Rest well", "Stay isolated"], 2),

    ("Rabies", "Fatal viral disease transmitted through animal bites",
     ["hydrophobia", "fever", "confusion", "agitation"],
     ["excessive_salivation", "hallucinations", "muscle_spasms", "difficulty_swallowing", "paralysis"],
     ["Get post-exposure vaccination immediately", "Wash wound with soap and water", "Seek emergency care", "Avoid stray animals"], 4),

    ("HIV/AIDS", "Chronic viral infection attacking the immune system",
     ["persistent_fever", "weight_loss", "night_sweats", "chronic_fatigue"],
     ["swollen_lymph_nodes", "skin_rash", "recurrent_infections", "diarrhea", "mouth_sores"],
     ["Practice safe sex", "Get tested regularly", "Follow antiretroviral therapy", "Avoid sharing needles"], 4),

    ("Pneumonia", "Lung infection causing inflammation in air sacs",
     ["cough_with_phlegm", "fever", "shortness_of_breath", "chest_pain"],
     ["fatigue", "chills", "nausea", "rapid_breathing", "confusion_in_elderly"],
     ["Get pneumonia vaccine", "Complete antibiotic course", "Rest and hydrate", "Practice good hygiene"], 3),

    # ─── GASTROINTESTINAL ──────────────────────────────────────────────────
    ("Gastroenteritis", "Stomach and intestinal inflammation (stomach flu)",
     ["diarrhea", "vomiting", "nausea", "abdominal_cramps"],
     ["fever", "headache", "muscle_pain", "dehydration", "loss_of_appetite"],
     ["Stay hydrated with ORS", "Eat bland foods", "Rest well", "Wash hands frequently"], 2),

    ("GERD", "Chronic acid reflux causing heartburn",
     ["heartburn", "acid_reflux", "chest_discomfort", "difficulty_swallowing"],
     ["regurgitation", "chronic_cough", "sore_throat", "bloating", "nausea"],
     ["Avoid spicy and fatty foods", "Eat smaller meals", "Do not lie down after eating", "Elevate head while sleeping"], 2),

    ("Peptic Ulcer", "Sores in stomach or duodenal lining",
     ["burning_stomach_pain", "nausea", "bloating", "heartburn"],
     ["vomiting", "loss_of_appetite", "weight_loss", "dark_stools", "indigestion"],
     ["Avoid NSAIDs", "Limit alcohol", "Eat regular meals", "Take prescribed medications"], 2),

    ("Irritable Bowel Syndrome", "Chronic GI disorder with altered bowel habits",
     ["abdominal_pain", "bloating", "diarrhea", "constipation"],
     ["gas", "mucus_in_stool", "cramping", "nausea", "fatigue"],
     ["Manage stress", "Eat high-fiber diet", "Exercise regularly", "Avoid trigger foods"], 2),

    ("Appendicitis", "Inflammation of the appendix requiring urgent care",
     ["severe_abdominal_pain", "nausea", "vomiting", "fever"],
     ["loss_of_appetite", "abdominal_swelling", "constipation", "inability_to_pass_gas"],
     ["Seek immediate medical attention", "Do not eat or drink", "Avoid pain medication before diagnosis", "Surgery is usually required"], 4),

    ("Gallstones", "Hardened deposits in the gallbladder",
     ["upper_abdominal_pain", "nausea", "vomiting", "pain_after_eating"],
     ["bloating", "indigestion", "clay_colored_stool", "jaundice", "back_pain"],
     ["Maintain healthy weight", "Eat low-fat diet", "Exercise regularly", "Consult surgeon if recurrent"], 3),

    ("Celiac Disease", "Autoimmune reaction to gluten damaging small intestine",
     ["diarrhea", "bloating", "weight_loss", "fatigue"],
     ["abdominal_pain", "nausea", "anemia", "skin_rash", "joint_pain", "mouth_ulcers"],
     ["Follow strict gluten-free diet", "Read food labels carefully", "Consult a dietitian", "Regular check-ups"], 2),

    ("Crohn's Disease", "Chronic inflammatory bowel disease",
     ["abdominal_pain", "diarrhea", "weight_loss", "fatigue"],
     ["fever", "rectal_bleeding", "mouth_sores", "reduced_appetite", "joint_pain"],
     ["Follow treatment plan", "Manage stress", "Eat small frequent meals", "Avoid trigger foods"], 3),

    ("Jaundice", "Yellowing of skin and eyes due to bilirubin buildup",
     ["yellowing_skin", "yellowing_eyes", "dark_urine", "pale_stool"],
     ["fatigue", "abdominal_pain", "nausea", "itching", "fever", "weight_loss"],
     ["Treat underlying cause", "Stay hydrated", "Eat a balanced diet", "Avoid alcohol"], 3),

    # ─── RESPIRATORY ───────────────────────────────────────────────────────
    ("Asthma", "Chronic airways disease causing breathing difficulty",
     ["wheezing", "shortness_of_breath", "chest_tightness", "cough"],
     ["difficulty_sleeping", "rapid_breathing", "fatigue", "anxiety"],
     ["Use prescribed inhalers", "Avoid allergens and triggers", "Monitor peak flow", "Have action plan ready"], 3),

    ("Bronchitis", "Inflammation of bronchial tubes",
     ["persistent_cough", "mucus_production", "chest_discomfort", "fatigue"],
     ["sore_throat", "mild_fever", "shortness_of_breath", "body_aches", "wheezing"],
     ["Rest and hydrate", "Use humidifier", "Avoid smoking", "Take prescribed cough medicine"], 2),

    ("Chronic Obstructive Pulmonary Disease", "Progressive lung disease causing breathing difficulty",
     ["chronic_cough", "shortness_of_breath", "wheezing", "chest_tightness"],
     ["fatigue", "frequent_respiratory_infections", "bluish_lips", "weight_loss", "swollen_ankles"],
     ["Stop smoking", "Use prescribed inhalers", "Pulmonary rehabilitation", "Get flu and pneumonia vaccines"], 4),

    ("Sinusitis", "Inflammation of the sinuses",
     ["facial_pain", "nasal_congestion", "thick_nasal_discharge", "headache"],
     ["cough", "fever", "fatigue", "bad_breath", "tooth_pain", "reduced_smell"],
     ["Use saline nasal spray", "Stay hydrated", "Apply warm compress to face", "Use humidifier"], 1),

    # ─── CARDIOVASCULAR ───────────────────────────────────────────────────
    ("Hypertension", "Persistently elevated blood pressure",
     ["headache", "dizziness", "blurred_vision", "chest_pain"],
     ["shortness_of_breath", "nosebleeds", "fatigue", "irregular_heartbeat", "blood_in_urine"],
     ["Reduce salt intake", "Exercise regularly", "Manage stress", "Take prescribed medications"], 3),

    ("Heart Attack", "Blocked blood flow to heart muscle",
     ["chest_pain", "shortness_of_breath", "pain_in_left_arm", "cold_sweat"],
     ["nausea", "dizziness", "jaw_pain", "fatigue", "irregular_heartbeat", "anxiety"],
     ["Call emergency services immediately", "Chew aspirin if advised", "Perform CPR if needed", "Do not delay treatment"], 4),

    ("Heart Failure", "Heart cannot pump blood efficiently",
     ["shortness_of_breath", "fatigue", "swollen_legs", "rapid_heartbeat"],
     ["persistent_cough", "wheezing", "weight_gain", "swollen_abdomen", "reduced_exercise_capacity"],
     ["Take prescribed medications", "Limit salt and fluid intake", "Monitor daily weight", "Exercise as advised"], 4),

    ("Arrhythmia", "Irregular heart rhythm",
     ["irregular_heartbeat", "dizziness", "fainting", "shortness_of_breath"],
     ["chest_pain", "fatigue", "anxiety", "sweating", "weakness"],
     ["Take prescribed medications", "Avoid excessive caffeine", "Manage stress", "Regular cardiac check-ups"], 3),

    ("Angina", "Chest pain from reduced blood flow to heart",
     ["chest_pain", "shortness_of_breath", "fatigue", "dizziness"],
     ["nausea", "sweating", "pain_in_arms", "jaw_pain", "anxiety"],
     ["Take nitroglycerin as prescribed", "Rest during episodes", "Avoid heavy meals", "Regular cardiac follow-up"], 3),

    # ─── ENDOCRINE / METABOLIC ─────────────────────────────────────────────
    ("Diabetes Type 1", "Autoimmune disorder destroying insulin-producing cells",
     ["frequent_urination", "excessive_thirst", "unexplained_weight_loss", "fatigue"],
     ["blurred_vision", "slow_healing_wounds", "tingling_in_hands", "irritability", "hunger"],
     ["Take insulin as prescribed", "Monitor blood glucose regularly", "Follow diabetic diet", "Regular exercise"], 3),

    ("Diabetes Type 2", "Metabolic disorder with insulin resistance",
     ["frequent_urination", "excessive_thirst", "fatigue", "blurred_vision"],
     ["slow_healing_wounds", "tingling_in_hands", "weight_gain", "dark_skin_patches", "recurrent_infections"],
     ["Maintain healthy weight", "Follow diabetic diet", "Exercise regularly", "Take prescribed medications"], 3),

    ("Hypothyroidism", "Underactive thyroid gland",
     ["fatigue", "weight_gain", "cold_sensitivity", "dry_skin"],
     ["constipation", "hair_loss", "muscle_weakness", "depression", "puffy_face", "hoarse_voice"],
     ["Take thyroid medication daily", "Regular thyroid function tests", "Eat balanced diet", "Exercise regularly"], 2),

    ("Hyperthyroidism", "Overactive thyroid gland",
     ["weight_loss", "rapid_heartbeat", "anxiety", "tremor"],
     ["increased_appetite", "sweating", "heat_intolerance", "difficulty_sleeping", "irritability", "irregular_periods"],
     ["Take anti-thyroid medication", "Regular thyroid monitoring", "Avoid excess iodine", "Manage stress"], 3),

    ("Hypoglycemia", "Dangerously low blood sugar",
     ["shakiness", "sweating", "dizziness", "confusion"],
     ["hunger", "irritability", "rapid_heartbeat", "blurred_vision", "weakness", "anxiety"],
     ["Eat regular meals", "Carry glucose tablets", "Monitor blood sugar", "Adjust insulin dosage with doctor"], 3),

    # ─── MUSCULOSKELETAL ───────────────────────────────────────────────────
    ("Osteoarthritis", "Degenerative joint disease from wear and tear",
     ["joint_pain", "joint_stiffness", "swelling", "reduced_mobility"],
     ["crackling_joints", "bone_spurs", "tenderness", "muscle_weakness", "fatigue"],
     ["Exercise regularly", "Maintain healthy weight", "Use hot/cold therapy", "Take prescribed pain relief"], 2),

    ("Rheumatoid Arthritis", "Autoimmune disease attacking joint linings",
     ["joint_pain", "joint_swelling", "morning_stiffness", "fatigue"],
     ["fever", "loss_of_appetite", "dry_eyes", "nodules_under_skin", "numbness_in_hands"],
     ["Take prescribed DMARDs", "Regular gentle exercise", "Apply hot/cold packs", "Protect joints during activity"], 3),

    ("Gout", "Inflammatory arthritis from uric acid crystal deposits",
     ["sudden_joint_pain", "swollen_joint", "redness_in_joint", "warmth_in_joint"],
     ["tenderness", "limited_range_of_motion", "peeling_skin", "fever"],
     ["Limit purine-rich foods", "Stay hydrated", "Take prescribed medication", "Avoid alcohol"], 2),

    ("Osteoporosis", "Weakened bones prone to fractures",
     ["back_pain", "loss_of_height", "stooped_posture", "bone_fractures"],
     ["brittle_nails", "weak_grip_strength", "receding_gums", "joint_pain"],
     ["Take calcium and vitamin D", "Weight-bearing exercise", "Avoid smoking", "Get bone density tests"], 2),

    ("Fibromyalgia", "Chronic widespread musculoskeletal pain",
     ["widespread_pain", "fatigue", "sleep_disturbances", "cognitive_difficulties"],
     ["headache", "depression", "anxiety", "tingling_in_hands", "jaw_pain", "sensitivity_to_temperature"],
     ["Regular gentle exercise", "Stress management", "Improve sleep hygiene", "Take prescribed medications"], 2),

    # ─── NEUROLOGICAL ──────────────────────────────────────────────────────
    ("Migraine", "Severe recurring headache with neurological symptoms",
     ["severe_headache", "nausea", "sensitivity_to_light", "sensitivity_to_sound"],
     ["vomiting", "blurred_vision", "aura", "dizziness", "fatigue", "neck_stiffness"],
     ["Identify and avoid triggers", "Take prescribed medication early", "Rest in dark quiet room", "Manage stress"], 2),

    ("Epilepsy", "Neurological disorder with recurrent seizures",
     ["seizures", "temporary_confusion", "staring_spells", "uncontrollable_jerking"],
     ["loss_of_consciousness", "anxiety", "deja_vu", "fear", "tingling_sensation"],
     ["Take anti-seizure medication regularly", "Get adequate sleep", "Avoid alcohol", "Wear medical alert bracelet"], 3),

    ("Parkinson's Disease", "Progressive neurological disorder affecting movement",
     ["tremor", "slow_movement", "muscle_rigidity", "balance_problems"],
     ["stooped_posture", "speech_changes", "writing_changes", "loss_of_smell", "sleep_disturbances"],
     ["Take prescribed medications on time", "Regular physical therapy", "Exercise daily", "Speech therapy if needed"], 4),

    ("Alzheimer's Disease", "Progressive brain disorder causing memory loss",
     ["memory_loss", "confusion", "difficulty_planning", "disorientation"],
     ["mood_changes", "social_withdrawal", "difficulty_with_words", "misplacing_things", "poor_judgment"],
     ["Create structured daily routine", "Use memory aids", "Stay socially active", "Ensure safe home environment"], 4),

    ("Meningitis", "Inflammation of brain and spinal cord membranes",
     ["severe_headache", "high_fever", "stiff_neck", "sensitivity_to_light"],
     ["nausea", "vomiting", "confusion", "skin_rash", "seizures", "drowsiness"],
     ["Seek immediate medical care", "Get meningitis vaccine", "Complete antibiotic course", "Avoid close contact with infected"], 4),

    ("Stroke", "Disrupted blood supply to the brain",
     ["sudden_numbness", "sudden_confusion", "difficulty_speaking", "severe_headache"],
     ["vision_problems", "difficulty_walking", "dizziness", "loss_of_balance", "facial_drooping"],
     ["Call emergency services immediately", "Note time of symptom onset", "Keep patient comfortable", "Do not give food or drink"], 4),

    ("Bell's Palsy", "Sudden weakness in facial muscles",
     ["facial_drooping", "difficulty_closing_eye", "drooling", "altered_taste"],
     ["ear_pain", "headache", "sensitivity_to_sound", "difficulty_eating", "tearing"],
     ["Seek medical attention promptly", "Protect unblinking eye", "Physical therapy for face", "Take prescribed steroids"], 2),

    # ─── DERMATOLOGICAL ───────────────────────────────────────────────────
    ("Eczema", "Chronic inflammatory skin condition",
     ["itchy_skin", "dry_skin", "red_patches", "skin_inflammation"],
     ["cracked_skin", "blisters", "swelling", "oozing", "thickened_skin"],
     ["Moisturize regularly", "Avoid harsh soaps", "Use prescribed topical steroids", "Identify and avoid triggers"], 2),

    ("Psoriasis", "Autoimmune skin condition with scaly patches",
     ["red_scaly_patches", "dry_cracked_skin", "itching", "burning_sensation"],
     ["thickened_nails", "joint_stiffness", "silvery_scales", "skin_pain"],
     ["Use prescribed topical treatments", "Moisturize frequently", "Avoid skin injury", "Limit alcohol consumption"], 2),

    ("Acne", "Skin condition with pimples and clogged pores",
     ["pimples", "blackheads", "whiteheads", "oily_skin"],
     ["face_redness", "skin_pain", "scarring", "cysts"],
     ["Wash face twice daily", "Avoid touching face", "Use non-comedogenic products", "Consult dermatologist for severe cases"], 1),

    ("Fungal Infection", "Skin infection caused by fungi",
     ["itchy_skin", "skin_rash", "redness", "peeling_skin"],
     ["circular_patches", "blisters", "cracked_skin", "burning_sensation", "discolored_nails"],
     ["Keep skin dry and clean", "Use antifungal medication", "Avoid sharing personal items", "Wear breathable fabrics"], 1),

    ("Impetigo", "Bacterial skin infection common in children",
     ["red_sores", "blisters", "honey_colored_crusts", "itching"],
     ["swollen_lymph_nodes", "skin_pain", "fever", "spreading_sores"],
     ["Complete antibiotic course", "Keep sores clean and covered", "Avoid touching sores", "Wash hands frequently"], 2),

    ("Cellulitis", "Bacterial infection of deep skin layers",
     ["skin_redness", "swelling", "warmth_in_affected_area", "pain"],
     ["fever", "chills", "blisters", "dimpled_skin", "fatigue"],
     ["Complete full antibiotic course", "Elevate affected area", "Keep wound clean", "Seek care if spreading"], 3),

    ("Vitiligo", "Loss of skin pigmentation in patches",
     ["white_patches_on_skin", "premature_graying_hair", "loss_of_color_inside_mouth"],
     ["sensitivity_to_sun", "itching_at_affected_area"],
     ["Use sunscreen regularly", "Consider phototherapy", "Use cosmetic camouflage", "Consult dermatologist"], 1),

    # ─── UROLOGICAL / RENAL ────────────────────────────────────────────────
    ("Urinary Tract Infection", "Bacterial infection of the urinary system",
     ["burning_urination", "frequent_urination", "cloudy_urine", "pelvic_pain"],
     ["strong_smelling_urine", "blood_in_urine", "fever", "lower_back_pain", "urgency"],
     ["Drink plenty of water", "Complete antibiotic course", "Urinate frequently", "Wipe front to back"], 2),

    ("Kidney Stones", "Hard mineral deposits in the kidneys",
     ["severe_flank_pain", "blood_in_urine", "nausea", "frequent_urination"],
     ["painful_urination", "vomiting", "fever", "chills", "cloudy_urine"],
     ["Drink plenty of water", "Limit sodium intake", "Take prescribed pain relief", "Follow up with urologist"], 3),

    ("Chronic Kidney Disease", "Progressive loss of kidney function",
     ["fatigue", "swollen_ankles", "decreased_urination", "shortness_of_breath"],
     ["nausea", "confusion", "chest_pain", "high_blood_pressure", "itchy_skin", "muscle_cramps"],
     ["Control blood pressure", "Manage blood sugar", "Limit protein intake", "Avoid nephrotoxic drugs"], 4),

    ("Kidney Failure", "Complete loss of kidney function",
     ["decreased_urination", "swelling_in_legs", "fatigue", "confusion"],
     ["nausea", "shortness_of_breath", "chest_pain", "seizures", "back_pain"],
     ["Seek immediate medical attention", "May require dialysis", "Follow strict diet", "Monitor fluid intake"], 4),

    # ─── MENTAL HEALTH ────────────────────────────────────────────────────
    ("Depression", "Persistent mood disorder affecting daily life",
     ["persistent_sadness", "loss_of_interest", "fatigue", "sleep_disturbances"],
     ["appetite_changes", "difficulty_concentrating", "feelings_of_worthlessness", "social_withdrawal", "body_aches"],
     ["Seek professional help", "Stay physically active", "Maintain social connections", "Follow treatment plan"], 3),

    ("Anxiety Disorder", "Excessive worry and fear impacting daily life",
     ["excessive_worry", "restlessness", "rapid_heartbeat", "muscle_tension"],
     ["difficulty_sleeping", "irritability", "difficulty_concentrating", "sweating", "trembling", "nausea"],
     ["Practice relaxation techniques", "Seek therapy (CBT)", "Exercise regularly", "Limit caffeine and alcohol"], 2),

    ("Panic Disorder", "Recurrent unexpected panic attacks",
     ["sudden_intense_fear", "chest_pain", "rapid_heartbeat", "shortness_of_breath"],
     ["sweating", "trembling", "nausea", "dizziness", "numbness", "feeling_of_unreality"],
     ["Learn controlled breathing", "Seek professional help", "Avoid known triggers", "Practice mindfulness"], 2),

    ("PTSD", "Mental health condition after traumatic experience",
     ["flashbacks", "nightmares", "severe_anxiety", "emotional_numbness"],
     ["difficulty_sleeping", "irritability", "difficulty_concentrating", "hypervigilance", "social_withdrawal"],
     ["Seek trauma-focused therapy", "Practice self-care", "Build support network", "Avoid alcohol and drugs"], 3),

    # ─── ALLERGIC ─────────────────────────────────────────────────────────
    ("Allergic Rhinitis", "Nasal allergy causing sneezing and congestion",
     ["sneezing", "runny_nose", "nasal_congestion", "itchy_eyes"],
     ["watery_eyes", "itchy_nose", "postnasal_drip", "fatigue", "cough"],
     ["Avoid allergens", "Use antihistamines", "Keep windows closed during pollen season", "Use air purifiers"], 1),

    ("Food Allergy", "Immune reaction to certain foods",
     ["hives", "swelling", "abdominal_pain", "nausea"],
     ["vomiting", "diarrhea", "itching", "difficulty_breathing", "dizziness", "anaphylaxis"],
     ["Identify and avoid allergens", "Carry epinephrine auto-injector", "Read food labels", "Inform restaurants about allergies"], 3),

    ("Drug Allergy", "Adverse immune reaction to medication",
     ["skin_rash", "hives", "itching", "fever"],
     ["swelling", "shortness_of_breath", "wheezing", "runny_nose", "watery_eyes", "anaphylaxis"],
     ["Inform doctors of all allergies", "Wear medical alert bracelet", "Carry epinephrine if prescribed", "Avoid known trigger medications"], 3),

    ("Anaphylaxis", "Severe life-threatening allergic reaction",
     ["difficulty_breathing", "rapid_pulse", "skin_rash", "nausea"],
     ["swelling_of_throat", "dizziness", "loss_of_consciousness", "vomiting", "low_blood_pressure"],
     ["Use epinephrine immediately", "Call emergency services", "Lie down with legs elevated", "Identify and avoid trigger"], 4),

    # ─── BLOOD / HEMATOLOGICAL ─────────────────────────────────────────────
    ("Anemia", "Insufficient red blood cells or hemoglobin",
     ["fatigue", "pale_skin", "shortness_of_breath", "dizziness"],
     ["cold_hands", "brittle_nails", "headache", "rapid_heartbeat", "chest_pain", "weakness"],
     ["Eat iron-rich foods", "Take iron supplements if prescribed", "Include Vitamin C in diet", "Get regular blood tests"], 2),

    ("Sickle Cell Disease", "Inherited blood disorder with abnormal hemoglobin",
     ["severe_pain_episodes", "fatigue", "swollen_hands_and_feet", "frequent_infections"],
     ["delayed_growth", "vision_problems", "jaundice", "shortness_of_breath"],
     ["Take prescribed medications", "Stay hydrated", "Avoid extreme temperatures", "Regular medical check-ups"], 4),

    ("Hemophilia", "Genetic disorder impairing blood clotting",
     ["excessive_bleeding", "easy_bruising", "joint_pain_and_swelling", "blood_in_urine"],
     ["prolonged_bleeding_from_cuts", "nosebleeds", "blood_in_stool", "irritability_in_infants"],
     ["Avoid contact sports", "Take clotting factor replacement", "Dental care with specialist", "Wear medical alert bracelet"], 4),

    ("Leukemia", "Cancer of blood-forming tissues",
     ["fatigue", "frequent_infections", "easy_bleeding_or_bruising", "weight_loss"],
     ["fever", "night_sweats", "bone_pain", "swollen_lymph_nodes", "petechiae"],
     ["Follow oncologist treatment plan", "Maintain hygiene to prevent infection", "Eat nutritious diet", "Get emotional support"], 4),

    ("Lymphoma", "Cancer of the lymphatic system",
     ["swollen_lymph_nodes", "fatigue", "weight_loss", "night_sweats"],
     ["fever", "itching", "shortness_of_breath", "cough", "loss_of_appetite"],
     ["Follow chemotherapy/radiation plan", "Maintain nutrition", "Rest adequately", "Regular follow-up scans"], 4),

    # ─── EYE & EAR ────────────────────────────────────────────────────────
    ("Conjunctivitis", "Inflammation of the eye lining (pink eye)",
     ["red_eyes", "itchy_eyes", "eye_discharge", "tearing"],
     ["gritty_feeling_in_eyes", "crusting_of_eyelids", "sensitivity_to_light", "swollen_eyelids"],
     ["Wash hands frequently", "Avoid touching eyes", "Use prescribed eye drops", "Replace eye cosmetics"], 1),

    ("Glaucoma", "Eye condition with optic nerve damage",
     ["gradual_vision_loss", "eye_pain", "blurred_vision", "halos_around_lights"],
     ["redness_in_eye", "headache", "nausea", "tunnel_vision"],
     ["Regular eye exams after 40", "Use prescribed eye drops", "Protect eyes from injury", "Monitor eye pressure"], 3),

    ("Cataracts", "Clouding of the eye lens",
     ["blurred_vision", "sensitivity_to_glare", "faded_colors", "difficulty_seeing_at_night"],
     ["double_vision", "frequent_prescription_changes", "halos_around_lights"],
     ["Wear sunglasses outdoors", "Use brighter lighting", "Regular eye exams", "Surgery when vision impaired"], 2),

    ("Otitis Media", "Middle ear infection",
     ["ear_pain", "fever", "difficulty_hearing", "ear_discharge"],
     ["irritability", "balance_problems", "difficulty_sleeping", "loss_of_appetite"],
     ["Complete antibiotic course", "Apply warm compress to ear", "Use pain relievers", "Keep ears dry"], 2),

    ("Tinnitus", "Perception of ringing or buzzing in ears",
     ["ringing_in_ears", "buzzing_sounds", "difficulty_concentrating", "difficulty_sleeping"],
     ["dizziness", "hearing_loss", "ear_fullness", "headache"],
     ["Avoid loud noises", "Use white noise machine", "Reduce caffeine", "Consult ENT specialist"], 1),

    # ─── REPRODUCTIVE / GYNECOLOGICAL ──────────────────────────────────────
    ("Polycystic Ovary Syndrome", "Hormonal disorder in women of reproductive age",
     ["irregular_periods", "excess_hair_growth", "acne", "weight_gain"],
     ["hair_thinning", "dark_skin_patches", "difficulty_conceiving", "pelvic_pain", "fatigue"],
     ["Maintain healthy weight", "Exercise regularly", "Take prescribed hormonal treatment", "Regular gynecological check-ups"], 2),

    ("Endometriosis", "Tissue similar to uterine lining grows outside uterus",
     ["pelvic_pain", "painful_periods", "pain_during_intercourse", "heavy_periods"],
     ["fatigue", "diarrhea", "constipation", "bloating", "nausea", "difficulty_conceiving"],
     ["Take prescribed pain medication", "Consider hormonal therapy", "Regular gynecological follow-up", "Surgery if severe"], 3),

    ("Preeclampsia", "High blood pressure during pregnancy",
     ["high_blood_pressure", "protein_in_urine", "severe_headache", "vision_changes"],
     ["upper_abdominal_pain", "nausea", "decreased_urination", "swelling_of_face", "shortness_of_breath"],
     ["Regular prenatal check-ups", "Monitor blood pressure at home", "Seek immediate care for symptoms", "Delivery may be necessary"], 4),

    # ─── PEDIATRIC ─────────────────────────────────────────────────────────
    ("Croup", "Viral infection causing barking cough in children",
     ["barking_cough", "hoarse_voice", "stridor", "difficulty_breathing"],
     ["fever", "runny_nose", "agitation", "retractions"],
     ["Use cool mist humidifier", "Keep child calm", "Seek emergency care for severe breathing difficulty", "Use prescribed steroids"], 2),

    ("Hand Foot and Mouth Disease", "Viral illness common in young children",
     ["fever", "mouth_sores", "skin_rash_on_hands_and_feet", "sore_throat"],
     ["loss_of_appetite", "irritability", "drooling", "malaise"],
     ["Practice good hygiene", "Disinfect surfaces", "Keep child hydrated", "Use pain relievers for discomfort"], 1),

    ("Whooping Cough", "Bacterial infection with severe coughing fits",
     ["severe_coughing_fits", "whooping_sound_when_breathing", "vomiting_after_coughing", "fatigue"],
     ["runny_nose", "low_grade_fever", "watery_eyes", "difficulty_breathing_in_infants"],
     ["Get DTaP/Tdap vaccine", "Complete antibiotic course", "Keep away from infants", "Rest and hydrate"], 3),

    # ─── AUTOIMMUNE ────────────────────────────────────────────────────────
    ("Lupus", "Chronic autoimmune disease affecting multiple organs",
     ["butterfly_facial_rash", "joint_pain", "fatigue", "fever"],
     ["photosensitivity", "hair_loss", "mouth_ulcers", "kidney_problems", "chest_pain", "anemia"],
     ["Avoid sun exposure", "Take prescribed immunosuppressants", "Regular medical monitoring", "Manage stress"], 3),

    ("Multiple Sclerosis", "Autoimmune disease affecting the nervous system",
     ["numbness_or_tingling", "vision_problems", "muscle_weakness", "balance_problems"],
     ["fatigue", "dizziness", "pain", "cognitive_difficulties", "bladder_problems", "spasticity"],
     ["Follow prescribed disease-modifying therapy", "Physical therapy", "Manage fatigue", "Regular neurological check-ups"], 4),

    ("Type 1 Diabetes", "Autoimmune destruction of insulin-producing cells",
     ["frequent_urination", "excessive_thirst", "unexplained_weight_loss", "fatigue"],
     ["blurred_vision", "slow_healing_wounds", "tingling_in_hands", "irritability"],
     ["Take insulin as prescribed", "Monitor blood glucose", "Follow diabetic diet", "Regular exercise"], 3),

    # ─── NUTRITIONAL DEFICIENCIES ──────────────────────────────────────────
    ("Vitamin D Deficiency", "Insufficient vitamin D levels",
     ["bone_pain", "muscle_weakness", "fatigue", "depression"],
     ["frequent_illness", "slow_wound_healing", "hair_loss", "back_pain"],
     ["Get regular sun exposure", "Take vitamin D supplements", "Eat fortified foods", "Get blood test for levels"], 1),

    ("Iron Deficiency", "Insufficient iron for red blood cell production",
     ["fatigue", "pale_skin", "shortness_of_breath", "brittle_nails"],
     ["dizziness", "cold_hands_and_feet", "tongue_swelling", "cravings_for_non_food_items", "headache"],
     ["Eat iron-rich foods", "Take iron supplements", "Include vitamin C for absorption", "Regular blood tests"], 2),

    ("Vitamin B12 Deficiency", "Insufficient B12 for nerve and blood cell health",
     ["fatigue", "weakness", "numbness_or_tingling", "balance_problems"],
     ["pale_skin", "glossy_tongue", "mouth_ulcers", "vision_problems", "mood_changes", "memory_problems"],
     ["Take B12 supplements or injections", "Eat B12-rich foods", "Regular blood tests", "Consult doctor about absorption issues"], 2),

    ("Scurvy", "Vitamin C deficiency",
     ["bleeding_gums", "fatigue", "joint_pain", "skin_bruising"],
     ["poor_wound_healing", "dry_skin", "loose_teeth", "anemia", "depression"],
     ["Eat citrus fruits and vegetables", "Take vitamin C supplements", "Maintain balanced diet", "Seek medical treatment"], 2),

    # ─── DENTAL / ORAL ────────────────────────────────────────────────────
    ("Dental Abscess", "Bacterial infection forming pus in tooth",
     ["severe_toothache", "swollen_gums", "fever", "sensitivity_to_hot_and_cold"],
     ["bad_breath", "bitter_taste", "jaw_pain", "difficulty_opening_mouth", "swollen_lymph_nodes"],
     ["See dentist immediately", "Rinse with salt water", "Take prescribed antibiotics", "Do not delay treatment"], 3),

    ("Gingivitis", "Early-stage gum disease",
     ["swollen_gums", "bleeding_gums", "bad_breath", "tender_gums"],
     ["receding_gums", "red_gums", "pain_while_brushing"],
     ["Brush teeth twice daily", "Floss daily", "Regular dental check-ups", "Use antiseptic mouthwash"], 1),

    # ─── ADDITIONAL COMMON CONDITIONS ──────────────────────────────────────
    ("Vertigo", "Sensation of spinning dizziness",
     ["dizziness", "spinning_sensation", "nausea", "balance_problems"],
     ["vomiting", "headache", "ringing_in_ears", "sweating", "abnormal_eye_movements"],
     ["Avoid sudden head movements", "Sit or lie down when dizzy", "Epley maneuver may help", "Consult ENT specialist"], 2),

    ("Sciatica", "Pain radiating along the sciatic nerve",
     ["lower_back_pain", "leg_pain", "numbness_in_leg", "tingling_in_foot"],
     ["muscle_weakness", "difficulty_sitting", "shooting_pain", "hip_pain"],
     ["Physical therapy exercises", "Apply hot/cold packs", "Avoid prolonged sitting", "Take prescribed pain relief"], 2),

    ("Carpal Tunnel Syndrome", "Compressed nerve in the wrist",
     ["hand_numbness", "tingling_in_fingers", "weakness_in_hand", "wrist_pain"],
     ["dropping_objects", "pain_at_night", "swollen_fingers", "difficulty_gripping"],
     ["Wear wrist splint", "Take breaks from repetitive tasks", "Ergonomic workspace setup", "Consider surgery if severe"], 2),

    ("Hernia", "Organ pushing through weakness in muscle wall",
     ["visible_bulge", "pain_at_bulge_site", "heavy_feeling_in_abdomen", "discomfort_when_bending"],
     ["burning_sensation", "nausea", "vomiting", "constipation"],
     ["Avoid heavy lifting", "Maintain healthy weight", "Surgical repair may be needed", "Seek care if pain increases"], 2),

    ("Gallbladder Disease", "Inflammation or infection of the gallbladder",
     ["upper_abdominal_pain", "nausea", "vomiting", "fever"],
     ["bloating", "indigestion", "clay_colored_stool", "jaundice", "pain_after_eating"],
     ["Low-fat diet", "Maintain healthy weight", "Seek medical care for severe pain", "Surgery may be needed"], 3),

    ("Prostatitis", "Inflammation of the prostate gland",
     ["pelvic_pain", "painful_urination", "frequent_urination", "difficulty_urinating"],
     ["fever", "chills", "lower_back_pain", "blood_in_urine", "painful_ejaculation"],
     ["Complete antibiotic course", "Drink plenty of water", "Warm sitz baths", "Avoid caffeine and alcohol"], 2),

    ("Benign Prostatic Hyperplasia", "Enlarged prostate in older men",
     ["frequent_urination", "difficulty_starting_urination", "weak_urine_stream", "urgency"],
     ["nocturia", "incomplete_bladder_emptying", "straining_to_urinate", "dribbling"],
     ["Regular prostate exams", "Take prescribed medications", "Limit fluid before bedtime", "Exercise regularly"], 2),

    ("Hemorrhoids", "Swollen veins in the rectal area",
     ["rectal_bleeding", "itching_around_anus", "pain_during_bowel_movement", "swelling_around_anus"],
     ["discomfort", "mucus_discharge", "lump_near_anus"],
     ["Eat high-fiber diet", "Drink plenty of water", "Avoid straining", "Use prescribed topical treatments"], 1),

    ("Varicose Veins", "Enlarged, twisted veins, usually in legs",
     ["visible_swollen_veins", "leg_pain", "heaviness_in_legs", "swollen_ankles"],
     ["itching_around_veins", "muscle_cramps", "skin_discoloration", "restless_legs"],
     ["Exercise regularly", "Elevate legs when resting", "Wear compression stockings", "Avoid prolonged standing"], 1),

    ("Deep Vein Thrombosis", "Blood clot in a deep vein, usually in legs",
     ["leg_swelling", "leg_pain", "warmth_in_leg", "redness_in_leg"],
     ["skin_discoloration", "heaviness_in_leg", "visible_surface_veins"],
     ["Seek urgent medical care", "Take prescribed blood thinners", "Move regularly during travel", "Wear compression stockings"], 4),

    ("Peripheral Neuropathy", "Nerve damage in hands and feet",
     ["numbness_in_extremities", "tingling_sensation", "burning_pain", "muscle_weakness"],
     ["sensitivity_to_touch", "lack_of_coordination", "sharp_pain", "heat_intolerance"],
     ["Manage underlying cause (diabetes etc.)", "Take prescribed pain medication", "Foot care to prevent injury", "Physical therapy"], 2),

    ("Chronic Fatigue Syndrome", "Extreme fatigue not improved by rest",
     ["severe_fatigue", "unrefreshing_sleep", "cognitive_difficulties", "muscle_pain"],
     ["headache", "sore_throat", "joint_pain", "dizziness", "depression"],
     ["Pace activities carefully", "Improve sleep hygiene", "Gentle exercise program", "Seek specialist care"], 2),

    ("Pneumothorax", "Collapsed lung",
     ["sudden_chest_pain", "shortness_of_breath", "rapid_heartbeat", "fatigue"],
     ["dry_cough", "bluish_skin", "anxiety", "shallow_breathing"],
     ["Seek emergency medical care", "Chest tube may be needed", "Avoid smoking", "Follow-up chest X-rays"], 4),

    ("Pleurisy", "Inflammation of the lung lining",
     ["sharp_chest_pain_when_breathing", "shortness_of_breath", "cough", "fever"],
     ["shoulder_pain", "shallow_breathing", "fatigue", "weight_loss"],
     ["Treat underlying cause", "Take prescribed anti-inflammatory medication", "Rest and avoid strenuous activity", "Follow up with doctor"], 2),

    ("Sepsis", "Life-threatening response to infection",
     ["high_fever", "rapid_heartbeat", "rapid_breathing", "confusion"],
     ["low_blood_pressure", "decreased_urination", "skin_discoloration", "chills", "extreme_pain"],
     ["Seek emergency medical care immediately", "IV antibiotics needed", "ICU monitoring may be required", "Early treatment is critical"], 4),

    ("Tetanus", "Bacterial infection causing muscle spasms",
     ["jaw_stiffness", "muscle_spasms", "difficulty_swallowing", "fever"],
     ["sweating", "rapid_heartbeat", "high_blood_pressure", "headache"],
     ["Get tetanus booster every 10 years", "Clean wounds properly", "Seek medical care for deep wounds", "Complete vaccination series"], 4),

    # ─── TROPICAL / ENDEMIC (India-relevant) ─────────────────────────
    ("Chikungunya", "Viral disease transmitted by Aedes mosquitoes causing joint pain",
     ["high_fever", "severe_joint_pain", "skin_rash", "headache"],
     ["muscle_pain", "fatigue", "nausea", "joint_swelling", "eye_pain"],
     ["Use mosquito repellent", "Rest adequately", "Stay hydrated", "Take pain relievers as advised"], 3),

    ("Japanese Encephalitis", "Viral brain infection spread by mosquitoes",
     ["high_fever", "headache", "stiff_neck", "confusion"],
     ["seizures", "vomiting", "fatigue", "paralysis", "disorientation"],
     ["Get JE vaccine", "Use mosquito nets", "Avoid outdoor exposure at dusk", "Seek emergency care if symptomatic"], 4),

    ("Leptospirosis", "Bacterial infection from contaminated water or animal urine",
     ["high_fever", "headache", "muscle_pain", "chills"],
     ["vomiting", "jaundice", "red_eyes", "abdominal_pain", "skin_rash", "diarrhea"],
     ["Avoid wading in floodwater", "Wear protective footwear", "Prophylactic antibiotics if exposed", "Seek medical care early"], 3),

    ("Kala Azar", "Visceral leishmaniasis transmitted by sandfly bites",
     ["prolonged_fever", "weight_loss", "fatigue", "enlarged_spleen"],
     ["pale_skin", "night_sweats", "abdominal_swelling", "weakness", "loss_of_appetite"],
     ["Use insecticide-treated nets", "Indoor residual spraying", "Complete treatment course", "Report cases to health authorities"], 4),

    ("Filariasis", "Parasitic disease causing lymphatic system damage",
     ["swollen_legs", "fever", "swelling", "skin_thickening"],
     ["pain_in_limbs", "chills", "enlarged_lymph_nodes", "fatigue"],
     ["Take preventive medication (DEC)", "Maintain limb hygiene", "Elevate affected limbs", "Use mosquito nets"], 3),

    ("Scrub Typhus", "Rickettsial disease transmitted by chigger mites",
     ["high_fever", "headache", "body_aches", "skin_rash"],
     ["swollen_lymph_nodes", "eschar_at_bite_site", "cough", "fatigue", "confusion"],
     ["Avoid bushy areas", "Use insect repellent", "Wear protective clothing", "Seek early antibiotic treatment"], 3),

    ("Amoebiasis", "Parasitic infection of the intestines by Entamoeba",
     ["diarrhea", "abdominal_pain", "bloody_stool", "nausea"],
     ["fever", "fatigue", "weight_loss", "bloating", "gas"],
     ["Drink boiled water", "Wash fruits and vegetables", "Maintain hand hygiene", "Complete antiparasitic course"], 2),

    ("Hookworm Infection", "Intestinal parasite entering through skin",
     ["abdominal_pain", "diarrhea", "fatigue", "anemia"],
     ["weight_loss", "loss_of_appetite", "itchy_skin", "nausea", "pale_skin"],
     ["Wear shoes outdoors", "Maintain sanitation", "Take deworming medication", "Eat iron-rich foods"], 2),

    ("Ascariasis", "Roundworm infection of the intestines",
     ["abdominal_pain", "nausea", "diarrhea", "weight_loss"],
     ["cough", "vomiting", "bloating", "visible_worms_in_stool", "loss_of_appetite"],
     ["Maintain hand hygiene", "Wash vegetables thoroughly", "Take prescribed deworming tablets", "Improve sanitation"], 2),

    ("Tapeworm Infection", "Intestinal infection from contaminated undercooked meat",
     ["abdominal_pain", "nausea", "weight_loss", "diarrhea"],
     ["loss_of_appetite", "weakness", "fatigue", "visible_worm_segments_in_stool"],
     ["Cook meat thoroughly", "Maintain hand hygiene", "Take anti-parasitic medication", "Regular deworming"], 2),

    ("Zika Virus", "Mosquito-borne viral infection",
     ["low_grade_fever", "skin_rash", "joint_pain", "red_eyes"],
     ["headache", "muscle_pain", "fatigue", "itching"],
     ["Use mosquito repellent", "Eliminate standing water", "Protect pregnant women from exposure", "Rest and hydrate"], 2),

    ("Yellow Fever", "Viral hemorrhagic disease spread by mosquitoes",
     ["high_fever", "jaundice", "headache", "muscle_pain"],
     ["nausea", "vomiting", "fatigue", "bleeding", "dark_urine"],
     ["Get yellow fever vaccine before travel", "Use mosquito repellent", "Seek immediate care if symptomatic", "Avoid mosquito bites"], 4),

    ("Plague", "Severe bacterial infection caused by Yersinia pestis",
     ["high_fever", "chills", "swollen_lymph_nodes", "headache"],
     ["weakness", "nausea", "vomiting", "bloody_cough", "chest_pain"],
     ["Avoid contact with rodents", "Use flea repellent", "Seek immediate medical care", "Take prophylactic antibiotics if exposed"], 4),

    ("Anthrax", "Bacterial infection from Bacillus anthracis spores",
     ["skin_sore_with_black_center", "fever", "chest_pain", "shortness_of_breath"],
     ["chills", "nausea", "vomiting", "body_aches", "headache", "confusion"],
     ["Avoid contact with infected animals", "Vaccination for high-risk workers", "Seek immediate medical care", "Take prescribed antibiotics"], 4),

    # ─── LIVER DISEASES ──────────────────────────────────────────────
    ("Alcoholic Liver Disease", "Liver damage from chronic alcohol consumption",
     ["jaundice", "abdominal_pain", "fatigue", "nausea"],
     ["swollen_abdomen", "loss_of_appetite", "weight_loss", "dark_urine", "vomiting"],
     ["Stop alcohol consumption", "Follow a balanced diet", "Take prescribed medications", "Regular liver function tests"], 3),

    ("Fatty Liver Disease", "Non-alcoholic fat accumulation in the liver",
     ["fatigue", "upper_abdominal_pain", "weight_gain", "nausea"],
     ["bloating", "weakness", "jaundice", "dark_urine", "loss_of_appetite"],
     ["Lose weight gradually", "Exercise regularly", "Avoid sugary foods", "Regular liver check-ups"], 2),

    ("Liver Cirrhosis", "Severe scarring of the liver from chronic damage",
     ["jaundice", "fatigue", "swollen_abdomen", "easy_bleeding_or_bruising"],
     ["nausea", "weight_loss", "confusion", "itchy_skin", "dark_urine", "swollen_legs"],
     ["Avoid alcohol completely", "Low-sodium diet", "Take prescribed diuretics", "Regular medical monitoring"], 4),

    ("Liver Cancer", "Malignant tumor in the liver",
     ["weight_loss", "upper_abdominal_pain", "jaundice", "fatigue"],
     ["loss_of_appetite", "nausea", "swollen_abdomen", "easy_bleeding_or_bruising", "fever"],
     ["Regular screening for high-risk patients", "Follow oncologist's treatment plan", "Maintain nutrition", "Palliative care if advanced"], 4),

    # ─── CANCERS ─────────────────────────────────────────────────────
    ("Breast Cancer", "Malignant tumor in breast tissue",
     ["breast_lump", "change_in_breast_shape", "skin_dimpling", "nipple_discharge"],
     ["breast_pain", "swollen_lymph_nodes", "redness_on_breast", "nipple_retraction"],
     ["Regular self-examination", "Annual mammogram after 40", "Follow oncologist's plan", "Genetic counseling if family history"], 4),

    ("Lung Cancer", "Malignant tumor in the lungs",
     ["chronic_cough", "coughing_blood", "shortness_of_breath", "chest_pain"],
     ["weight_loss", "fatigue", "hoarse_voice", "wheezing", "recurrent_infections"],
     ["Stop smoking immediately", "Avoid secondhand smoke", "Follow oncologist's plan", "Low-dose CT screening if high-risk"], 4),

    ("Colorectal Cancer", "Cancer of the colon or rectum",
     ["rectal_bleeding", "change_in_bowel_habits", "abdominal_pain", "weight_loss"],
     ["fatigue", "bloating", "anemia", "narrow_stools", "constipation"],
     ["Regular colonoscopy after 45", "High-fiber diet", "Follow treatment plan", "Report blood in stool immediately"], 4),

    ("Cervical Cancer", "Cancer of the cervix in women",
     ["abnormal_vaginal_bleeding", "pelvic_pain", "pain_during_intercourse", "unusual_vaginal_discharge"],
     ["fatigue", "weight_loss", "leg_swelling", "back_pain"],
     ["Get HPV vaccine", "Regular Pap smear screening", "Follow gynecologist's treatment plan", "Practice safe sex"], 4),

    ("Prostate Cancer", "Malignant growth in the prostate gland",
     ["difficulty_urinating", "weak_urine_stream", "blood_in_urine", "pelvic_pain"],
     ["bone_pain", "weight_loss", "fatigue", "frequent_urination", "erectile_dysfunction"],
     ["Regular PSA testing after 50", "Follow urologist's plan", "Healthy diet with less red meat", "Exercise regularly"], 4),

    ("Stomach Cancer", "Malignant tumor in the stomach lining",
     ["upper_abdominal_pain", "nausea", "weight_loss", "loss_of_appetite"],
     ["bloating", "heartburn", "vomiting", "blood_in_stool", "fatigue", "early_satiety"],
     ["H. pylori treatment if positive", "Follow oncologist's plan", "Eat frequent small meals", "Regular endoscopy if high-risk"], 4),

    ("Pancreatic Cancer", "Malignant tumor in the pancreas",
     ["jaundice", "upper_abdominal_pain", "weight_loss", "loss_of_appetite"],
     ["back_pain", "nausea", "dark_urine", "light_colored_stool", "fatigue", "new_onset_diabetes"],
     ["Avoid smoking", "Maintain healthy weight", "Follow oncologist's plan", "Palliative care for advanced cases"], 4),

    ("Bladder Cancer", "Malignant tumor in the urinary bladder",
     ["blood_in_urine", "frequent_urination", "painful_urination", "pelvic_pain"],
     ["back_pain", "weight_loss", "fatigue", "urgency"],
     ["Avoid smoking", "Drink plenty of water", "Follow urologist's plan", "Regular cystoscopy for monitoring"], 4),

    ("Thyroid Cancer", "Malignant growth in the thyroid gland",
     ["neck_lump", "difficulty_swallowing", "hoarse_voice", "neck_pain"],
     ["swollen_lymph_nodes", "cough", "throat_tightness", "weight_changes"],
     ["Regular thyroid check-ups", "Follow endocrinologist's plan", "Thyroid function monitoring", "Take prescribed medications"], 3),

    ("Oral Cancer", "Cancer of the mouth, tongue, or throat",
     ["mouth_sores_that_dont_heal", "mouth_pain", "difficulty_swallowing", "lump_in_neck"],
     ["white_patches_in_mouth", "loose_teeth", "jaw_pain", "ear_pain", "weight_loss"],
     ["Avoid tobacco and alcohol", "Regular dental check-ups", "Follow ENT specialist's plan", "HPV vaccination"], 4),

    ("Skin Cancer", "Malignant tumor of the skin",
     ["new_or_changing_mole", "skin_lesion_that_doesnt_heal", "asymmetric_skin_spot", "irregular_borders_on_mole"],
     ["itchy_skin", "bleeding_from_mole", "skin_discoloration", "skin_pain"],
     ["Use sunscreen daily", "Avoid excessive sun exposure", "Regular skin checks", "Consult dermatologist for suspicious moles"], 3),

    # ─── MORE ENDOCRINE ──────────────────────────────────────────────
    ("Cushing Syndrome", "Excessive cortisol production",
     ["weight_gain", "moon_face", "stretch_marks", "fatigue"],
     ["high_blood_pressure", "muscle_weakness", "depression", "acne", "slow_healing_wounds"],
     ["Follow endocrinologist's plan", "Reduce corticosteroid use gradually", "Surgery if tumor found", "Regular cortisol monitoring"], 3),

    ("Addison Disease", "Insufficient adrenal hormone production",
     ["fatigue", "weight_loss", "dark_skin_patches", "low_blood_pressure"],
     ["nausea", "vomiting", "abdominal_pain", "muscle_weakness", "dizziness", "salt_craving"],
     ["Take hormone replacement therapy", "Carry emergency steroid injection", "Increase salt intake", "Regular endocrine check-ups"], 3),

    ("Pheochromocytoma", "Adrenal gland tumor causing hormone surges",
     ["high_blood_pressure", "rapid_heartbeat", "headache", "sweating"],
     ["anxiety", "tremor", "pale_skin", "chest_pain", "nausea", "weight_loss"],
     ["Follow surgical plan", "Take prescribed alpha-blockers", "Regular catecholamine monitoring", "Genetic testing if familial"], 4),

    ("Acromegaly", "Excess growth hormone in adults",
     ["enlarged_hands_and_feet", "facial_feature_changes", "joint_pain", "headache"],
     ["excessive_sweating", "fatigue", "vision_problems", "deep_voice", "snoring"],
     ["Follow endocrinologist's plan", "Surgery or radiation for pituitary tumor", "Take prescribed medications", "Regular GH monitoring"], 3),

    ("Hyperparathyroidism", "Overactive parathyroid glands",
     ["bone_pain", "kidney_stones", "fatigue", "depression"],
     ["nausea", "frequent_urination", "abdominal_pain", "muscle_weakness", "confusion"],
     ["Surgery if symptomatic", "Stay well hydrated", "Regular calcium monitoring", "Follow endocrinologist's plan"], 2),

    ("Thyroiditis", "Inflammation of the thyroid gland",
     ["neck_pain", "fever", "fatigue", "thyroid_tenderness"],
     ["sore_throat", "difficulty_swallowing", "anxiety", "rapid_heartbeat", "weight_changes"],
     ["Take anti-inflammatory medication", "Rest adequately", "Regular thyroid function tests", "Follow endocrinologist's plan"], 2),

    # ─── ORTHOPEDIC / BONE ───────────────────────────────────────────
    ("Spondylosis", "Degenerative spine condition",
     ["back_pain", "neck_stiffness", "headache", "numbness_in_extremities"],
     ["muscle_weakness", "difficulty_walking", "tingling_in_hands", "reduced_mobility"],
     ["Physical therapy", "Maintain good posture", "Regular exercise", "Take prescribed pain relief"], 2),

    ("Scoliosis", "Abnormal lateral curvature of the spine",
     ["back_pain", "uneven_shoulders", "uneven_waist", "leaning_to_one_side"],
     ["fatigue", "shortness_of_breath", "reduced_mobility"],
     ["Physical therapy", "Bracing if growing", "Surgery for severe curves", "Regular monitoring of curve progression"], 2),

    ("Frozen Shoulder", "Adhesive capsulitis causing shoulder stiffness",
     ["shoulder_pain", "shoulder_stiffness", "reduced_mobility", "difficulty_reaching"],
     ["pain_at_night", "muscle_weakness"],
     ["Physical therapy exercises", "Apply hot and cold packs", "Take prescribed anti-inflammatory medication", "Steroid injections if severe"], 2),

    ("Tennis Elbow", "Lateral epicondylitis from repetitive arm use",
     ["elbow_pain", "weak_grip_strength", "pain_when_lifting", "forearm_pain"],
     ["stiffness_in_morning", "tenderness_at_elbow"],
     ["Rest the affected arm", "Ice the area", "Use elbow brace", "Physical therapy"], 1),

    ("Plantar Fasciitis", "Heel pain from inflamed plantar fascia",
     ["heel_pain", "foot_pain_in_morning", "pain_after_standing", "stiffness_in_foot"],
     ["swelling_at_heel", "difficulty_walking"],
     ["Stretch calf muscles", "Wear supportive shoes", "Use orthotic inserts", "Apply ice to heel"], 1),

    ("Bursitis", "Inflammation of fluid-filled sacs near joints",
     ["joint_pain", "swelling", "warmth_in_affected_area", "stiffness"],
     ["redness", "pain_with_movement", "tenderness"],
     ["Rest the affected joint", "Apply ice", "Take anti-inflammatory medication", "Physical therapy"], 1),

    ("Tendinitis", "Inflammation of a tendon from overuse",
     ["pain_at_tendon", "swelling", "stiffness", "weakness_in_area"],
     ["tenderness", "crackling_sensation", "reduced_mobility"],
     ["Rest the affected area", "Apply ice", "Gentle stretching", "Take prescribed anti-inflammatory medication"], 1),

    ("Osteomyelitis", "Bone infection from bacteria",
     ["bone_pain", "fever", "swelling", "redness"],
     ["fatigue", "chills", "warmth_in_affected_area", "limited_mobility", "drainage_from_near_bone"],
     ["Complete long-term antibiotics", "Surgery if needed", "Wound care", "Regular follow-up with orthopedist"], 3),

    ("Rickets", "Bone softening in children from vitamin D deficiency",
     ["bone_pain", "muscle_weakness", "delayed_growth", "bowed_legs"],
     ["dental_problems", "bone_fractures", "wide_wrists", "skull_softening"],
     ["Vitamin D supplementation", "Adequate sun exposure", "Calcium-rich diet", "Regular pediatric check-ups"], 2),

    # ─── ENT (Ear, Nose, Throat) ─────────────────────────────────────
    ("Pharyngitis", "Inflammation of the pharynx causing sore throat",
     ["sore_throat", "difficulty_swallowing", "fever", "headache"],
     ["swollen_lymph_nodes", "red_throat", "hoarse_voice", "cough", "runny_nose"],
     ["Gargle with warm salt water", "Stay hydrated", "Take prescribed antibiotics if bacterial", "Rest voice"], 1),

    ("Tonsillitis", "Infection of the tonsils",
     ["sore_throat", "difficulty_swallowing", "fever", "swollen_tonsils"],
     ["bad_breath", "ear_pain", "headache", "stiff_neck", "swollen_lymph_nodes"],
     ["Rest and hydrate", "Take prescribed antibiotics", "Warm salt water gargles", "Surgery if recurrent"], 2),

    ("Laryngitis", "Inflammation of the voice box",
     ["hoarse_voice", "sore_throat", "dry_cough", "throat_tickle"],
     ["difficulty_speaking", "loss_of_voice", "fever", "difficulty_swallowing"],
     ["Rest your voice", "Stay hydrated", "Avoid whispering", "Humidify the air"], 1),

    ("Deviated Nasal Septum", "Crooked nasal septum causing breathing issues",
     ["nasal_congestion", "difficulty_breathing_through_nose", "nosebleeds", "facial_pain"],
     ["headache", "snoring", "recurrent_sinus_infections", "postnasal_drip"],
     ["Nasal decongestants", "Nasal steroid spray", "Septoplasty surgery if severe", "Nasal saline irrigation"], 1),

    ("Nasal Polyps", "Noncancerous growths in nasal passages",
     ["nasal_congestion", "runny_nose", "reduced_smell", "facial_pain"],
     ["headache", "snoring", "postnasal_drip", "itchy_eyes"],
     ["Nasal corticosteroid sprays", "Oral steroids short-term", "Surgery if polyps are large", "Treat underlying allergies"], 1),

    ("Meniere Disease", "Inner ear disorder causing vertigo and hearing loss",
     ["dizziness", "ringing_in_ears", "hearing_loss", "ear_fullness"],
     ["nausea", "vomiting", "balance_problems", "headache"],
     ["Low-sodium diet", "Take prescribed diuretics", "Avoid caffeine and alcohol", "Vestibular rehabilitation therapy"], 2),

    ("Acoustic Neuroma", "Benign tumor on the hearing nerve",
     ["hearing_loss", "ringing_in_ears", "balance_problems", "dizziness"],
     ["facial_numbness", "headache", "difficulty_swallowing", "facial_weakness"],
     ["Regular MRI monitoring", "Surgery or radiation if growing", "Hearing aids if needed", "Follow neurosurgeon's plan"], 3),

    ("Peritonsillar Abscess", "Pus collection near the tonsils",
     ["severe_sore_throat", "difficulty_swallowing", "fever", "drooling"],
     ["swollen_lymph_nodes", "ear_pain", "muffled_voice", "jaw_stiffness", "headache"],
     ["Seek emergency drainage", "Take prescribed antibiotics", "Pain management", "Tonsillectomy may be recommended"], 3),

    # ─── INFECTIOUS (Additional) ─────────────────────────────────────
    ("Infectious Mononucleosis", "EBV viral infection (mono/kissing disease)",
     ["fatigue", "sore_throat", "fever", "swollen_lymph_nodes"],
     ["headache", "skin_rash", "swollen_spleen", "muscle_pain", "loss_of_appetite"],
     ["Rest adequately", "Stay hydrated", "Avoid contact sports", "Take pain relievers"], 2),

    ("Scarlet Fever", "Bacterial infection with distinctive red rash",
     ["high_fever", "sore_throat", "skin_rash", "red_tongue"],
     ["headache", "nausea", "vomiting", "body_aches", "swollen_lymph_nodes"],
     ["Complete antibiotic course", "Rest and hydrate", "Cool compresses for rash", "Good hygiene to prevent spread"], 2),

    ("Diphtheria", "Bacterial infection of nose and throat",
     ["sore_throat", "fever", "swollen_lymph_nodes", "difficulty_breathing"],
     ["hoarse_voice", "drooling", "skin_rash", "malaise", "blue_skin"],
     ["Get DPT vaccination", "Seek immediate medical care", "Complete antitoxin treatment", "Isolate to prevent spread"], 4),

    ("Pertussis", "Whooping cough from Bordetella pertussis bacteria",
     ["severe_coughing_fits", "whooping_sound_when_breathing", "vomiting_after_coughing", "fatigue"],
     ["runny_nose", "low_grade_fever", "watery_eyes", "difficulty_breathing"],
     ["Get DTaP/Tdap vaccine", "Complete antibiotic course", "Keep away from infants", "Rest and hydrate"], 3),

    ("Botulism", "Serious illness from botulinum toxin",
     ["difficulty_swallowing", "double_vision", "muscle_weakness", "difficulty_speaking"],
     ["drooping_eyelids", "difficulty_breathing", "nausea", "vomiting", "paralysis"],
     ["Seek emergency medical care", "Antitoxin treatment", "Avoid improperly canned foods", "Respiratory support if needed"], 4),

    ("Lyme Disease", "Tick-borne bacterial infection",
     ["skin_rash", "fever", "headache", "fatigue"],
     ["joint_pain", "muscle_pain", "stiff_neck", "swollen_lymph_nodes", "chills"],
     ["Remove ticks promptly", "Use tick repellent outdoors", "Complete antibiotic course", "Check for ticks after outdoor activities"], 2),

    ("Rocky Mountain Spotted Fever", "Tick-borne rickettsial infection",
     ["high_fever", "headache", "skin_rash", "muscle_pain"],
     ["nausea", "vomiting", "abdominal_pain", "joint_pain", "red_eyes"],
     ["Use tick repellent", "Check for ticks after being outdoors", "Seek early antibiotic treatment", "Wear protective clothing in wooded areas"], 3),

    ("Hantavirus Infection", "Viral infection from rodent exposure",
     ["fever", "muscle_pain", "fatigue", "shortness_of_breath"],
     ["headache", "dizziness", "chills", "nausea", "vomiting", "abdominal_pain"],
     ["Avoid contact with rodents", "Seal holes in homes", "Clean rodent-infested areas safely", "Seek emergency care for breathing difficulty"], 4),

    ("Toxoplasmosis", "Parasitic infection from Toxoplasma gondii",
     ["swollen_lymph_nodes", "muscle_pain", "fever", "fatigue"],
     ["headache", "sore_throat", "blurred_vision", "confusion"],
     ["Cook meat thoroughly", "Wash hands after handling cats", "Avoid cat litter if pregnant", "Take prescribed antiparasitic medication"], 2),

    ("Brucellosis", "Bacterial infection from animal contact or unpasteurized dairy",
     ["fever", "joint_pain", "fatigue", "sweating"],
     ["headache", "back_pain", "loss_of_appetite", "weight_loss", "muscle_pain"],
     ["Avoid unpasteurized dairy", "Wear protective gear around animals", "Complete antibiotic course", "Regular follow-up testing"], 2),

    ("Leishmaniasis Cutaneous", "Skin sores from sandfly-transmitted parasite",
     ["skin_sores", "skin_ulcers", "skin_nodules", "scabbing"],
     ["swollen_lymph_nodes", "secondary_infection_of_sore"],
     ["Protect against sandfly bites", "Treat with prescribed antimonials", "Cover sores to prevent secondary infection", "Follow dermatologist's plan"], 2),

    ("Leprosy", "Chronic bacterial infection affecting skin and nerves",
     ["skin_patches_with_numbness", "muscle_weakness", "numbness_in_extremities", "dry_skin"],
     ["eye_problems", "nosebleeds", "skin_ulcers", "nerve_thickening"],
     ["Complete multi-drug therapy", "Regular skin checks", "Prevent injuries to numb areas", "Rehabilitation services"], 3),

    # ─── GASTRO / DIGESTIVE (Additional) ─────────────────────────────
    ("Ulcerative Colitis", "Chronic inflammation of the large intestine lining",
     ["bloody_diarrhea", "abdominal_pain", "urgency", "rectal_bleeding"],
     ["fatigue", "weight_loss", "fever", "nausea", "joint_pain"],
     ["Follow prescribed medication", "Low-residue diet during flares", "Manage stress", "Regular colonoscopy screenings"], 3),

    ("Diverticulitis", "Inflammation of pouches in the colon wall",
     ["lower_abdominal_pain", "fever", "nausea", "change_in_bowel_habits"],
     ["bloating", "constipation", "vomiting", "rectal_bleeding"],
     ["High-fiber diet when not acute", "Antibiotics for acute episodes", "Liquid diet during flare", "Surgery if recurrent or complicated"], 2),

    ("Pancreatitis", "Inflammation of the pancreas",
     ["upper_abdominal_pain", "nausea", "vomiting", "fever"],
     ["rapid_heartbeat", "abdominal_tenderness", "back_pain", "bloating", "indigestion"],
     ["Avoid alcohol", "Low-fat diet", "Fasting may be needed short-term", "Complete prescribed treatment"], 3),

    ("Cirrhosis", "Late-stage liver scarring from chronic liver disease",
     ["jaundice", "fatigue", "swollen_abdomen", "easy_bleeding_or_bruising"],
     ["nausea", "weight_loss", "confusion", "itchy_skin", "swollen_legs", "dark_urine"],
     ["Avoid alcohol completely", "Low-sodium diet", "Take prescribed diuretics", "Liver transplant evaluation if needed"], 4),

    ("Intestinal Obstruction", "Blockage preventing food passage through intestines",
     ["severe_abdominal_pain", "vomiting", "bloating", "constipation"],
     ["inability_to_pass_gas", "abdominal_swelling", "nausea", "loss_of_appetite"],
     ["Seek emergency medical care", "IV fluids for dehydration", "Surgery may be required", "NG tube for decompression"], 4),

    ("Gastric Ulcer", "Sore in the stomach lining",
     ["burning_stomach_pain", "nausea", "bloating", "heartburn"],
     ["vomiting", "loss_of_appetite", "weight_loss", "dark_stools", "indigestion"],
     ["Avoid NSAIDs", "H. pylori treatment if positive", "Take prescribed PPI medication", "Eat regular meals"], 2),

    ("Hiatal Hernia", "Stomach pushes through the diaphragm",
     ["heartburn", "acid_reflux", "difficulty_swallowing", "chest_pain"],
     ["bloating", "belching", "nausea", "shortness_of_breath"],
     ["Eat smaller meals", "Avoid lying down after eating", "Elevate head while sleeping", "Surgery for large hernias"], 2),

    ("Achalasia", "Esophageal motility disorder affecting swallowing",
     ["difficulty_swallowing", "regurgitation", "chest_pain", "weight_loss"],
     ["heartburn", "cough_at_night", "hiccups"],
     ["Pneumatic dilation procedure", "Follow gastroenterologist's plan", "Eat slowly and chew well", "Surgery (Heller myotomy) if needed"], 2),

    # ─── RESPIRATORY (Additional) ────────────────────────────────────
    ("Lung Abscess", "Pus-filled cavity in the lung",
     ["cough_with_phlegm", "fever", "night_sweats", "chest_pain"],
     ["weight_loss", "fatigue", "foul_smelling_sputum", "shortness_of_breath"],
     ["Complete long-term antibiotics", "Postural drainage", "Surgery if not resolving", "Follow pulmonologist's plan"], 3),

    ("Pulmonary Embolism", "Blood clot blocking artery in the lungs",
     ["sudden_shortness_of_breath", "chest_pain", "cough", "rapid_heartbeat"],
     ["dizziness", "leg_swelling", "coughing_blood", "excessive_sweating", "anxiety"],
     ["Seek emergency care immediately", "Blood thinners as prescribed", "Compression stockings", "Move regularly during travel"], 4),

    ("Pulmonary Fibrosis", "Scarring of lung tissue causing breathing difficulty",
     ["shortness_of_breath", "dry_cough", "fatigue", "weight_loss"],
     ["joint_pain", "clubbing_of_fingers", "chest_tightness"],
     ["Follow pulmonologist's plan", "Pulmonary rehabilitation", "Supplemental oxygen if needed", "Lung transplant evaluation"], 4),

    ("Sleep Apnea", "Repeated breathing interruptions during sleep",
     ["loud_snoring", "daytime_sleepiness", "morning_headache", "difficulty_concentrating"],
     ["irritability", "dry_mouth_on_waking", "gasping_during_sleep", "insomnia"],
     ["Use CPAP machine", "Lose weight if overweight", "Avoid alcohol before sleep", "Sleep on your side"], 2),

    ("Sarcoidosis", "Inflammatory disease with granulomas in organs",
     ["fatigue", "cough", "shortness_of_breath", "skin_rash"],
     ["joint_pain", "fever", "weight_loss", "blurred_vision", "swollen_lymph_nodes"],
     ["Follow prescribed corticosteroids", "Regular monitoring of organs", "Protect eyes from sunlight", "Annual eye exams"], 3),

    # ─── KIDNEY / UROLOGICAL (Additional) ────────────────────────────
    ("Nephrotic Syndrome", "Kidney disorder causing excessive protein loss in urine",
     ["swelling", "foamy_urine", "weight_gain", "fatigue"],
     ["loss_of_appetite", "high_blood_pressure", "dark_urine"],
     ["Low-salt diet", "Take prescribed diuretics", "Monitor blood pressure", "Follow nephrologist's plan"], 3),

    ("Polycystic Kidney Disease", "Genetic condition with kidney cysts",
     ["back_pain", "high_blood_pressure", "headache", "blood_in_urine"],
     ["frequent_urination", "kidney_stones", "abdominal_fullness", "urinary_tract_infections"],
     ["Blood pressure control", "Adequate hydration", "Low-sodium diet", "Regular kidney function monitoring"], 3),

    ("Bladder Infection", "Bacterial infection of the urinary bladder",
     ["burning_urination", "frequent_urination", "cloudy_urine", "pelvic_pain"],
     ["strong_smelling_urine", "urgency", "lower_abdominal_pain", "blood_in_urine"],
     ["Drink plenty of water", "Complete antibiotic course", "Urinate after intercourse", "Practice good hygiene"], 1),

    ("Kidney Infection", "Bacterial infection of the kidneys (pyelonephritis)",
     ["fever", "back_pain", "nausea", "burning_urination"],
     ["chills", "frequent_urination", "cloudy_urine", "blood_in_urine", "abdominal_pain"],
     ["Complete full antibiotic course", "Stay well hydrated", "Take prescribed pain relief", "Follow up with urine culture"], 3),

    # ─── CARDIOVASCULAR (Additional) ─────────────────────────────────
    ("Atherosclerosis", "Plaque buildup in artery walls",
     ["chest_pain", "shortness_of_breath", "fatigue", "dizziness"],
     ["numbness_in_extremities", "leg_pain", "weakness", "cold_extremities"],
     ["Low-fat diet", "Regular exercise", "Take prescribed statins", "Quit smoking"], 3),

    ("Peripheral Artery Disease", "Narrowed arteries reducing blood flow to limbs",
     ["leg_pain", "leg_cramps", "cold_feet", "slow_wound_healing"],
     ["numbness_in_legs", "weak_pulse_in_legs", "skin_discoloration", "hair_loss_on_legs"],
     ["Regular walking exercise", "Quit smoking", "Take prescribed medications", "Maintain healthy blood pressure"], 3),

    ("Endocarditis", "Infection of heart's inner lining",
     ["fever", "chills", "fatigue", "night_sweats"],
     ["joint_pain", "shortness_of_breath", "chest_pain", "blood_in_urine", "skin_rash"],
     ["Prolonged IV antibiotics", "Dental hygiene to prevent infection", "Follow cardiologist's plan", "Surgery if valve damage"], 4),

    ("Pericarditis", "Inflammation of the heart's outer membrane",
     ["sharp_chest_pain", "fever", "fatigue", "shortness_of_breath"],
     ["cough", "rapid_heartbeat", "swelling", "anxiety"],
     ["Rest and avoid strenuous activity", "Take prescribed anti-inflammatory medication", "Follow cardiologist's plan", "Colchicine to prevent recurrence"], 2),

    ("Aortic Aneurysm", "Abnormal bulge in the aorta wall",
     ["back_pain", "abdominal_pain", "pulsating_sensation_in_abdomen", "chest_pain"],
     ["shortness_of_breath", "dizziness", "nausea", "rapid_heartbeat"],
     ["Regular screening if at risk", "Blood pressure control", "Quit smoking", "Surgery if aneurysm is large"], 4),

    ("Cardiomyopathy", "Disease of the heart muscle",
     ["shortness_of_breath", "fatigue", "swollen_legs", "dizziness"],
     ["rapid_heartbeat", "chest_pain", "fainting", "bloating"],
     ["Take prescribed heart medication", "Limit alcohol", "Low-sodium diet", "Regular cardiac follow-up"], 4),

    ("Mitral Valve Prolapse", "Heart valve doesn't close properly",
     ["rapid_heartbeat", "chest_pain", "dizziness", "fatigue"],
     ["shortness_of_breath", "anxiety", "headache"],
     ["Regular cardiac check-ups", "Take prescribed beta-blockers if symptomatic", "Stay hydrated", "Moderate exercise"], 2),

    # ─── NEUROLOGICAL (Additional) ───────────────────────────────────
    ("Trigeminal Neuralgia", "Severe facial pain from nerve irritation",
     ["severe_facial_pain", "pain_triggered_by_touch", "electric_shock_like_pain", "jaw_pain"],
     ["facial_spasms", "pain_when_eating", "anxiety"],
     ["Take prescribed anticonvulsants", "Avoid triggers (wind, touch)", "Microvascular decompression surgery", "Follow neurologist's plan"], 2),

    ("Myasthenia Gravis", "Autoimmune neuromuscular disorder",
     ["drooping_eyelids", "double_vision", "muscle_weakness", "difficulty_swallowing"],
     ["fatigue", "difficulty_speaking", "difficulty_chewing", "shortness_of_breath"],
     ["Take prescribed cholinesterase inhibitors", "Rest adequate between activities", "Thymectomy may help", "Carry medical alert information"], 3),

    ("Guillain Barre Syndrome", "Immune system attacks peripheral nerves",
     ["muscle_weakness", "tingling_in_hands", "tingling_in_feet", "difficulty_walking"],
     ["pain", "rapid_heartbeat", "difficulty_breathing", "difficulty_swallowing", "double_vision"],
     ["Seek immediate hospital care", "Plasma exchange or IVIG treatment", "Physical therapy during recovery", "Respiratory support if needed"], 4),

    ("Huntington Disease", "Inherited progressive brain disorder",
     ["involuntary_movements", "cognitive_decline", "mood_changes", "difficulty_walking"],
     ["depression", "irritability", "difficulty_speaking", "weight_loss", "difficulty_swallowing"],
     ["Genetic counseling", "Take prescribed symptom medications", "Physical and speech therapy", "Supportive care and planning"], 4),

    ("Motor Neuron Disease", "Progressive degeneration of nerve cells controlling muscles",
     ["muscle_weakness", "difficulty_speaking", "difficulty_swallowing", "muscle_cramps"],
     ["muscle_twitching", "weight_loss", "fatigue", "difficulty_breathing", "emotional_lability"],
     ["Follow neurologist's plan", "Speech and physical therapy", "Respiratory support", "Riluzole medication"], 4),

    ("Hydrocephalus", "Excess fluid buildup in the brain",
     ["headache", "nausea", "vomiting", "vision_problems"],
     ["balance_problems", "cognitive_difficulties", "urinary_incontinence", "drowsiness"],
     ["VP shunt surgery", "Regular imaging to monitor", "Follow neurosurgeon's plan", "Monitor for shunt malfunction"], 4),

    ("Cerebral Palsy", "Group of movement disorders from brain damage",
     ["muscle_stiffness", "difficulty_walking", "poor_coordination", "tremor"],
     ["difficulty_swallowing", "difficulty_speaking", "drooling", "seizures", "cognitive_difficulties"],
     ["Physical therapy", "Occupational therapy", "Speech therapy", "Medications for spasticity"], 3),

    # ─── AUTOIMMUNE (Additional) ─────────────────────────────────────
    ("Sjogren Syndrome", "Autoimmune disorder affecting moisture-producing glands",
     ["dry_eyes", "dry_mouth", "fatigue", "joint_pain"],
     ["skin_rash", "dry_cough", "difficulty_swallowing", "vaginal_dryness"],
     ["Use artificial tears", "Stay hydrated", "Use saliva substitutes", "Follow rheumatologist's plan"], 2),

    ("Scleroderma", "Autoimmune disease causing skin and tissue hardening",
     ["skin_thickening", "joint_pain", "fatigue", "difficulty_swallowing"],
     ["cold_sensitivity", "skin_discoloration", "shortness_of_breath", "heartburn", "numbness_in_fingers"],
     ["Protect skin from injury", "Keep warm to prevent Raynaud's", "Follow rheumatologist's plan", "Physical therapy for flexibility"], 3),

    ("Vasculitis", "Inflammation of blood vessels",
     ["fever", "fatigue", "weight_loss", "joint_pain"],
     ["skin_rash", "numbness_in_extremities", "headache", "abdominal_pain", "blood_in_urine"],
     ["Take prescribed immunosuppressants", "Regular blood tests", "Follow rheumatologist's plan", "Monitor for organ involvement"], 3),

    ("Dermatomyositis", "Inflammatory disease with muscle weakness and skin rash",
     ["muscle_weakness", "skin_rash", "fatigue", "difficulty_swallowing"],
     ["joint_pain", "fever", "weight_loss", "calcium_deposits_under_skin"],
     ["Take prescribed corticosteroids", "Physical therapy", "Sun protection", "Follow rheumatologist's plan"], 3),

    ("Polymyalgia Rheumatica", "Inflammatory disorder causing muscle pain and stiffness",
     ["muscle_pain", "shoulder_stiffness", "hip_stiffness", "fatigue"],
     ["fever", "weight_loss", "loss_of_appetite", "depression", "general_malaise"],
     ["Take prescribed low-dose corticosteroids", "Gradual tapering of medication", "Regular exercise", "Calcium and vitamin D supplementation"], 2),

    ("Behcet Disease", "Inflammatory disorder causing mouth and genital sores",
     ["mouth_ulcers", "genital_ulcers", "eye_inflammation", "skin_rash"],
     ["joint_pain", "fatigue", "headache", "blood_clots", "digestive_issues"],
     ["Take prescribed immunomodulators", "Maintain oral hygiene", "Regular eye exams", "Follow rheumatologist's plan"], 3),

    ("Ankylosing Spondylitis", "Chronic inflammatory disease of the spine",
     ["lower_back_pain", "morning_stiffness", "fatigue", "reduced_mobility"],
     ["hip_pain", "neck_stiffness", "eye_inflammation", "chest_tightness"],
     ["Regular exercise and stretching", "Maintain good posture", "Take prescribed biologics or NSAIDs", "Physical therapy"], 3),

    # ─── PEDIATRIC (Additional) ──────────────────────────────────────
    ("Kawasaki Disease", "Pediatric blood vessel inflammation",
     ["high_fever", "skin_rash", "red_eyes", "swollen_lymph_nodes"],
     ["swollen_hands_and_feet", "red_tongue", "cracked_lips", "irritability", "joint_pain"],
     ["Seek immediate pediatric care", "IVIG treatment", "Aspirin therapy", "Cardiac monitoring"], 4),

    ("Scarlatina", "Scarlet fever in children",
     ["high_fever", "sore_throat", "sandpaper_like_rash", "red_tongue"],
     ["headache", "nausea", "vomiting", "body_aches", "swollen_lymph_nodes"],
     ["Complete antibiotic course", "Rest and hydrate", "Cool compresses for rash", "Hand hygiene to prevent spread"], 2),

    ("Roseola", "Common childhood viral illness",
     ["high_fever", "skin_rash_after_fever_breaks", "irritability", "mild_diarrhea"],
     ["runny_nose", "cough", "swollen_eyelids", "loss_of_appetite"],
     ["Manage fever with acetaminophen", "Keep child hydrated", "Rest", "Usually resolves on its own"], 1),

    ("Fifth Disease", "Parvovirus B19 infection in children",
     ["slapped_cheek_rash", "low_grade_fever", "headache", "joint_pain"],
     ["runny_nose", "sore_throat", "fatigue", "body_rash"],
     ["Rest and hydrate", "Manage fever with pain relievers", "Usually self-limiting", "Avoid contact with pregnant women"], 1),

    ("Cystic Fibrosis", "Genetic disorder affecting lungs and digestive system",
     ["chronic_cough", "frequent_respiratory_infections", "poor_weight_gain", "salty_tasting_skin"],
     ["shortness_of_breath", "wheezing", "greasy_stools", "nasal_polyps", "fatigue"],
     ["Chest physiotherapy daily", "Inhaled medications", "Enzyme supplements for digestion", "Follow pulmonologist's plan"], 4),

    ("Duchenne Muscular Dystrophy", "Progressive genetic muscle weakness in boys",
     ["muscle_weakness", "difficulty_walking", "frequent_falling", "delayed_motor_skills"],
     ["enlarged_calves", "difficulty_climbing_stairs", "fatigue", "scoliosis"],
     ["Physical therapy", "Corticosteroids to slow progression", "Cardiac monitoring", "Follow neurologist's plan"], 4),

    ("Down Syndrome", "Chromosomal condition affecting development",
     ["intellectual_disability", "distinctive_facial_features", "low_muscle_tone", "short_stature"],
     ["heart_defects", "hearing_problems", "vision_problems", "thyroid_issues"],
     ["Early intervention programs", "Regular health screenings", "Speech and occupational therapy", "Cardiac monitoring"], 3),

    # ─── SKIN (Additional) ───────────────────────────────────────────
    ("Rosacea", "Chronic skin condition causing facial redness",
     ["facial_redness", "visible_blood_vessels", "pimples", "eye_irritation"],
     ["burning_sensation", "skin_thickening", "dry_skin", "sensitivity_to_sun"],
     ["Avoid triggers (sun, spicy food, alcohol)", "Use gentle skin care", "Apply prescribed topical treatments", "Wear sunscreen daily"], 1),

    ("Dermatitis Contact", "Skin inflammation from allergen or irritant contact",
     ["itchy_skin", "red_patches", "blisters", "skin_inflammation"],
     ["dry_skin", "burning_sensation", "peeling_skin", "swelling"],
     ["Identify and avoid the trigger", "Apply prescribed topical steroids", "Moisturize regularly", "Use hypoallergenic products"], 1),

    ("Urticaria Chronic", "Persistent hives lasting more than 6 weeks",
     ["hives", "itching", "swelling", "skin_redness"],
     ["burning_sensation", "anxiety", "fatigue", "difficulty_sleeping"],
     ["Take prescribed antihistamines", "Identify and avoid triggers", "Cool compresses for relief", "Follow allergist's plan"], 2),

    ("Herpes Simplex", "Viral infection causing cold sores or genital sores",
     ["painful_blisters", "tingling_before_outbreak", "fever", "swollen_lymph_nodes"],
     ["headache", "muscle_pain", "itching", "burning_urination"],
     ["Take prescribed antiviral medication", "Avoid skin contact during outbreaks", "Keep affected area clean and dry", "Manage stress to prevent recurrence"], 2),

    ("Herpes Zoster", "Shingles caused by reactivation of varicella virus",
     ["painful_skin_rash", "blisters", "burning_sensation", "itching"],
     ["fever", "headache", "fatigue", "sensitivity_to_touch", "tingling_sensation"],
     ["Take prescribed antiviral within 72 hours", "Pain management", "Get Shingrix vaccine for prevention", "Keep rash clean and dry"], 2),

    ("Scabies", "Skin infestation by Sarcoptes scabiei mites",
     ["intense_itching_at_night", "skin_rash", "small_blisters", "thin_burrow_tracks"],
     ["secondary_skin_infections", "redness", "crusty_skin"],
     ["Apply prescribed permethrin cream", "Wash all bedding and clothes", "Treat all household contacts", "Avoid close physical contact until treated"], 1),

    ("Ringworm", "Fungal infection causing ring-shaped rash",
     ["circular_red_patches", "itching", "peeling_skin", "raised_scaly_borders"],
     ["hair_loss_in_affected_area", "blisters", "cracked_skin"],
     ["Apply antifungal cream", "Keep area clean and dry", "Avoid sharing personal items", "Complete full treatment course"], 1),

    ("Alopecia Areata", "Autoimmune hair loss in patches",
     ["patchy_hair_loss", "smooth_bald_spots", "nail_changes", "tingling_before_hair_loss"],
     ["anxiety", "depression", "social_withdrawal"],
     ["Consult dermatologist", "Corticosteroid injections or topicals", "Minoxidil may help regrowth", "Support groups for coping"], 1),

    # ─── MENTAL HEALTH (Additional) ──────────────────────────────────
    ("Bipolar Disorder", "Mood disorder with manic and depressive episodes",
     ["mood_swings", "manic_episodes", "depressive_episodes", "sleep_disturbances"],
     ["impulsivity", "racing_thoughts", "difficulty_concentrating", "irritability", "fatigue"],
     ["Take prescribed mood stabilizers", "Maintain regular sleep schedule", "Psychotherapy", "Avoid alcohol and drugs"], 3),

    ("Schizophrenia", "Severe mental disorder affecting thinking and perception",
     ["hallucinations", "delusions", "disorganized_thinking", "social_withdrawal"],
     ["lack_of_motivation", "flat_affect", "difficulty_concentrating", "paranoia", "poor_hygiene"],
     ["Take prescribed antipsychotics consistently", "Regular psychiatric follow-up", "Cognitive behavioral therapy", "Family support and education"], 4),

    ("Obsessive Compulsive Disorder", "Disorder with recurring unwanted thoughts and repetitive behaviors",
     ["obsessive_thoughts", "compulsive_behaviors", "anxiety", "distress"],
     ["difficulty_concentrating", "avoidance_behaviors", "depression", "sleep_disturbances"],
     ["Cognitive behavioral therapy with ERP", "Take prescribed SSRIs", "Gradual exposure to triggers", "Support groups"], 2),

    ("Eating Disorder Anorexia", "Severe restriction of food intake with body image distortion",
     ["extreme_weight_loss", "fear_of_weight_gain", "distorted_body_image", "food_restriction"],
     ["fatigue", "dizziness", "hair_loss", "irregular_periods", "cold_sensitivity", "depression"],
     ["Seek professional eating disorder treatment", "Nutritional rehabilitation", "Psychotherapy", "Regular medical monitoring"], 3),

    ("Eating Disorder Bulimia", "Binge eating followed by purging behaviors",
     ["binge_eating", "purging_behaviors", "fear_of_weight_gain", "body_image_distortion"],
     ["sore_throat", "dental_problems", "swollen_glands", "dehydration", "irregular_heartbeat"],
     ["Cognitive behavioral therapy", "Nutritional counseling", "Take prescribed SSRIs if recommended", "Medical monitoring for complications"], 3),

    # ─── BLOOD (Additional) ──────────────────────────────────────────
    ("Thalassemia", "Inherited blood disorder with abnormal hemoglobin",
     ["fatigue", "pale_skin", "weakness", "slow_growth"],
     ["jaundice", "dark_urine", "facial_bone_deformities", "abdominal_swelling", "shortness_of_breath"],
     ["Regular blood transfusions if severe", "Iron chelation therapy", "Folic acid supplements", "Genetic counseling"], 3),

    ("Thrombocytopenia", "Low platelet count causing bleeding tendency",
     ["easy_bruising", "prolonged_bleeding", "petechiae", "nosebleeds"],
     ["bleeding_gums", "blood_in_urine", "heavy_periods", "fatigue"],
     ["Follow hematologist's plan", "Avoid medications that affect platelets", "Use soft toothbrush", "Report unusual bleeding immediately"], 3),

    ("Polycythemia Vera", "Blood cancer with too many red blood cells",
     ["headache", "dizziness", "itching_after_shower", "blurred_vision"],
     ["fatigue", "excessive_sweating", "redness_of_face", "numbness_in_extremities", "blood_clots"],
     ["Follow hematologist's plan", "Phlebotomy to reduce blood volume", "Take prescribed medications", "Stay well hydrated"], 3),

    ("Von Willebrand Disease", "Inherited bleeding disorder",
     ["easy_bruising", "frequent_nosebleeds", "heavy_periods", "prolonged_bleeding_from_cuts"],
     ["bleeding_gums", "blood_in_stool", "fatigue"],
     ["Carry medical alert information", "Avoid blood-thinning medications", "Desmopressin for mild cases", "Follow hematologist's plan"], 2),

    ("Iron Deficiency Anemia", "Anemia from insufficient iron stores",
     ["fatigue", "pale_skin", "shortness_of_breath", "dizziness"],
     ["brittle_nails", "cold_hands", "headache", "rapid_heartbeat", "cravings_for_non_food_items", "tongue_swelling"],
     ["Eat iron-rich foods", "Take iron supplements as prescribed", "Include vitamin C for absorption", "Identify and treat underlying cause"], 2),

    # ─── WOMEN'S HEALTH (Additional) ─────────────────────────────────
    ("Uterine Fibroids", "Non-cancerous growths in the uterus",
     ["heavy_periods", "pelvic_pain", "frequent_urination", "bloating"],
     ["back_pain", "constipation", "pain_during_intercourse", "enlarged_abdomen"],
     ["Monitor with regular ultrasounds", "Take prescribed hormonal treatment", "Surgery if symptomatic", "Iron supplements if heavy bleeding"], 2),

    ("Ovarian Cyst", "Fluid-filled sac on the ovary",
     ["pelvic_pain", "bloating", "irregular_periods", "pain_during_intercourse"],
     ["nausea", "vomiting", "breast_tenderness", "dull_ache_in_lower_back"],
     ["Regular ultrasound monitoring", "Birth control pills to prevent new cysts", "Surgery if large or persistent", "Seek emergency care for severe pain"], 2),

    ("Ectopic Pregnancy", "Pregnancy outside the uterus (medical emergency)",
     ["sharp_abdominal_pain", "vaginal_bleeding", "dizziness", "shoulder_pain"],
     ["nausea", "fainting", "rectal_pressure", "low_blood_pressure"],
     ["Seek emergency medical care immediately", "Methotrexate or surgical treatment", "Regular follow-up hCG monitoring", "Support for emotional recovery"], 4),

    ("Gestational Diabetes", "Diabetes developing during pregnancy",
     ["excessive_thirst", "frequent_urination", "fatigue", "blurred_vision"],
     ["nausea", "recurrent_infections", "weight_gain_beyond_expected"],
     ["Blood glucose monitoring", "Healthy diet management", "Regular physical activity", "Insulin if diet alone insufficient"], 3),

    ("Pelvic Inflammatory Disease", "Infection of female reproductive organs",
     ["lower_abdominal_pain", "abnormal_vaginal_discharge", "fever", "painful_urination"],
     ["pain_during_intercourse", "irregular_periods", "nausea", "vomiting"],
     ["Complete full antibiotic course", "Treat sexual partners", "Annual STI screening", "Avoid intercourse until treatment complete"], 3),

    # ─── METABOLIC / GENETIC ─────────────────────────────────────────
    ("Phenylketonuria", "Inherited disorder of phenylalanine metabolism",
     ["intellectual_disability", "seizures", "behavioral_problems", "musty_body_odor"],
     ["fair_skin", "eczema", "small_head", "delayed_development"],
     ["Strict low-phenylalanine diet", "Regular blood testing", "Specialized medical formula", "Lifelong dietary management"], 3),

    ("Wilson Disease", "Copper accumulation disorder",
     ["jaundice", "fatigue", "abdominal_pain", "tremor"],
     ["difficulty_speaking", "difficulty_swallowing", "mood_changes", "joint_pain", "dark_rings_around_eyes"],
     ["Take prescribed chelation therapy", "Low-copper diet", "Avoid shellfish and liver", "Regular copper level monitoring"], 3),

    ("Hemochromatosis", "Excess iron storage in the body",
     ["fatigue", "joint_pain", "abdominal_pain", "skin_discoloration"],
     ["weakness", "weight_loss", "irregular_heartbeat", "diabetes_symptoms", "liver_problems"],
     ["Regular phlebotomy to reduce iron", "Avoid iron supplements", "Limit alcohol", "Regular organ function tests"], 3),

    ("Porphyria", "Group of disorders affecting heme production",
     ["abdominal_pain", "sensitivity_to_light", "skin_blistering", "red_urine"],
     ["nausea", "vomiting", "confusion", "seizures", "muscle_weakness", "anxiety"],
     ["Avoid trigger medications", "Glucose or hemin infusions during attacks", "Sun protection", "Wear medical alert bracelet"], 3),

    ("Marfan Syndrome", "Genetic connective tissue disorder",
     ["tall_stature", "long_limbs", "joint_hypermobility", "vision_problems"],
     ["chest_pain", "shortness_of_breath", "back_pain", "flat_feet", "stretch_marks"],
     ["Regular cardiac monitoring", "Annual eye exams", "Avoid contact sports", "Beta-blocker medication"], 3),

    # ─── MISCELLANEOUS CONDITIONS ────────────────────────────────────
    ("Restless Legs Syndrome", "Uncontrollable urge to move legs",
     ["urge_to_move_legs", "uncomfortable_leg_sensations", "symptoms_worse_at_night", "relief_with_movement"],
     ["difficulty_sleeping", "daytime_fatigue", "irritability"],
     ["Regular exercise", "Iron supplementation if deficient", "Take prescribed dopaminergic agents", "Avoid caffeine before bed"], 1),

    ("Raynaud Disease", "Reduced blood flow to fingers and toes in cold",
     ["cold_fingers_and_toes", "color_changes_in_skin", "numbness_in_fingers", "tingling_when_warming"],
     ["pain_in_affected_areas", "skin_ulcers_in_severe_cases"],
     ["Keep hands and feet warm", "Avoid smoking", "Manage stress", "Calcium channel blockers if severe"], 1),

    ("Sjögren Syndrome", "Autoimmune disorder attacking moisture glands",
     ["dry_eyes", "dry_mouth", "fatigue", "joint_pain"],
     ["difficulty_swallowing", "skin_rash", "vaginal_dryness", "chronic_cough"],
     ["Artificial tears and saliva", "Stay hydrated", "Good dental hygiene", "Follow rheumatologist's plan"], 2),

    ("Chronic Pain Syndrome", "Persistent pain lasting more than 3 months",
     ["persistent_pain", "fatigue", "sleep_disturbances", "depression"],
     ["anxiety", "difficulty_concentrating", "irritability", "social_withdrawal"],
     ["Multimodal pain management", "Physical therapy", "Cognitive behavioral therapy", "Prescribed medications as needed"], 2),

    ("Mononucleosis", "Viral infection causing fatigue and sore throat",
     ["extreme_fatigue", "sore_throat", "fever", "swollen_lymph_nodes"],
     ["headache", "skin_rash", "swollen_spleen", "muscle_aches"],
     ["Rest extensively", "Stay hydrated", "Avoid contact sports for 4 weeks", "Take pain relievers for comfort"], 2),

    ("Celiac Sprue", "Gluten intolerance causing intestinal damage",
     ["diarrhea", "bloating", "weight_loss", "fatigue"],
     ["abdominal_pain", "skin_rash", "anemia", "joint_pain", "mouth_ulcers", "bone_pain"],
     ["Strict gluten-free diet for life", "Read all food labels carefully", "Calcium and vitamin D supplements", "Regular follow-up with gastroenterologist"], 2),

    ("Lactose Intolerance", "Inability to digest lactose in dairy",
     ["bloating", "diarrhea", "gas", "abdominal_cramps"],
     ["nausea", "rumbling_stomach"],
     ["Avoid or limit dairy products", "Use lactase enzyme supplements", "Choose lactose-free alternatives", "Calcium supplements if needed"], 1),

    ("Irritable Bladder", "Overactive bladder causing frequent urination",
     ["frequent_urination", "urgency", "nocturia", "urge_incontinence"],
     ["anxiety", "sleep_disturbances", "social_withdrawal"],
     ["Bladder training exercises", "Pelvic floor exercises", "Take prescribed anticholinergics", "Limit caffeine and alcohol"], 1),

    ("Temporal Arteritis", "Inflammation of temporal arteries",
     ["severe_headache", "scalp_tenderness", "jaw_pain", "vision_problems"],
     ["fever", "fatigue", "weight_loss", "muscle_pain"],
     ["Immediate corticosteroid treatment", "Regular ESR and CRP monitoring", "Long-term steroid tapering", "Report any vision changes immediately"], 3),

    ("Myocarditis", "Inflammation of the heart muscle",
     ["chest_pain", "shortness_of_breath", "fatigue", "rapid_heartbeat"],
     ["fever", "swollen_legs", "dizziness", "joint_pain", "sore_throat"],
     ["Rest and avoid strenuous activity", "Follow cardiologist's plan", "Take prescribed medications", "Monitoring for heart failure"], 3),

    ("Interstitial Lung Disease", "Group of disorders causing lung scarring",
     ["shortness_of_breath", "dry_cough", "fatigue", "weight_loss"],
     ["chest_tightness", "clubbing_of_fingers", "crackling_breath_sounds"],
     ["Follow pulmonologist's plan", "Supplemental oxygen if needed", "Pulmonary rehabilitation", "Avoid environmental irritants"], 3),

    ("Addison Crisis", "Acute adrenal insufficiency emergency",
     ["severe_weakness", "low_blood_pressure", "abdominal_pain", "vomiting"],
     ["confusion", "dizziness", "fever", "loss_of_consciousness"],
     ["Seek emergency care immediately", "Injectable hydrocortisone", "IV fluids", "Carry emergency steroid kit"], 4),

    ("Tension Headache", "Common headache from muscle tension",
     ["mild_to_moderate_headache", "band_like_pressure", "neck_stiffness", "scalp_tenderness"],
     ["fatigue", "difficulty_concentrating", "irritability"],
     ["Over-the-counter pain relievers", "Stress management", "Regular exercise", "Adequate sleep"], 1),

    ("Cluster Headache", "Severe recurring headaches in clusters",
     ["severe_headache", "pain_behind_eyes", "tearing", "nasal_congestion"],
     ["red_eyes", "sweating", "drooping_eyelid", "restlessness"],
     ["Oxygen therapy during attacks", "Take prescribed triptan medication", "Avoid alcohol during cluster period", "Follow neurologist's treatment plan"], 2),

    ("Polymyositis", "Inflammatory muscle disease causing weakness",
     ["muscle_weakness", "difficulty_swallowing", "fatigue", "fever"],
     ["joint_pain", "shortness_of_breath", "muscle_pain"],
     ["Take prescribed corticosteroids", "Physical therapy", "Regular CK level monitoring", "Follow rheumatologist's plan"], 3),

    ("Amyloidosis", "Abnormal protein buildup in organs",
     ["fatigue", "swelling", "shortness_of_breath", "numbness_in_hands"],
     ["weight_loss", "enlarged_tongue", "skin_changes", "diarrhea", "irregular_heartbeat"],
     ["Follow hematologist's or cardiologist's plan", "Chemotherapy or targeted therapies", "Organ transplant if needed", "Supportive care"], 4),

    ("Mesothelioma", "Cancer of the lining of lungs or abdomen from asbestos",
     ["chest_pain", "shortness_of_breath", "chronic_cough", "weight_loss"],
     ["fatigue", "fever", "night_sweats", "abdominal_swelling"],
     ["Follow oncologist's treatment plan", "Avoid further asbestos exposure", "Palliative care for symptoms", "Clinical trial consideration"], 4),

    ("Esophageal Cancer", "Cancer of the esophagus",
     ["difficulty_swallowing", "weight_loss", "chest_pain", "chronic_cough"],
     ["hoarse_voice", "bone_pain", "bleeding_in_esophagus", "hiccups"],
     ["Follow oncologist's plan", "Stent placement for swallowing", "Nutritional support", "Surgery if operable"], 4),

    ("Testicular Cancer", "Cancer in the testicles",
     ["testicular_lump", "testicular_pain", "heavy_feeling_in_scrotum", "back_pain"],
     ["breast_tenderness", "fatigue", "abdominal_pain"],
     ["Monthly self-examination", "Follow urologist's plan", "Surgery and possibly chemotherapy", "Regular follow-up imaging"], 3),

    ("Multiple Myeloma", "Blood cancer affecting plasma cells",
     ["bone_pain", "fatigue", "frequent_infections", "weight_loss"],
     ["anemia", "kidney_problems", "numbness_in_legs", "excessive_thirst", "confusion"],
     ["Follow oncologist's plan", "Stem cell transplant if eligible", "Bone-strengthening medications", "Pain management"], 4),

    ("Wilms Tumor", "Kidney cancer in children",
     ["abdominal_swelling", "abdominal_pain", "fever", "blood_in_urine"],
     ["loss_of_appetite", "nausea", "high_blood_pressure", "constipation"],
     ["Seek pediatric oncology care", "Surgery followed by chemotherapy", "Regular follow-up imaging", "Supportive care during treatment"], 4),

    ("Retinoblastoma", "Eye cancer in children",
     ["white_pupil_reflection", "crossed_eyes", "vision_problems", "eye_redness"],
     ["eye_pain", "eye_swelling"],
     ["Seek immediate pediatric ophthalmology care", "Chemotherapy or laser treatment", "Enucleation if advanced", "Genetic counseling for family"], 4),

    ("Neuroblastoma", "Cancer in nerve tissue in children",
     ["abdominal_swelling", "bone_pain", "fatigue", "fever"],
     ["weight_loss", "loss_of_appetite", "dark_circles_around_eyes", "diarrhea", "high_blood_pressure"],
     ["Seek pediatric oncology care", "Surgery and/or chemotherapy", "Radiation therapy if needed", "Supportive care during treatment"], 4),
]

# Collect all unique symptoms
ALL_SYMPTOMS = sorted(set(
    symptom
    for _, _, primary, secondary, _, _ in DISEASE_DATABASE
    for symptom in primary + secondary
))

ALL_DISEASES = [d[0] for d in DISEASE_DATABASE]

# ═══════════════════════════════════════════════════════════════════════════════
# GENERATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def generate_training_data(num_rows_per_disease=50, variation_factor=0.4):
    """
    Generate synthetic training rows.
    Each row = disease + binary symptom vector.
    Mimics Mendeley structure with:
      - Variable symptom combinations per disease
      - Frequency bias (common diseases get more rows)
      - Noise injection (some symptoms randomly added/dropped)
    """
    rows = []

    for disease_name, desc, primary, secondary, precautions, severity in DISEASE_DATABASE:
        # More common diseases get more rows (severity 1-2 = more common)
        multiplier = {1: 2.0, 2: 1.5, 3: 1.0, 4: 0.7}
        n_rows = int(num_rows_per_disease * multiplier.get(severity, 1.0))
        # Add randomness to row count
        n_rows = max(10, n_rows + random.randint(-5, 10))

        for _ in range(n_rows):
            symptom_vector = {s: 0 for s in ALL_SYMPTOMS}

            # Primary symptoms: high probability of being present (85-100%)
            for s in primary:
                if random.random() < random.uniform(0.85, 1.0):
                    symptom_vector[s] = 1

            # Secondary symptoms: moderate probability (30-70%)
            for s in secondary:
                if random.random() < random.uniform(0.30, 0.70):
                    symptom_vector[s] = 1

            # Noise: occasionally add random unrelated symptoms (5% chance each)
            for s in ALL_SYMPTOMS:
                if s not in primary and s not in secondary:
                    if random.random() < 0.02:
                        symptom_vector[s] = 1

            # Ensure at least 1 symptom is present
            if sum(symptom_vector.values()) == 0:
                symptom_vector[random.choice(primary)] = 1

            row = [symptom_vector[s] for s in ALL_SYMPTOMS] + [disease_name]
            rows.append(row)

    random.shuffle(rows)
    return rows


def generate_severity_data():
    """Generate symptom severity scores (1-7 scale)."""
    severities = []
    for symptom in ALL_SYMPTOMS:
        # Assign severity based on keyword heuristics
        if any(k in symptom for k in ['severe', 'chronic', 'excessive', 'sudden', 'sharp', 'high']):
            weight = random.randint(5, 7)
        elif any(k in symptom for k in ['pain', 'bleeding', 'difficulty', 'loss_of']):
            weight = random.randint(4, 6)
        elif any(k in symptom for k in ['mild', 'slight', 'low_grade', 'minor']):
            weight = random.randint(1, 3)
        else:
            weight = random.randint(2, 5)
        severities.append((symptom, weight))
    return severities


def generate_description_data():
    """Return disease descriptions."""
    return [(name, desc) for name, desc, _, _, _, _ in DISEASE_DATABASE]


def generate_precaution_data():
    """Return disease precautions (up to 4)."""
    result = []
    for name, _, _, _, precautions, _ in DISEASE_DATABASE:
        padded = (precautions + [""] * 4)[:4]
        result.append((name, *padded))
    return result


def save_csv(filepath, headers, rows):
    """Save data to CSV."""
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"  ✓ Saved {filepath} ({len(rows)} rows)")


def main():
    print("=" * 60)
    print("  DATASET GENERATOR")
    print("  Generating synthetic medical datasets...")
    print("=" * 60)

    # 1. Training.csv
    print("\n[1/5] Generating Training.csv...")
    headers = ALL_SYMPTOMS + ["prognosis"]
    train_rows = generate_training_data(num_rows_per_disease=50)
    save_csv(os.path.join(DATA_DIR, "Training.csv"), headers, train_rows)

    # 2. Testing.csv (smaller set with different random seed)
    print("[2/5] Generating Testing.csv...")
    old_state = random.getstate()
    random.seed(999)
    np.random.seed(999)
    test_rows = generate_training_data(num_rows_per_disease=5)
    save_csv(os.path.join(DATA_DIR, "Testing.csv"), headers, test_rows)
    random.setstate(old_state)

    # 3. Symptom-severity.csv
    print("[3/5] Generating Symptom-severity.csv...")
    severity_data = generate_severity_data()
    save_csv(os.path.join(DATA_DIR, "Symptom-severity.csv"),
             ["Symptom", "weight"], severity_data)

    # 4. symptom_Description.csv
    print("[4/5] Generating symptom_Description.csv...")
    desc_data = generate_description_data()
    save_csv(os.path.join(DATA_DIR, "symptom_Description.csv"),
             ["Disease", "Description"], desc_data)

    # 5. symptom_precaution.csv
    print("[5/5] Generating symptom_precaution.csv...")
    prec_data = generate_precaution_data()
    save_csv(os.path.join(DATA_DIR, "symptom_precaution.csv"),
             ["Disease", "Precaution_1", "Precaution_2", "Precaution_3", "Precaution_4"],
             prec_data)

    print(f"\n{'=' * 60}")
    print(f"  COMPLETE!")
    print(f"  Diseases: {len(ALL_DISEASES)}")
    print(f"  Symptoms: {len(ALL_SYMPTOMS)}")
    print(f"  Training rows: {len(train_rows)}")
    print(f"  Testing rows: {len(test_rows)}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
