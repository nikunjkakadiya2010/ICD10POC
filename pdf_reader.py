import pdfplumber
import re
import boto3
import json
from sentence_transformers import SentenceTransformer

def read_pdf(file_path: str) -> str:
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def extract_diagnosis_sections(text):
    # Look for sections likely containing diagnoses
    sections = []
    
    # Extract Problem List section
    match = re.search(r"Problem List(.*?)Procedures", text, re.DOTALL)
    if match:
        sections.append(match.group(1))

    # Extract Assessment (conditions often appear here too)
    match = re.search(r"Assessment(.*?)Plan of Treatment", text, re.DOTALL)
    if match:
        sections.append(match.group(1))

    return "\n".join(sections)

def extract_icd_sections(text):
    """
    Generic ICD-10 diagnosis section extractor.
    Works on all 5 uploaded patient PDFs.
    
    Extracts disease-related sections such as:
    - Problem List
    - Past Medical History
    - Assessment / Assessment & Plan
    - Plan
    - Impression
    - Current Plans
    - Chronic disease management
    - History of Present Illness (diagnosis-containing parts)
    """

    # ********** START KEYWORDS (diagnosis rich) **********
    start_keywords = [
        r"Problem List",
        r"Past Medical History",
        r"Past Medical",                      # variations
        r"Assessment & Plan",
        r"Assessment",
        r"Plan of Treatment",
        r"Plan\b",
        r"Impression",
        r"Current Plans",
        r"History of Present Illness",
        r"History of Present Illness;",
        r"Chronic disease management",
        r"Chronic Disease Management",
        r"PMH:",                              # in Patient 3
        r"Subjective",                        # includes enumerated diagnoses in Patient 3
        r"Assessment\s*\n",                   # diagnosis list in Patient 3 & 5
        r"Assessments",                       # Patient 5
        r"Past Medical History",
        r"Reason for Appointment",            # contains diagnoses in Patient 5
    ]

    # ********** STOP KEYWORDS (noise starts after these) **********
    stop_keywords = [
        r"Medications",
        r"Medication History",
        r"Current Medications",
        r"Allergies",
        r"Vital Signs",
        r"Vitals",
        r"Review of Systems",
        r"Physical Exam",
        r"Examination",
        r"Surgical History",
        r"Past Surgical",
        r"Family History",
        r"Social History",
        r"Immunization",
        r"Orders",
        r"Lab",
        r"Laboratory",
        r"Diagnostic Tests",
        r"Imaging",
        r"Objective",
        r"ROS",
        r"PSH",
        r"Treatment",
        r"Follow Up",
        r"Plan\s*$",  # stops long sections
    ]

    # Combine stop patterns
    stop_regex = "|".join(stop_keywords)

    extracted_sections = []

    # Loop over all possible ICD-related starts
    for start in start_keywords:
        pattern = rf"({start}.*?)(?={stop_regex}|$)"
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            sec = match.group(1).strip()
            extracted_sections.append(sec)

    # Deduplicate while preserving order
    final = []
    seen = set()
    for s in extracted_sections:
        cleaned = s.strip()
        if cleaned not in seen:
            seen.add(cleaned)
            final.append(cleaned)

    return "\n".join(final)

def minimal_clean(text):
    """Light cleaning only — preserves structure for embeddings."""
    return text.replace("\t", " ").strip()



file_path = "pdfs/Patient 1.pdf"
text = read_pdf(file_path)
icd_sections_text = extract_icd_sections(text)
# print(clean_text)
clean_text = minimal_clean(icd_sections_text)
# print(clean_text)

# Choose any model
model = SentenceTransformer("NeuML/pubmedbert-base-embeddings")

def embed_text(text):
    embedding = model.encode(text, convert_to_numpy=True)
    return embedding

embedding = embed_text(clean_text)
print(embedding[:10])

