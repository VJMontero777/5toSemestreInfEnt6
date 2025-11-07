# ml/skills_rules.py
import re

# 🔧 Requisitos del puesto (edítalos libremente)
# Cada clave es una competencia y su valor son sinónimos/variantes que pueden aparecer en el CV
SKILLS = {
    "python": ["python"],
    "flask": ["flask"],
    "sql": ["sql", "mysql", "postgres", "sqlite", "postgresql"],
    "expedientes": ["expediente", "expedientes", "tramite", "trámite", "tramites", "trámites", "mesa de partes"],
    "atencion_ciudadana": ["atencion ciudadana", "atención ciudadana", "servicio al ciudadano"],
    "transparencia": ["transparencia", "ley 27444", "ley de procedimiento", "procedimiento administrativo"],
    "gestion_publica": ["gestion publica", "gestión pública", "entidad publica", "municipalidad", "gobierno local"]
}

# 🔢 ¿Cuántas competencias deben aparecer para decir "Apto"?
THRESHOLD_MATCHES = 3  # puedes subirlo/bajarlo

_token_re = re.compile(r"[a-záéíóúüñ0-9]+")

def normalize(text: str) -> str:
    text = (text or "").lower()
    # colapsa espacios
    return " ".join(_token_re.findall(text))

def score_requirements(text: str):
    """
    Devuelve (etiqueta, score, matched_keys, matched_terms)
    - etiqueta: "Apto" o "NoApto"
    - score: fracción de competencias cubiertas (0.0 - 1.0)
    - matched_keys: lista de competencias detectadas (claves en SKILLS)
    - matched_terms: términos exactos que dispararon la coincidencia
    """
    t = normalize(text)
    matched_keys = []
    matched_terms = []
    for key, aliases in SKILLS.items():
        for term in aliases:
            if term in t:
                matched_keys.append(key)
                matched_terms.append(term)
                break  # una coincidencia por competencia es suficiente
    # únicas
    matched_keys = sorted(set(matched_keys))
    covered = len(matched_keys)
    total = len(SKILLS) or 1
    score = covered / total
    etiqueta = "Apto" if covered >= THRESHOLD_MATCHES else "NoApto"
    return etiqueta, score, matched_keys, matched_terms
