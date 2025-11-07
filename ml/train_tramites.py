import os, csv
from simple_nb import train_naive_bayes, save_model

DATA = "data/tramites_seed.csv"
MODEL_PATH = "ml/models/tramite_priority.json"

def ensure_seed():
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DATA):
        with open(DATA, "w", newline="", encoding="utf-8") as f:
            f.write("ciudadano,tipo,descripcion,prioridad\n")
            f.write("Anon,Tributos,Reclamo multa mal aplicada,Alta\n")
            f.write("Anon,Mesa de Partes,Consulta estado,Media\n")
            f.write("Anon,Transporte,Permiso temporal por evento,Baja\n")

def load_samples():
    samples = []
    with open(DATA, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texto = f"{row.get('tipo','')} {row.get('descripcion','')}"
            y = row.get("prioridad","Media")
            samples.append((texto, y))
    return samples

def train():
    ensure_seed()
    samples = load_samples()
    model = train_naive_bayes(samples)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    save_model(model, MODEL_PATH)
    print(f"✅ Modelo prioridad (NB) guardado en {MODEL_PATH} | clases: {list({y for _,y in samples})}")

if __name__ == "__main__":
    train()
