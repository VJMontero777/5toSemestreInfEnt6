import os, csv
from simple_nb import train_naive_bayes, save_model

DATA = "data/cvs_seed.csv"
MODEL_PATH = "ml/models/cv_ranker.json"

def ensure_seed():
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DATA):
        with open(DATA, "w", newline="", encoding="utf-8") as f:
            f.write("postulante,texto,apto\n")
            f.write("Anon,Python Flask SQL expediente gestion municipal transparencia,1\n")
            f.write("Anon,ventas retail otros rubros,0\n")

def load_samples():
    samples = []
    with open(DATA, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texto = row.get("texto","")
            y = "Apto" if str(row.get("apto","0")).strip() == "1" else "NoApto"
            samples.append((texto, y))
    return samples

def train():
    ensure_seed()
    samples = load_samples()
    model = train_naive_bayes(samples)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    save_model(model, MODEL_PATH)
    print(f"✅ Modelo CV (NB) guardado en {MODEL_PATH} | clases: {list({y for _,y in samples})}")

if __name__ == "__main__":
    train()
