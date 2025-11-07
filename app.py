import os, io, csv, sqlite3
from flask import Flask, render_template, request, redirect, url_for, send_file, jsonify, abort
from PyPDF2 import PdfReader
from ml.simple_nb import load_model, predict_proba
from ml.skills_rules import score_requirements  # ⬅️ motor de requisitos para CVs

DB="municipal.db"
PRIORITY_MODEL="ml/models/tramite_priority.json"
CV_MODEL="ml/models/cv_ranker.json"

app = Flask(__name__, static_url_path="/static")

def conn():
    return sqlite3.connect(DB)

def extract_text(file_storage):
    if not file_storage: return ""
    filename = file_storage.filename.lower()
    if filename.endswith(".pdf"):
        reader = PdfReader(file_storage)
        text = []
        for p in reader.pages:
            t = p.extract_text() or ""
            text.append(t)
        return "\n".join(text).strip()
    elif filename.endswith(".txt"):
        return file_storage.read().decode("utf-8", errors="ignore")
    return ""

def ensure_models():
    if not os.path.exists(PRIORITY_MODEL):
        from ml.train_tramites import train as train_tr
        train_tr()
    if not os.path.exists(CV_MODEL):
        from ml.train_cv import train as train_cv
        train_cv()

@app.route("/")
def index():
    c = conn(); c.row_factory = sqlite3.Row
    rows = c.execute("""
        SELECT * FROM tramites
        ORDER BY CASE prioridad_pred WHEN 'Alta' THEN 0 WHEN 'Media' THEN 1 ELSE 2 END,
                 creado_en DESC
    """).fetchall()
    c.close()
    return render_template("index.html", tramites=rows)

@app.route("/f/<path:path>")
def download_file(path=None):
    if not path or not os.path.exists(path): abort(404)
    return send_file(path, as_attachment=False)

@app.route("/new", methods=["GET","POST"])
def new_tramite():
    if request.method=="GET":
        return render_template("new_tramite.html")
    ciudadano = request.form.get("ciudadano","").strip()
    tipo = request.form.get("tipo","Otros").strip()
    descripcion = (request.form.get("descripcion") or "").strip()
    archivo = request.files.get("archivo")
    texto_archivo = extract_text(archivo) if archivo and archivo.filename else ""
    texto_final = (tipo + " " + descripcion + " " + texto_archivo).strip()

    ensure_models()
    pr_model = load_model(PRIORITY_MODEL)
    pred, probs = predict_proba(pr_model, texto_final)
    pred = pred or "Media"
    score = float(probs.get(pred, 0.0))

    saved_path = ""
    if archivo and archivo.filename:
        os.makedirs("uploads/tramites", exist_ok=True)
        saved_path = os.path.join("uploads/tramites", archivo.filename)
        archivo.stream.seek(0)
        archivo.save(saved_path)

    c = conn()
    cur = c.cursor()
    cur.execute("""INSERT INTO tramites (ciudadano,tipo,descripcion,archivo_path,prioridad_pred,score)
                   VALUES (?,?,?,?,?,?)""",
                (ciudadano, tipo, descripcion if descripcion else (texto_archivo[:180]+"..."),
                 saved_path, pred, score))
    c.commit(); c.close()
    return redirect(url_for("index"))

@app.route("/tramites/<int:tid>/estado", methods=["POST"])
def cambiar_estado(tid):
    nuevo = (request.json or {}).get("estado","En revisión")
    c = conn(); cur = c.cursor()
    cur.execute("UPDATE tramites SET estado=? WHERE id=?", (nuevo, tid))
    c.commit(); c.close()
    return jsonify({"ok":True})

@app.route("/notify/<int:tid>")
def notify(tid):
    c = conn(); cur = c.cursor()
    cur.execute("INSERT INTO notificaciones (tramite_id, canal, mensaje) VALUES (?,?,?)",
                (tid, "email-sms-sim", f"Su trámite #{tid} cambió de estado."))
    c.commit(); c.close()
    return redirect(url_for("index"))

# =========================
# RR.HH. – Ranking de CVs
# =========================
# =========================
# RR.HH. – Ranking de CVs (Híbrido ML + Reglas)
# =========================
@app.route("/cvs", methods=["GET","POST"])
def cvs():
    ensure_models()
    cv_model = load_model(CV_MODEL)

    if request.method=="POST":
        postulante = request.form.get("postulante","").strip()
        archivo = request.files.get("archivo")
        txt = extract_text(archivo)

        # 🔹 1. Machine Learning (modelo entrenado)
        pred_ml, probs_ml = predict_proba(cv_model, txt)
        score_ml = float(probs_ml.get(pred_ml, 0.0)) if probs_ml else 0.0

        # 🔹 2. Motor de Reglas (skills detectadas)
        etiqueta_rules, frac_rules, matched_keys, matched_terms = score_requirements(txt)
        score_rules = float(frac_rules)  # 0..1

        # 🔹 3. Combinar (promedio de ambos)
        score_comb = (score_ml + score_rules) / 2.0
        etiqueta_final = "Apto" if (etiqueta_rules == "Apto" or (pred_ml == "Apto" and score_ml >= 0.5)) else "NoApto"

        # 🔹 4. Guardar en BD
        os.makedirs("uploads/cvs", exist_ok=True)
        path = os.path.join("uploads/cvs", archivo.filename)
        archivo.stream.seek(0)
        archivo.save(path)

        c = conn(); cur = c.cursor()
        cur.execute(
            "INSERT INTO cvs (postulante,archivo_path,texto,score) VALUES (?,?,?,?)",
            (postulante, path, txt[:5000], score_comb)
        )
        c.commit(); c.close()
        return redirect(url_for("cvs"))

    # 🔹 5. Mostrar lista (ranking)
    c = conn(); c.row_factory = sqlite3.Row
    rows = c.execute("SELECT * FROM cvs ORDER BY score DESC, creado_en DESC LIMIT 50").fetchall()
    c.close()

    table = []
    for r in rows:
        # ML
        pred_ml, probs_ml = predict_proba(cv_model, r["texto"])
        score_ml = float(probs_ml.get(pred_ml, 0.0)) if probs_ml else 0.0
        # Reglas
        etiqueta_rules, frac_rules, matched_keys, matched_terms = score_requirements(r["texto"])
        score_rules = float(frac_rules)
        # Combinado
        score_comb = (score_ml + score_rules) / 2.0
        etiqueta_final = "Apto" if (etiqueta_rules == "Apto" or (pred_ml == "Apto" and score_ml >= 0.5)) else "NoApto"

        table.append({
            **dict(r),
            "etiqueta": etiqueta_final,
            "score": round(score_comb, 2),
            "score_ml": round(score_ml, 2),
            "score_rules": round(score_rules, 2),
            "skills": ", ".join(sorted(set(matched_keys)))
        })

    return render_template("upload_cv.html", cvs=table)

@app.route("/metrics")
def metrics():
    c = conn(); c.row_factory = sqlite3.Row
    m = {}
    m["total_tramites"] = c.execute("SELECT COUNT(*) AS n FROM tramites").fetchone()["n"]
    def cnt(p): return c.execute("SELECT COUNT(*) AS n FROM tramites WHERE prioridad_pred=?", (p,)).fetchone()["n"]
    m["alta"], m["media"], m["baja"] = cnt("Alta"), cnt("Media"), cnt("Baja")
    m["notifs"] = c.execute("SELECT COUNT(*) AS n FROM notificaciones").fetchone()["n"]
    m["cvs"] = c.execute("SELECT COUNT(*) AS n FROM cvs").fetchone()["n"]
    c.close()
    return render_template("metrics.html", m=m)

@app.route("/export/tramites")
def export_tramites():
    c = conn(); c.row_factory = sqlite3.Row
    rows = c.execute("SELECT * FROM tramites ORDER BY id DESC").fetchall()
    c.close()
    output = io.StringIO()
    w = csv.writer(output)
    w.writerow(rows[0].keys() if rows else ["id","ciudadano","tipo","descripcion","archivo_path","prioridad_pred","score","estado","creado_en"])
    for r in rows:
        w.writerow([r[k] for k in r.keys()])
    output.seek(0)
    return send_file(io.BytesIO(output.getvalue().encode("utf-8")),
                     mimetype="text/csv", as_attachment=True, download_name="tramites.csv")

if __name__ == "__main__":
    os.makedirs("uploads/tramites", exist_ok=True)
    os.makedirs("uploads/cvs", exist_ok=True)
    if not os.path.exists(DB):
        import init_db
    app.run(debug=True, port=5000)
