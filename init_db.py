import sqlite3, os

os.makedirs("uploads/tramites", exist_ok=True)
os.makedirs("uploads/cvs", exist_ok=True)
os.makedirs("ml/models", exist_ok=True)
os.makedirs("data", exist_ok=True)

conn = sqlite3.connect("municipal.db")
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS tramites (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ciudadano TEXT,
  tipo TEXT,
  descripcion TEXT,
  archivo_path TEXT,
  prioridad_pred TEXT,
  score REAL,
  estado TEXT DEFAULT 'Recibido',
  creado_en TEXT DEFAULT (datetime('now','localtime'))
);
""")

cur.execute("""
CREATE TABLE IF NOT EXISTS notificaciones (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  tramite_id INTEGER,
  canal TEXT,
  mensaje TEXT,
  enviado_en TEXT DEFAULT (datetime('now','localtime'))
);
""")

cur.execute("""
CREATE TABLE IF NOT EXISTS cvs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  postulante TEXT,
  archivo_path TEXT,
  texto TEXT,
  score REAL,
  creado_en TEXT DEFAULT (datetime('now','localtime'))
);
""")

conn.commit()
conn.close()
print("✅ Base de datos municipal.db lista.")
