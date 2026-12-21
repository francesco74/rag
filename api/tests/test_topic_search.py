"""Test della ricerca negli archivi per i sistemi esterni (POST /external/v1/topics/<topic>/search)
e di GET /external/v1/info: SQLite al posto di MySQL, Qdrant in memoria, embedding finto.
L'indicizzazione si simula scrivendo sezioni e pezzi come farebbe ingest.py.

Uso:  python api/tests/test_topic_search.py      (esce con 1 se qualcosa fallisce)
"""
import hashlib, json, os, pathlib, re, sqlite3, sys, tempfile, uuid, warnings

TMP = pathlib.Path(tempfile.mkdtemp())
warnings.filterwarnings("ignore", message="Local mode performs exact")  # search_params senza effetto in memoria
os.environ.update(AUTH_SECRET_KEY="x" * 40, API_SECRET_KEY="chiave-chat", DATA_FOLDER=str(TMP), DOCWS_RICERCA_ENDPOINT="u",
                  DOCWS_ATTI_ENDPOINT="u", DOCWS_CODICE_AMMINISTRAZIONE="u", DOCWS_CODICE_AOO="u", RUOLO_DOCWS="u",
                  LOG_LEVEL="CRITICAL", RERANK_PROVIDER="lessicale")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "api" / "src"), str(ROOT)]
DB_PATH = str(TMP / "db.sqlite")


def translate(sql):
    sql = sql.replace("%s", "?")
    sql = sql.replace("NOW() - INTERVAL 60 SECOND", "datetime(CURRENT_TIMESTAMP, '-60 seconds')")
    return sql.replace("NOW()", "CURRENT_TIMESTAMP").replace("active = TRUE", "active = 1")


class Cur:
    def __init__(self, c, d): self.c, self.d = c.cursor(), d
    def execute(self, sql, p=()): self.c.execute(translate(sql), p); self.rowcount = self.c.rowcount
    def _row(self, r): return dict(zip([x[0] for x in self.c.description], r)) if self.d else r
    def fetchone(self):
        r = self.c.fetchone(); return self._row(r) if r else None
    def fetchall(self): return [self._row(r) for r in self.c.fetchall()] if self.c.description else []
    def close(self): pass


class Conn:
    def __init__(self): self.c = sqlite3.connect(DB_PATH)
    def cursor(self, dictionary=False): return Cur(self.c, dictionary)
    def commit(self): self.c.commit()
    def rollback(self): self.c.rollback()
    def close(self): self.c.close()
    def is_connected(self): return True
    def ping(self, **k): pass


import common.db_logger as dbl  # noqa: E402
dbl.init_db_pool = lambda: None
dbl.get_db_connection = lambda: Conn()

c = sqlite3.connect(DB_PATH)
c.executescript("""
CREATE TABLE topics (topic_id TEXT PRIMARY KEY, description TEXT, public_access INT DEFAULT 0, personal_data_allowed INT DEFAULT 1);
CREATE TABLE sub_topics (topic_id TEXT, sub_topic_id TEXT, description TEXT);
CREATE TABLE parent_documents (id TEXT, topic_id TEXT, sub_topic_id TEXT, source TEXT, file_name TEXT,
  parent_index INT, content TEXT, metadata TEXT);
CREATE TABLE external_api_keys (id INTEGER PRIMARY KEY, name TEXT, key_hash TEXT, key_prefix TEXT, active INT DEFAULT 1,
  created_at TIMESTAMP, expires_at TIMESTAMP, last_used_at TIMESTAMP);
CREATE TABLE external_api_key_topics (key_id INT, topic_id TEXT);
INSERT INTO topics VALUES ('atti', 'Atti', 0, 0), ('normativa', 'Normativa', 0, 1), ('riservato', 'Altro', 0, 1);
INSERT INTO sub_topics VALUES ('atti', 'delibere', 'Delibere'), ('atti', 'determine', 'Determine'),
  ('normativa', 'leggi', 'Leggi');
""")
for i, name, topics in ((1, "chiave-aura", ["atti", "normativa"]), (2, "chiave-solo-normativa", ["normativa"])):
    c.execute("INSERT INTO external_api_keys (id, name, key_hash, key_prefix) VALUES (?,?,?,?)",
              (i, name, hashlib.sha256(name.encode()).hexdigest(), name[:4]))
    c.executemany("INSERT INTO external_api_key_topics VALUES (?,?)", [(i, t) for t in topics])
c.commit()

from qdrant_client import QdrantClient, models  # noqa: E402
import app as api_app  # noqa: E402
import external_routes as ex  # noqa: E402
import external_search as es  # noqa: E402
import session_search  # noqa: E402
import topic_search  # noqa: E402

DIM = 32
q = QdrantClient(":memory:")
q.create_collection(topic_search.QDRANT_COLLECTION,
                    vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))


def fake_vector(text):
    """Embedding finto: parole in un vettore di DIM posizioni (testi con parole comuni sono vicini)."""
    v = [0.0] * DIM
    for w in re.findall(r"\w+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    return v if any(v) else [1.0] + [0.0] * (DIM - 1)


session_search._embed_query = fake_vector
topic_search._embed_query = fake_vector
es._qdrant = lambda: q


def index(topic, sub, source, file_name, sections, meta=None):
    """Quello che fa ingest.py: sezioni in parent_documents, pezzi (uno o più per sezione) in Qdrant."""
    meta = meta or {}
    points = []
    for p_idx, chunks in enumerate(sections):
        pid = str(uuid.uuid4())
        heading = {"Header 1": f"Sezione {p_idx + 1}"}
        c.execute("INSERT INTO parent_documents VALUES (?,?,?,?,?,?,?,?)",
                  (pid, topic, sub, source, file_name, p_idx, "\n".join(chunks),
                   json.dumps({**heading, **meta, "_ingestion_id": "x", "vuoto": ""})))
        for c_idx, text in enumerate(chunks):
            points.append(models.PointStruct(id=str(uuid.uuid4()), vector=fake_vector(text), payload={
                **heading, **meta, "parent_id": pid, "topic_id": topic, "sub_topic_id": sub, "source": source,
                "file_name": file_name, "child_index": c_idx, "content": text,
                "content_hash": hashlib.md5(text.encode()).hexdigest()}))
    c.commit()
    q.upsert(topic_search.QDRANT_COLLECTION, points=points)


index("atti", "delibere", "direct://delibere/45.pdf", "Delibera_45.pdf", [
    ["Approvazione del progetto di efficientamento energetico dell'ospedale di Forlì.",
     "Impianto fotovoltaico da 200 kW sulla copertura del padiglione Morgagni."],
    ["Il quadro economico prevede 1.200.000 euro, di cui 300.000 per l'impianto fotovoltaico."],
], {"numero": "45", "data": "2025-03-01", "oggetto": "Efficientamento energetico"})
index("atti", "determine", "direct://determine/12.pdf", "Determina_12.pdf", [
    ["Affidamento della manutenzione degli impianti di climatizzazione delle sedi di Ravenna."],
], {"numero": "12", "data": "2023-06-15"})
index("atti", "determine", "direct://determine/senza-data.pdf", "Determina_senza_data.pdf", [
    ["Affidamento della manutenzione degli impianti elevatori, senza data di catalogo."],
])
index("normativa", "leggi", "direct://leggi/dlgs36.pdf", "DLgs_36_2023.pdf", [
    ["Art. 50 – Procedure per l'affidamento. Affidamento diretto per lavori di importo inferiore a 150.000 euro."],
])
index("riservato", "s", "direct://z.pdf", "Segreto.pdf", [["Impianto fotovoltaico segreto: non deve uscire."]])

cl = api_app.app.test_client()
H = lambda k: {"Authorization": f"Bearer {k}"}
A, B = H("chiave-aura"), H("chiave-solo-normativa")
FAILED = []


def check(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond: FAILED.append(msg)


def search(topic="atti", headers=A, **body):
    return cl.post(f"/external/v1/topics/{topic}/search", headers=headers, json=body)


# --- /info
r = cl.get("/external/v1/info", headers=A)
check(r.status_code == 200 and r.json["capabilities"]["topic_search"] is True, "info: ricerca negli archivi dichiarata")
check(r.json["capabilities"]["topic_upload"] is False and r.json["limits"]["max_top_k"] == es.MAX_TOP_K,
      "info: caricamento non ancora offerto, limiti")
check(cl.get("/external/v1/info").status_code == 401, "info senza credenziale -> 401")

# --- autenticazione e validazione
check(search(query="fotovoltaico", headers={}).status_code == 401, "ricerca senza credenziale -> 401")
check(search(query="fotovoltaico", headers=H("sbagliata")).status_code == 401, "chiave sbagliata -> 401")
check(search(query="fotovoltaico", headers=B).status_code == 403, "topic non abilitato per la chiave -> 403")
check(search("riservato", query="fotovoltaico").status_code == 403, "topic riservato -> 403")
check(search().status_code == 400, "senza domanda -> 400")
check(search(query="   ").status_code == 400, "domanda vuota -> 400")
check(search(query="x" * (es.MAX_QUERY_CHARS + 1)).status_code == 400, "domanda troppo lunga -> 400")
check(search(query="x", top_k="tanti").status_code == 400, "top_k non numerico -> 400")
check(search(query="x", sub_topic_ids="delibere").status_code == 400, "sub_topic_ids non lista -> 400")
check(search(query="x", allowed_sub_topic_ids=[1]).status_code == 400, "allowed_sub_topic_ids non stringhe -> 400")
check(search(query="x", date_from="01/03/2025").status_code == 400, "data non ISO -> 400")
check(search(query="x", date_from="2025-02-30").status_code == 400, "data inesistente -> 400")
check(search(query="x", date_from="2025-12-31", date_to="2025-01-01").status_code == 400, "date invertite -> 400")
check(search(query="x", include_undated="no").status_code == 400, "include_undated non booleano -> 400")
check(cl.post("/external/v1/topics/atti/search", headers=A, data="non json").status_code == 400, "corpo non JSON -> 400")

# --- ricerca
r = search(query="impianto fotovoltaico sul padiglione")
check(r.status_code == 200 and r.json["topic_id"] == "atti" and r.json["reranker"] == "lessicale", "ricerca: 200, riordino lessicale")
p = r.json["passages"]
check(p and p[0]["file_name"] == "Delibera_45.pdf" and p[0]["parent_index"] == 0, "primo passaggio: la sezione giusta")
parents = [(x["document_id"], x["parent_index"]) for x in p]
check(len(parents) == len(set(parents)), "una sola voce per sezione (due pezzi della stessa sezione)")
check("padiglione Morgagni" in p[0]["content"] and "efficientamento" in p[0]["content"], "testo della sezione intera")
check(p[0]["headings"] == {"Header 1": "Sezione 1"}, "intestazioni della sezione")
check(p[0]["metadata"] == {"numero": "45", "data": "2025-03-01", "oggetto": "Efficientamento energetico"},
      "metadati utili (senza Header, campi tecnici e vuoti)")
check(all(0 <= x["score"] <= 1 for x in p) and [x["score"] for x in p] == sorted((x["score"] for x in p), reverse=True),
      "punteggi 0..1 in ordine")
check(all(x["file_name"] != "Segreto.pdf" for x in p), "nessun passaggio di un altro topic")
check(r.json["personal_data_allowed"] is False, "personal_data_allowed del topic (atti: no)")

doc = cl.get(f"/external/v1/topics/atti/documents/{p[0]['document_id']}", headers=A)
check(doc.status_code == 200 and doc.json["file_name"] == "Delibera_45.pdf", "document_id rileggibile con /documents/<id>")
ids = {d["id"] for d in cl.get("/external/v1/topics/atti/documents", headers=A).json["items"]}
check(all(x["document_id"] in ids for x in p), "document_id come in /topics/<topic>/documents")

r = search(query="impianto", top_k=1)
check(len(r.json["passages"]) == 1, "top_k rispettato")
r = search(query="impianto", top_k=500)
check(r.status_code == 200 and len(r.json["passages"]) <= es.MAX_TOP_K, "top_k oltre il massimo ridotto")

r = search("normativa", query="art. 50 affidamento diretto 150.000", headers=B)
check(r.status_code == 200 and r.json["passages"][0]["file_name"] == "DLgs_36_2023.pdf"
      and r.json["personal_data_allowed"] is True, "altra chiave, altro topic")

# --- sottocategorie e filtro per utente
r = search(query="affidamento manutenzione impianti", sub_topic_ids=["delibere"])
check(r.json["passages"] and all(x["sub_topic_id"] == "delibere" for x in r.json["passages"]), "sub_topic_ids filtra")
r = search(query="affidamento manutenzione impianti", allowed_sub_topic_ids=["determine"])
check(r.json["passages"] and all(x["sub_topic_id"] == "determine" for x in r.json["passages"]),
      "allowed_sub_topic_ids filtra")
r = search(query="affidamento manutenzione impianti", sub_topic_ids=["delibere"], allowed_sub_topic_ids=["determine"])
check(r.status_code == 200 and r.json["passages"] == [], "intersezione vuota: nessun passaggio")
r = search(query="affidamento", allowed_sub_topic_ids=[])
check(r.status_code == 200 and r.json["passages"] == [], "nessuna sottocategoria ammessa: nessun passaggio")

# --- date
r = search(query="affidamento manutenzione impianti", date_from="2024-01-01")
names = {x["file_name"] for x in r.json["passages"]}
check("Determina_12.pdf" not in names and "Determina_senza_data.pdf" in names,
      "date_from: esclusi i documenti più vecchi, tenuti quelli senza data")
r = search(query="affidamento manutenzione impianti", date_from="2024-01-01", include_undated=False)
names = {x["file_name"] for x in r.json["passages"]}
check("Determina_senza_data.pdf" not in names and "Determina_12.pdf" not in names, "include_undated=false")
r = search(query="affidamento manutenzione impianti climatizzazione", date_from="2023-06-15", date_to="2023-06-15",
           include_undated=False)
check([x["file_name"] for x in r.json["passages"]] == ["Determina_12.pdf"], "intervallo di un giorno, estremi compresi")

# --- ricerca per parole: un termine raro trovato anche se i vettori non bastano
r = search(query="Morgagni", top_k=3)
check(any("Morgagni" in x["content"] for x in r.json["passages"]), "ricerca per parole (termine raro)")

# --- sezione rimasta in Qdrant senza riga in MySQL: saltata
c.execute("DELETE FROM parent_documents WHERE file_name = 'Determina_12.pdf'"); c.commit()
r = search(query="climatizzazione Ravenna")
check(r.status_code == 200 and all(x["file_name"] != "Determina_12.pdf" for x in r.json["passages"]),
      "punto senza sezione in MySQL ignorato")

# --- indice non disponibile -> 503
original = es._qdrant
class Broken:
    def query_points(self, *a, **k): raise RuntimeError("qdrant giù")
es._qdrant = lambda: Broken()
check(search(query="impianto").status_code == 503, "indice non disponibile -> 503")
es._qdrant = original

# --- colonna personal_data_allowed assente (prima della migrazione): si assume True
c.executescript("CREATE TABLE t2 AS SELECT topic_id, description, public_access FROM topics; DROP TABLE topics;"
                "ALTER TABLE t2 RENAME TO topics;")
check(search(query="impianto").json["personal_data_allowed"] is True, "senza la colonna personal_data_allowed")

print("\nRISULTATO:", "TUTTO OK" if not FAILED else f"{len(FAILED)} FALLITI")
sys.exit(1 if FAILED else 0)
