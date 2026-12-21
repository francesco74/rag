"""
Ricerca negli archivi e capacità, per i sistemi esterni (stessa autenticazione di external_routes.py).

    GET  /external/v1/info                     capacità e limiti di queste API
    POST /external/v1/topics/<topic>/search    passaggi pertinenti di un topic abilitato per la chiave

Il rag cerca, non genera: come per le sessioni, la risposta la scrive l'LLM del sistema
esterno. `document_id` è lo stesso di /topics/<topic>/documents, così il chiamante può
rileggere il documento intero. Ricerca: topic_search.py.
"""

import re
from datetime import date

from flask import g, jsonify, request

import review_routes
import topic_search
from external_routes import HEADER_KEY_RE, _check_topic, _document_id, _useful_metadata, bp, log
from review_routes import ApiError, Db, _parse_json

API_NAME = "external/v1"
MAX_TOP_K = 20
DEFAULT_TOP_K = 8
MAX_QUERY_CHARS = 2000
MAX_SUB_TOPICS = 100
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _qdrant():
    return review_routes.qdrant()


@bp.route("/info", methods=["GET"])
def info():
    """Per i client che si adattano: che cosa offre questo rag, senza dover provare le rotte."""
    return jsonify({
        "api": API_NAME,
        "capabilities": {
            "topic_search": True,       # POST /topics/<topic>/search
            "topic_documents": True,    # GET /topics/<topic>/documents[/<id>]
            "sessions": True,           # /sessions
            "convert": True,            # /convert
            "user_filters": True,       # allowed_sub_topic_ids nella ricerca
            "topic_upload": False,      # caricamento nei topic per API: non ancora
        },
        "limits": {"max_top_k": MAX_TOP_K, "max_query_chars": MAX_QUERY_CHARS},
    })


def _string_list(body, name):
    value = body.get(name)
    if value is None:
        return None
    if (not isinstance(value, list) or len(value) > MAX_SUB_TOPICS
            or not all(isinstance(x, str) and x.strip() for x in value)):
        raise ApiError(400, f"{name} deve essere una lista di identificativi (al massimo {MAX_SUB_TOPICS})")
    return list(dict.fromkeys(x.strip() for x in value))


def _iso_date(body, name):
    value = body.get(name)
    if value in (None, ""):
        return None
    if not isinstance(value, str) or not DATE_RE.match(value):
        raise ApiError(400, f"{name} deve essere una data AAAA-MM-GG")
    try:
        date.fromisoformat(value)
    except ValueError:
        raise ApiError(400, f"{name} non è una data valida")
    return value


def _personal_data_allowed(db, topic_id):
    # SELECT *: prima della migrazione la colonna personal_data_allowed non c'è (come rag/prompts.py).
    row = db.one("SELECT * FROM topics WHERE topic_id = %s", (topic_id,)) or {}
    allowed = row.get("personal_data_allowed")
    return True if allowed is None else bool(allowed)


@bp.route("/topics/<topic_id>/search", methods=["POST"])
def search_topic(topic_id):
    """
    JSON: {query, top_k?, sub_topic_ids?, allowed_sub_topic_ids?, date_from?, date_to?, include_undated?}

    sub_topic_ids: le sottocategorie chieste (come il filtro della chat).
    allowed_sub_topic_ids: le sottocategorie che l'utente del sistema esterno può leggere, calcolate
        dal chiamante con i propri permessi: il rag le applica come filtro obbligatorio, insieme al
        topic. Con entrambe vale l'intersezione; se è vuota la risposta non ha passaggi.
    """
    _check_topic(topic_id)
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ApiError(400, "Corpo JSON mancante o non valido")
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ApiError(400, "Manca la domanda (query)")
    if len(query) > MAX_QUERY_CHARS:
        raise ApiError(400, f"Domanda troppo lunga (massimo {MAX_QUERY_CHARS} caratteri)")
    try:
        top_k = min(MAX_TOP_K, max(1, int(body.get("top_k", DEFAULT_TOP_K))))
    except (TypeError, ValueError):
        raise ApiError(400, "top_k deve essere un numero")
    requested = _string_list(body, "sub_topic_ids")
    allowed = _string_list(body, "allowed_sub_topic_ids")
    date_from, date_to = _iso_date(body, "date_from"), _iso_date(body, "date_to")
    if date_from and date_to and date_from > date_to:
        raise ApiError(400, "date_from è dopo date_to")
    include_undated = body.get("include_undated", True)
    if not isinstance(include_undated, bool):
        raise ApiError(400, "include_undated deve essere true o false")

    if allowed is not None:
        sub_topic_ids = [s for s in requested if s in allowed] if requested is not None else allowed
    else:
        sub_topic_ids = requested

    with Db() as db:
        personal_data_allowed = _personal_data_allowed(db, topic_id)
    response = {"topic_id": topic_id, "passages": [], "reranker": None,
                "personal_data_allowed": personal_data_allowed}
    if sub_topic_ids is not None and not sub_topic_ids:
        return jsonify(response)  # nessuna sottocategoria ammessa fra quelle chieste

    try:
        sections, reranker = topic_search.search(
            _qdrant(), topic_id, query.strip(), top_k, sub_topic_ids=sub_topic_ids,
            date_from=date_from, date_to=date_to, include_undated=include_undated)
    except ApiError:
        raise
    except Exception as e:
        log.error(f"[{g.api_key['name']}] ricerca nel topic '{topic_id}' non riuscita: {e}", exc_info=True)
        raise ApiError(503, "Ricerca non disponibile (indice o embedding). Riprova.")
    response["reranker"] = reranker
    if sections:
        ids = [s["parent_id"] for s in sections]
        with Db() as db:
            rows = db.all(
                "SELECT id, topic_id, sub_topic_id, source, file_name, parent_index, content, metadata "
                f"FROM parent_documents WHERE id IN ({', '.join(['%s'] * len(ids))})", tuple(ids))
        by_id = {r["id"]: r for r in rows if r["topic_id"] == topic_id}
        for s in sections:
            r = by_id.get(s["parent_id"])
            if not r:
                continue  # punto rimasto in Qdrant senza sezione in MySQL
            meta = _parse_json(r["metadata"])
            response["passages"].append({
                "document_id": _document_id(r["sub_topic_id"], r["source"]),
                "sub_topic_id": r["sub_topic_id"],
                "file_name": r["file_name"],
                "parent_index": r["parent_index"],
                "content": r["content"],
                "headings": {k: v for k, v in meta.items() if HEADER_KEY_RE.match(k) and v},
                "metadata": _useful_metadata(r["metadata"]),
                "score": s["score"],
            })
    log.info(f"[{g.api_key['name']}] ricerca nel topic '{topic_id}': {len(response['passages'])} passaggi")
    return jsonify(response)
