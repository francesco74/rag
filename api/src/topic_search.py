"""
Ricerca negli archivi (collection document_chunks) per le API esterne: passaggi, non risposte.

Come la ricerca nelle sessioni (session_search.py) gira nell'API e non nel worker Celery,
per non mettersi in coda dietro le domande della chat. Passi:
  1. ricerca vettoriale sui pezzi del topic (e delle sottocategorie e date chieste);
  2. ricerca per parole (indice full-text su content) per i termini rari, i numeri
     di articolo e le sigle;
  3. riordino: cross-encoder su vLLM con RERANK_PROVIDER=vllm, altrimenti lessicale
     (anche come ripiego se vLLM non risponde): session_search.rerank;
  4. una sola voce per sezione (parent_id).

Niente riscrittura della domanda, generazione, grader, cache semantica né omissis: il
sistema esterno scrive la risposta con il proprio LLM e ne risponde (vedi
`personal_data_allowed` nella risposta della rotta). Il filtro sul topic lo mette sempre il
server; quello sulle sottocategorie ammesse per l'utente (`allowed_sub_topic_ids`) pure.
"""

import logging

from qdrant_client import models

from common.config import settings
from session_search import CANDIDATES, KEYWORD_CANDIDATES, _embed_query, keyword_terms, rerank

log = logging.getLogger("external_api")

QDRANT_COLLECTION = "document_chunks"  # come rag.state, senza importare lo stato del worker
DATE_FIELD = "data"                     # data di catalogo, indicizzata DATETIME (utils/setup_qdrant.py)


def build_filter(topic_id, sub_topic_ids=None, date_from=None, date_to=None, include_undated=True):
    """Condizioni obbligatorie: topic, sottocategorie, intervallo di date sul campo `data`."""
    must = [models.FieldCondition(key="topic_id", match=models.MatchValue(value=topic_id))]
    if sub_topic_ids:
        must.append(models.FieldCondition(key="sub_topic_id", match=models.MatchAny(any=list(sub_topic_ids))))
    if date_from or date_to:
        in_range = models.FieldCondition(key=DATE_FIELD, range=models.DatetimeRange(gte=date_from, lte=date_to))
        if include_undated:
            # Come la chat: un documento senza data non si esclude per assenza del dato.
            must.append(models.Filter(should=[
                in_range, models.IsEmptyCondition(is_empty=models.PayloadField(key=DATE_FIELD))]))
        else:
            must.append(in_range)
    return models.Filter(must=must)


def search(client, topic_id, query, top_k, sub_topic_ids=None, date_from=None, date_to=None,
           include_undated=True):
    """
    Sezioni pertinenti: lista di {parent_id, score} in ordine, al massimo top_k, e il nome del
    riordino usato. Testo e metadati delle sezioni li aggiunge il chiamante (MySQL).
    """
    flt = build_filter(topic_id, sub_topic_ids, date_from, date_to, include_undated)
    vector = _embed_query(query)
    hits = client.query_points(
        collection_name=QDRANT_COLLECTION, query=vector, query_filter=flt, limit=CANDIDATES,
        with_payload=True,
        search_params=models.SearchParams(quantization=models.QuantizationSearchParams(
            rescore=True, oversampling=settings.qdrant_oversampling)),
    ).points
    candidates = {h.id: h for h in hits}
    words = keyword_terms(query)
    if words:
        try:
            records, _ = client.scroll(
                collection_name=QDRANT_COLLECTION, limit=KEYWORD_CANDIDATES, with_payload=True,
                scroll_filter=models.Filter(must=flt.must, should=[
                    models.FieldCondition(key="content", match=models.MatchText(text=w)) for w in words]))
            for r in records:
                candidates.setdefault(r.id, r)
        except Exception as e:
            log.warning(f"Ricerca per parole nel topic '{topic_id}' non riuscita: {e}")
    candidates = {k: p for k, p in candidates.items() if p.payload and p.payload.get("parent_id")}
    if not candidates:
        return [], None
    ordered, used = rerank(query, list(candidates.values()))
    sections, seen = [], set()
    for point, score in ordered:
        pid = point.payload["parent_id"]
        if pid in seen:
            continue
        seen.add(pid)
        sections.append({"parent_id": pid, "score": round(float(score), 4)})
        if len(sections) >= top_k:
            break
    # Nei log niente testo della domanda, come per le sessioni.
    log.info(f"Ricerca nel topic '{topic_id}': {len(candidates)} candidati, {len(sections)} sezioni, "
             f"riordino {used}.")
    return sections, used
