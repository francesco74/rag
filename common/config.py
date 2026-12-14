from __future__ import annotations

import os
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
import socket

load_dotenv()

# I guardrail sotto scattano a import-time, PRIMA che Celery configuri il
# logging. I record di livello WARNING senza handler finiscono comunque su
# stderr tramite logging.lastResort, quindi restano visibili nei log del pod:
# una configurazione incoerente non passa mai sotto silenzio.
_log = logging.getLogger("CONFIG")

def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Helper DRY per il parsing uniforme dei booleani dalle variabili d'ambiente."""
    if not value:
        return default
    return str(value).strip().lower() in {"true", "1", "yes", "y", "on"}

# Valori che spengono il ragionamento del modello (ANSWER_/GRADER_THINKING_LEVEL).
THINKING_OFF = {"off", "none", "0", "false", "no"}


def _thinking_level(value: str | None, default: str) -> str | None:
    """Livello di ragionamento: vuoto = default, off/none/0/false/no = spento (None).

    Con vLLM e Ollama conta solo acceso o spento (enable_thinking del template del
    modello); il livello (MINIMAL, LOW, MEDIUM, HIGH) lo usa Gemini, che senza
    livello lascia decidere al modello."""
    value = (value or "").strip()
    if not value:
        return default
    return None if value.lower() in THINKING_OFF else value


def _parse_set(value: str | None, default: set[str]) -> set[str]:
    """Helper DRY per il parsing di liste comma-separated dalle variabili d'ambiente in set di stringhe."""
    if not value:
        return default
    return {v.strip() for v in value.split(",") if v.strip()}

@dataclass(frozen=True)
class Settings:
    # App Config
    http_timeout_seconds: int
    data_folder: Path
    log_level: str
    
    # RabbitMQ
    broker_host: str
    broker_port: int
    broker_username: str
    broker_password: str
    broker_max_attempts: int

    # DocWSRicerche
    docws_ricerca_endpoint: str
    docws_atti_endpoint: str
    docws_codice_amministrazione: str
    docws_codice_aoo: str
    ws_username: str
    ws_password: str
    ruolo_docws: str

    verify_tls: bool
    soap_version: str

    db_host: str
    db_port: int
    db_user: str
    db_pass: str
    db_name: str

    ocr_model_name: str
    # Fornitore del modello OCR (vedi converter/src/ocr_provider.py): gemini,
    # openai, anthropic, mistral o local. Indipendente da LLM_PROVIDER.
    ocr_provider: str
    ocr_rate_per_minute: int
    ocr_max_attempts: int
    # Il comando del revisore passa a Google Cloud Vision se il modello esterno fallisce.
    ocr_vision_fallback: bool
    # Modello esterno per il comando del revisore, prima di Vision (vedi get_external_fallback). Mai in automatico.
    ocr_external_fallback: bool
    ocr_external_provider: str
    ocr_external_model_name: str
    ocr_external_api_key: str

    api_llm_key: str
    api_secret_key: str
    # Firma i token emessi dal server agli utenti autenticati (sessioni, link
    # temporanei). Deve restare solo sul server: a differenza di
    # API_SECRET_KEY non va mai inviata ai frontend. Vuota = funzioni con
    # login disabilitate.
    auth_secret_key: str
    # Cookie di sessione solo su HTTPS. False solo per lo sviluppo in http
    # su un host diverso da localhost.
    session_cookie_secure: bool

    # Download dei documenti (/files/...). Se valorizzato, l'API autorizza e
    # risponde con X-Accel-Redirect: <prefisso><topic>/<sub_topic>/<file>, e
    # il file lo invia nginx dalla sua location internal (k8s/nginx.yaml).
    # Vuoto: il file lo invia l'API stessa (sviluppo senza nginx).
    files_x_accel_prefix: str
    # Pagina di login proposta a chi apre un documento riservato senza
    # essere autenticato.
    files_login_url: str
    # Revisione: un documento aperto da un revisore è bloccato per gli altri.
    # Il frontend rinnova il blocco finché il documento resta aperto; senza
    # rinnovi (scheda chiusa, PC spento) scade dopo questi secondi.
    review_lock_ttl_seconds: int
    # Protezione del login contro i tentativi ripetuti (review_routes.login).
    # Dopo login_max_failures tentativi falliti di fila sullo stesso nome
    # utente (esistente o no: il blocco non deve rivelare quali esistono),
    # quel nome è bloccato per login_lockout_seconds, anche con la password
    # giusta. Lo stesso per indirizzo IP con login_ip_max_failures, ma solo se
    # trusted_proxy_hops > 0: altrimenti l'API vede l'IP del proxy davanti a
    # sé, uguale per tutti, e un limite per IP bloccherebbe tutti insieme.
    # API per i sistemi esterni (external_routes.py): dimensione massima dei
    # documenti da convertire e ore di conservazione dei lavori di conversione.
    convert_max_upload_mb: int
    # Limite di ogni file caricato dal sito di amministrazione. Va allineato a
    # client_max_body_size di nginx sulla location /api/.
    upload_max_mb: int
    convert_retention_hours: int
    # Sessioni di documenti delle API esterne (external_sessions.py): scadenza
    # dall'ultimo uso, durata massima dalla creazione, limiti per sessione e
    # dimensioni di sezioni (parent) e pezzi (child) in token.
    session_ttl_minutes: int
    session_max_hours: int
    session_max_documents: int
    session_max_tokens: int
    session_parent_chunk_size: int
    session_chunk_size: int
    session_chunk_overlap: int
    login_max_failures: int
    login_lockout_seconds: int
    login_ip_max_failures: int
    # Proxy fidati davanti all'API che aggiungono X-Forwarded-For (in k8s:
    # ingress + nginx = 2). Con 0 (default) l'indirizzo del client è quello
    # della connessione. Un valore troppo alto permette al client di
    # scegliersi l'IP scrivendo X-Forwarded-For.
    trusted_proxy_hops: int

    hostname: str

    qdrant_host: str
    qdrant_port: int

    allowed_origins: list[str]
    # Per quanti secondi un processo dell'API tiene in memoria un sito della chat
    # (dominio -> archivio): le modifiche arrivano a tutti entro questo tempo.
    site_cache_seconds: int
    # Per quanti secondi l'API tiene in Redis le statistiche della home della chat
    # (documenti per serie, /config/stats); 0 = nessuna cache.
    stats_cache_seconds: int

    # Metadati del documento nel contesto del generatore (worker.build_context):
    # oggetto, numero, ufficio... sul primo passaggio di ogni documento, un
    # rimando sugli altri. Si escludono sempre le chiavi di sistema, le
    # intestazioni "Header N" e i campi il cui nome inizia con "_" (riservati
    # all'uso interno, anche per i metadati aggiunti in revisione).
    context_metadata: bool
    # Campi tecnici da non passare al modello.
    context_metadata_exclude: frozenset[str]
    # Valori più lunghi di così vengono accorciati.
    context_metadata_max_value_chars: int

    max_history_items: int

    redis_host: str
    redis_port: int

    allow_general_knowledge: bool

    rerank_size: int
    # Ricerca approfondita (opzione "Ricerca in maniera approfondita" della
    # chat): passaggi tenuti dopo il rerank per ogni sotto-domanda al posto
    # di rerank_size. Più fonti, risposta più lenta e più costosa.
    rerank_max_size: int
    # Ricerca approfondita (deep_search della chat): candidati della ricerca vettoriale
    # moltiplicati per deep_search_size_mult e sezioni garantite per sotto-domanda.
    deep_search_size_mult: float
    deep_search_parents_per_query: int
    rerank_truncate: int
    rerank_batch_size: int
    rerank_max_length: int
    # onnx (modello locale su CPU) oppure vllm (cross-encoder su server, es. DGX).
    rerank_provider: str
    rerank_model_name: Optional[str]
    local_vllm_rerank_base_url: Optional[str]
    rerank_timeout_seconds: float
    # None = nessun tetto esplicito: si usa il massimo del modello. È il default.
    # Un numero qui sarebbe una copia locale di un dato che appartiene al
    # vendor e che diverge in silenzio al primo cambio di
    # ANSWER_GENERATOR_MODEL_NAME. Impostalo solo se hai una ragione specifica
    # per limitare la lunghezza della risposta (non il costo: i token si pagano
    # a consumo, e un troncamento costa PIÙ di una risposta lunga, perché il
    # primo tentativo è inutilizzabile e va rigenerato tutto).
    answer_max_tokens: Optional[int]
    # Resta un intero: qui il tetto NON è una capability da inseguire ma un
    # circuit breaker. Il grader emette un JSON di quattro campi, il rewriter
    # una lista di sottoquery: se uno dei due entra in loop di ripetizione,
    # senza tetto genera fino al soffitto del modello e lo paghi tutto.
    grader_max_tokens: int
    qdrant_syntactic_size: int
    # Parole chiave con più risultati di così non sono selettive: lo scroll
    # ne restituirebbe un campione casuale. Escluse dalla ricerca per parole
    # chiave (worker.safe_keyword_search), restano per vettori e reranker.
    keyword_max_hits: int
    qdrant_semantic_size: int
    qdrant_semantic_threshold: float
    qdrant_concept_threshold: float
    # document_chunks creata con i vettori su disco e una copia int8 in RAM
    # (utils/setup_qdrant.py, utils/migrate_embeddings.py): conta solo alla
    # creazione della collection. La ricerca usa la copia compressa e riordina
    # i migliori qdrant_oversampling x limite risultati con i vettori pieni.
    qdrant_chunks_quantization: bool
    qdrant_oversampling: float
    max_context_chars: int
    max_sub_queries: int
    onnx_model_cache_path: str

    # --- Allocazione del contesto per sottoquery -------------------------------
    # Governano come MAX_CONTEXT_CHARS viene ripartito tra le sottoquery generate
    # dal rewriter (es. un comune per sottoquery). Tarando questi tre valori si
    # ottengono tre politiche diverse SENZA toccare il codice:
    #
    #   Politica          FLOOR   CAP     WEIGHT   Comportamento
    #   ----------------  ------  ------  -------  --------------------------------
    #   Rigida            1.00    1.00    none     Parti uguali. Nessuna sottoquery
    #                                              può essere sacrificata, nemmeno
    #                                              se il suo materiale è debole.
    #   Morbida (default) 0.60    0.40    best     60% diviso equamente (nessuno
    #                                              sotto una soglia minima), 40%
    #                                              pesato sulla rilevanza trovata.
    #   Anti-monopolio    0.00    0.35    best     Tutto sullo score, ma nessuna
    #                                              sottoquery oltre il 35% del
    #                                              contesto totale.
    #
    # ATTENZIONE sul peso: gli score del cross-encoder NON sono nativamente
    # confrontabili tra sottoquery diverse (il reranker valuta la coppia
    # query-documento, quindi due formulazioni diverse producono distribuzioni
    # su scale diverse). La pesatura va letta come euristica di priorità, non
    # come misura assoluta di importanza. Se in rag_metrics vedi che le
    # sottoquery in coda restano cronicamente sotto-servite, la mossa corretta
    # è ALZARE context_floor_ratio, non ritoccare il peso.
    context_floor_ratio: float
    context_cap_ratio: float
    context_score_weight: str
    # Da dove viene la rilevanza dei parent usata per pesare le quote (e per
    # MMR e l'ordine dei core): "rerank" = probabilità del reranker (0..1),
    # "vector" = similarità vettoriale di Qdrant (comportamento precedente).
    context_score_source: str

    # Sforamento tollerato (frazione di max_context_chars) per includere un
    # documento INTERO invece di finestrarlo per pochi caratteri. Non può mai
    # servire ad aggiungere un parent NUOVO: solo a completarne uno già
    # selezionato. Viene usato solo dopo aver esaurito l'avanzo del water-filling.
    context_overflow_ratio: float
    # Tetto invalicabile, espresso come FRAZIONE di max_context_chars anziché in
    # caratteri assoluti. Un tetto assoluto è una bomba a orologeria: basta che
    # qualcuno alzi MAX_CONTEXT_CHARS senza ricordarsi di alzare anche il tetto
    # e build_context comincia a scartare in silenzio la maggior parte dei
    # parent recuperati (con MAX_CONTEXT_CHARS=150000 e un tetto fermo a 45000
    # si perdevano 17 parent su 24, cioè quasi tutto il lavoro di retrieval e
    # reranking già pagato). Legandolo al valore base, l'incoerenza non è più
    # nemmeno rappresentabile.
    context_hard_cap_ratio: float
    # DERIVATO, non letto da env: int(max_context_chars * (1 + ratio)).
    # Resta un campo a sé perché è ciò che il worker legge davvero.
    context_hard_cap_chars: int
    # Dove arretrare il taglio per non spezzare il testo a metà parola/frase:
    # 'sentence' | 'paragraph' | 'none'. Costo zero, nessuna espansione.
    context_snap_boundary: str

    min_prob_threshold: float
    parents_per_query: int
    # Posti extra per pertinenza (worker.retrieve_chunks, passo 5ter): oltre
    # alla quota, parent con probabilità del reranker >= extra_parents_min_prob,
    # fino a max_sub_queries × parents_per_query parent in tutto.
    extra_parents: bool
    extra_parents_min_prob: float
    # Soglia RELATIVA di pertinenza (retrieve_chunks, passi 4 e 5): oltre al primo
    # parent di ogni sottoquery, entra nel contesto solo un parent con probabilità
    # del reranker >= relative_prob_ratio x la migliore della richiesta. 0 = spenta.
    relative_prob_ratio: float

    # Documenti chiesti per data ("la determina più recente", "le ultime 5 delibere"):
    # retrieve_by_date. Quanti documenti senza un numero nella domanda, il massimo,
    # e i candidati per lato (ordinati per data e per somiglianza) quando c'è un argomento.
    date_order_documents: int
    date_order_max_documents: int
    date_order_pool: int

    mmr_similarity_threshold: float
    boilerplate_similarity_threshold: float

    query_rewriter_model_name: str
    answer_generator_model_name: str
    grader_model_name: str

    llm_provider: str

    # Provider usato per gli embedding (vedi common/embedding.py). A differenza
    # di llm_provider NON è "cambiabile a runtime senza conseguenze": i vettori
    # già scritti in Qdrant restano legati al modello/provider con cui sono
    # stati creati. Cambiare questo valore senza rifare l'ingestion completa
    # (su una collection nuova, con dimensione coerente) produce similarità
    # sbagliate in modo silenzioso.
    embedding_provider: str

    # Usati solo quando embedding_provider="local" (vedi LocalEmbeddingProvider
    # in common/embedding.py). Cambiare local_embedding_model non richiede
    # toccare il codice: la dimension del nuovo modello viene letta a runtime
    # da model.get_sentence_embedding_dimension(), non è un valore da
    # sincronizzare qui a mano.
    local_embedding_model: str
    local_embedding_device: str | None  # "cpu" | "cuda" | "mps" | None (auto-detect)

    # Endpoint del server Ollama, usato solo quando LLM_PROVIDER="local" (vedi
    # LocalLLMProvider in llm_provider.py). A differenza di local_embedding_model,
    # NON serve un "local_llm_model" qui: query_rewriter_model_name/
    # answer_generator_model_name/grader_model_name (sotto) esistono già e
    # bastano — con provider="local" contengono un tag Ollama (es. "qwen3:14b")
    # invece di un nome modello Gemini.
    local_llm_host: str

    # Quale backend usare quando LLM_PROVIDER="local": "ollama" (default,
    # sviluppo/basso-concorrenza, sequenziale) o "vllm" (produzione
    # multi-utente, continuous batching — vedi VLLMProvider in llm_provider.py
    # per il perché della soglia). Non tocca LLM_PROVIDER: la scelta resta
    # "sono in locale?" (llm_provider) separata da "con quale motore?"
    # (questo campo), così passare da un backend locale all'altro non cambia
    # nient'altro a valle (query_rewriter_model_name ecc. restano quelli).
    local_llm_backend: str

    # Usati solo con EMBEDDING_PROVIDER="vllm". L'indirizzo serve se il modello
    # di embedding gira su un'istanza vLLM diversa (di norma è così: una istanza,
    # un modello); vuoto = local_vllm_base_url.
    local_vllm_embedding_model: str | None
    local_vllm_embedding_base_url: str | None
    # Solo per i modelli asimmetrici (es. Qwen3-Embedding): il compito, in inglese,
    # premesso alle DOMANDE della ricerca ("Instruct: <compito>\nQuery:<domanda>").
    # Vuota = nessuna istruzione. Vedi VLLMEmbeddingProvider in common/embedding.py.
    embedding_query_instruction: str | None

    # Usati solo quando local_llm_backend="vllm". base_url punta al server
    # OpenAI-compatible esposto da vLLM (es. "http://localhost:8000/v1" —
    # nota il suffisso /v1, diverso dal formato di local_llm_host per Ollama).
    # api_key è quasi sempre superflua in locale (vLLM in genere non
    # autentica); VLLMProvider usa un placeholder se lasciata vuota, perché
    # il client OpenAI pretende comunque una stringa non vuota.
    local_vllm_base_url: str
    local_vllm_api_key: str | None

    # Usata da GeminiEmbeddingProvider (output_dimensionality) e
    # OpenAIEmbeddingProvider (dimensions): entrambi supportano la troncatura
    # del vettore nativo a questa dimensione, a differenza di Mistral (nativo
    # fisso a 1024) e del provider locale (dimension letta dal modello
    # caricato, non troncabile in modo affidabile). Un solo valore condiviso
    # tra i due invece di "768" scritto due volte in embedding.py: se un
    # domani serve una dimensione diversa, cambia qui, non nel codice.
    embedding_dimension: int

    protected_keys: set[str]

    max_reranker_thread: int
    reranker_pool_size: int
    cpu_limit: int
    celery_concurrency: int
    max_allowed_pages: int
    max_model_retries: int
    qdrant_concept_max_hits: int

    id_tipo_iter_atteso: dict[str, set[str]]

    answer_thinking_level: str | None   # None = ragionamento spento
    grader_thinking_level: str | None


def load_settings() -> Settings:
    # L'operatore "or" protegge dalle stringhe vuote. 
    # Es: se HTTP_TIMEOUT_SECONDS="", os.getenv() o 30 restituisce 30.

    auth_secret_key = os.environ.get("AUTH_SECRET_KEY", "").strip()
    context_metadata_exclude_raw = os.environ.get(
        "CONTEXT_METADATA_EXCLUDE",
        "id_sicraweb,id_tipo_iter,percorso_originale,giorni_pubblicazione,classifica",
    )

    allowed_origins_raw = os.environ.get("ALLOWED_ORIGINS")
    allowed_origins = allowed_origins_raw.split(",") if allowed_origins_raw else ["*"]

    # =========================================================================
    # VALORI INTERDIPENDENTI
    # Calcolati qui, prima della costruzione della dataclass, perché il valore
    # di uno vincola quello di un altro: passarli inline nel costruttore
    # renderebbe impossibile validarli l'uno contro l'altro.
    # =========================================================================

    # --- Contesto: il tetto insegue il budget --------------------------------
    max_context_chars = int(os.environ.get("MAX_CONTEXT_CHARS") or 30000)
    context_overflow_ratio = float(os.environ.get("CONTEXT_OVERFLOW_RATIO") or 0.15)
    context_hard_cap_ratio = float(os.environ.get("CONTEXT_HARD_CAP_RATIO") or 0.20)

    # Il tetto deve stare SOPRA l'espansione consentita in fase di allocazione.
    # allocate_context_budget calcola il proprio soffitto come
    #     min(budget * (1 + overflow_ratio), hard_cap_chars)
    # quindi un hard cap più basso dell'overflow taglierebbe SOTTO ciò che è
    # già stato allocato: build_context si troverebbe a scartare parent a cui
    # era stato appena assegnato del budget — di nuovo il bug che questa
    # modifica elimina, solo per un'altra strada.
    rerank_provider = (os.environ.get("RERANK_PROVIDER") or "onnx").strip().lower()
    if rerank_provider not in ("onnx", "vllm", "lessicale"):
        raise ValueError(f"RERANK_PROVIDER='{rerank_provider}' non valido (ammessi: onnx, vllm, lessicale).")

    context_score_source = (os.environ.get("CONTEXT_SCORE_SOURCE") or "rerank").strip().lower()
    if context_score_source not in ("rerank", "vector"):
        _log.warning(
            "CONTEXT_SCORE_SOURCE '%s' non valido (ammessi: rerank, vector): uso 'rerank'.",
            context_score_source,
        )
        context_score_source = "rerank"

    if context_hard_cap_ratio < context_overflow_ratio:
        _log.warning(
            "CONTEXT_HARD_CAP_RATIO (%.2f) è inferiore a CONTEXT_OVERFLOW_RATIO (%.2f): "
            "il tetto taglierebbe sotto l'allocazione. Allineato a %.2f.",
            context_hard_cap_ratio, context_overflow_ratio, context_overflow_ratio,
        )
        context_hard_cap_ratio = context_overflow_ratio

    # round() e non int(): la troncatura darebbe 114999 per 100000 * 1.15, che
    # in un log è solo rumore ma fa perdere tempo a chi cerca di capire perché
    # il tetto non è il numero tondo che si aspettava.
    context_hard_cap_chars = int(round(max_context_chars * (1 + context_hard_cap_ratio)))

    # --- Token di risposta: nessun tetto, per scelta ------------------------
    # Non passando max_tokens al provider, il tetto è quello del modello per
    # definizione: non c'è nessuna costante da tenere allineata a mano e
    # cambiare modello non richiede di ricordarsi niente. Il vecchio
    # ANSWER_MAX_TOKENS_HARD_CAP è stato rimosso: era già inerte in produzione
    # (con ANSWER_MAX_TOKENS=16384 la guardia "max_tokens < hard_cap" era
    # sempre falsa, quindi il retry sul troncamento non poteva scattare).
    # Vuoto, "0" o "auto" -> None. Un intero resta rispettato, per chi ha una
    # ragione specifica per limitare la lunghezza della risposta.
    _answer_tokens_raw = (os.environ.get("ANSWER_MAX_TOKENS") or "").strip().lower()
    if _answer_tokens_raw in ("", "0", "auto", "none", "model"):
        answer_max_tokens = None
    else:
        try:
            answer_max_tokens = int(_answer_tokens_raw)
            if answer_max_tokens <= 0:
                answer_max_tokens = None
        except ValueError:
            _log.warning(
                "ANSWER_MAX_TOKENS=%r non è un intero valido: uso il massimo del modello.",
                _answer_tokens_raw,
            )
            answer_max_tokens = None

    # --- Reranker: il pool non può essere più piccolo dei thread -------------
    # process_single_rerank pesca l'istanza con round-robin su q_idx: se le
    # istanze sono meno dei thread concorrenti, due thread finiscono sulla
    # STESSA InferenceSession, che è ORT_SEQUENTIAL — si serializzano sullo
    # stesso budget di calcolo invece di raddoppiarlo, cioè esattamente il
    # problema per cui il pool era stato introdotto.
    max_reranker_thread = int(os.environ.get("MAX_RERANKER_THREAD") or 2)
    reranker_pool_size = int(os.environ.get("RERANKER_POOL_SIZE") or 1)

    # LLM_PROVIDER=vllm o ollama vale come local con quel backend: si scrive come
    # EMBEDDING_PROVIDER e RERANK_PROVIDER. Un LOCAL_LLM_BACKEND diverso è un errore.
    llm_provider = (os.environ.get("LLM_PROVIDER") or "gemini").strip().lower()
    local_llm_backend = (os.environ.get("LOCAL_LLM_BACKEND") or "").strip().lower()
    if llm_provider in ("vllm", "ollama"):
        if local_llm_backend and local_llm_backend != llm_provider:
            raise ValueError(f"LLM_PROVIDER='{llm_provider}' ma LOCAL_LLM_BACKEND='{local_llm_backend}': "
                             "indicare un solo backend.")
        llm_provider, local_llm_backend = "local", llm_provider
    local_llm_backend = local_llm_backend or "ollama"

    if rerank_provider == "onnx" and reranker_pool_size < max_reranker_thread:
        _log.warning(
            "RERANKER_POOL_SIZE (%d) è inferiore a MAX_RERANKER_THREAD (%d): i thread in "
            "eccesso condividerebbero una sessione ONNX sequenziale, serializzandosi. "
            "Pool allineato a %d istanze (verificare che CPU_LIMIT sia adeguato).",
            reranker_pool_size, max_reranker_thread, max_reranker_thread,
        )
        reranker_pool_size = max_reranker_thread

    return Settings(
        http_timeout_seconds=int(os.getenv("HTTP_TIMEOUT_SECONDS") or 300),
        data_folder=Path(os.getenv("DATA_FOLDER") or Path(__file__).parent.resolve()),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        
        broker_host=os.getenv("BROKER_HOST", "rabbitmq-service.rag.svc.cluster.local"),
        broker_port=int(os.getenv("BROKER_PORT") or 5672),
        broker_username=os.getenv("BROKER_USERNAME", "guest"),
        broker_password=os.getenv("BROKER_PASSWORD", "guest"),
        broker_max_attempts = int(os.environ.get("BROKER_MAX_ATTEMPTS") or 30),
        
        docws_ricerca_endpoint=os.environ["DOCWS_RICERCA_ENDPOINT"],
        docws_atti_endpoint=os.environ["DOCWS_ATTI_ENDPOINT"],
        ws_username=os.getenv("WS_USERNAME", "").strip() or "sicraweb",
        ws_password=os.getenv("WS_PASSWORD", "").strip() or "sicraweb",
        docws_codice_amministrazione=os.environ["DOCWS_CODICE_AMMINISTRAZIONE"],
        docws_codice_aoo=os.environ["DOCWS_CODICE_AOO"],
        ruolo_docws=os.environ["RUOLO_DOCWS"],

        # Valuta correttamente i booleani confrontando la stringa
        verify_tls=_parse_bool(os.getenv("VERIFY_TLS"), default=True),
        soap_version=os.getenv("SOAP_VERSION", "1.1"),

        db_host = os.environ.get("MYSQL_SERVICE_HOST", "localhost"),
        db_port = int(os.environ.get("MYSQL_SERVICE_PORT") or 3306),
        db_user = os.environ.get("MYSQL_USER", "raguser"),
        db_pass = os.environ.get("MYSQL_PASSWORD", ""),
        db_name = os.environ.get("MYSQL_DATABASE", "rag_db"),

        # Il predefinito vale solo per Gemini: gli altri fornitori non hanno quel modello.
        ocr_model_name = os.environ.get("OCR_MODEL_NAME", "").strip() or (
            "gemini-3-flash-preview" if os.environ.get("OCR_PROVIDER", "gemini").strip().lower() in ("", "gemini") else ""),
        ocr_provider = os.environ.get("OCR_PROVIDER", "gemini").strip().lower() or "gemini",
        ocr_rate_per_minute = int(os.environ.get("OCR_RATE_PER_MINUTE") or 10),
        ocr_max_attempts = int(os.environ.get("OCR_MAX_ATTEMPTS") or 6),
        ocr_vision_fallback = os.environ.get("OCR_VISION_FALLBACK", "true").strip().lower() != "false",
        ocr_external_fallback = os.environ.get("OCR_EXTERNAL_FALLBACK", "false").strip().lower() == "true",
        ocr_external_provider = os.environ.get("OCR_EXTERNAL_ALTERNATIVE_PROVIDER", "").strip().lower(),
        ocr_external_model_name = os.environ.get("OCR_EXTERNAL_ALTERNATIVE_MODEL_NAME", "").strip(),
        ocr_external_api_key = os.environ.get("OCR_EXTERNAL_API_KEY", "").strip(),

        api_llm_key = os.environ.get("API_LLM_KEY", "default_key"),
        api_secret_key  = os.environ.get("API_SECRET_KEY", "default_key"),
        auth_secret_key = auth_secret_key,
        session_cookie_secure = os.environ.get("SESSION_COOKIE_SECURE", "true").strip().lower()
                                not in ("0", "false", "no", "off"),
        files_x_accel_prefix = os.environ.get("FILES_X_ACCEL_PREFIX", "").strip(),
        files_login_url = os.environ.get("FILES_LOGIN_URL", "/amministrazione/").strip() or "/amministrazione/",
        review_lock_ttl_seconds = max(60, int(os.environ.get("REVIEW_LOCK_TTL_SECONDS") or 300)),
        convert_max_upload_mb = max(1, int(os.environ.get("CONVERT_MAX_UPLOAD_MB") or 50)),
        upload_max_mb = max(1, int(os.environ.get("UPLOAD_MAX_MB") or 100)),
        convert_retention_hours = max(1, int(os.environ.get("CONVERT_RETENTION_HOURS") or 48)),
        session_ttl_minutes = max(5, int(os.environ.get("SESSION_TTL_MINUTES") or 120)),
        session_max_hours = max(1, int(os.environ.get("SESSION_MAX_HOURS") or 12)),
        session_max_documents = max(1, int(os.environ.get("SESSION_MAX_DOCUMENTS") or 10)),
        session_max_tokens = max(1000, int(os.environ.get("SESSION_MAX_TOKENS") or 500_000)),
        session_parent_chunk_size = max(200, int(os.environ.get("SESSION_PARENT_CHUNK_SIZE") or 1500)),
        session_chunk_size = max(100, int(os.environ.get("SESSION_CHUNK_SIZE") or 500)),
        session_chunk_overlap = max(0, int(os.environ.get("SESSION_CHUNK_OVERLAP") or 100)),
        login_max_failures = max(1, int(os.environ.get("LOGIN_MAX_FAILURES") or 5)),
        login_lockout_seconds = max(60, int(os.environ.get("LOGIN_LOCKOUT_SECONDS") or 900)),
        login_ip_max_failures = max(1, int(os.environ.get("LOGIN_IP_MAX_FAILURES") or 20)),
        trusted_proxy_hops = max(0, int(os.environ.get("TRUSTED_PROXY_HOPS") or 0)),

        hostname = os.environ.get("HOSTNAME", socket.gethostname()),

        qdrant_host = os.environ.get("QDRANT_HOST", "localhost"),
        qdrant_port = int(os.environ.get("QDRANT_PORT") or 6333),

        allowed_origins=allowed_origins,
        site_cache_seconds = int(os.environ.get("SITE_CACHE_SECONDS") or 10),
        stats_cache_seconds = max(0, int(os.environ.get("STATS_CACHE_SECONDS") or 600)),
        context_metadata=os.environ.get("CONTEXT_METADATA", "true").strip().lower()
                         not in ("0", "false", "no", "off"),
        context_metadata_exclude=frozenset(
            k.strip() for k in context_metadata_exclude_raw.split(",") if k.strip()
        ),
        context_metadata_max_value_chars=int(os.environ.get("CONTEXT_METADATA_MAX_VALUE_CHARS") or 200),

        max_history_items = int(os.environ.get("MAX_HISTORY_ITEMS") or 20),

        redis_host = os.environ.get("REDIS_HOST", "localhost"),
        redis_port = int(os.environ.get("REDIS_PORT") or 6379),

        rerank_size = int(os.environ.get("RERANK_SIZE") or 25),
        rerank_max_size = int(os.environ.get("RERANK_MAX_SIZE") or 30),
        deep_search_size_mult = max(1.0, float(os.environ.get("DEEP_SEARCH_SIZE_MULT") or 2.0)),
        deep_search_parents_per_query = max(1, int(os.environ.get("DEEP_SEARCH_PARENTS_PER_QUERY") or 6)),
        rerank_truncate = int(os.environ.get("RERANK_TRUNCATE") or 1200),
        rerank_batch_size = int(os.environ.get("RERANK_BATCH_SIZE") or  4),
        rerank_max_length = int(os.environ.get("RERANK_MAX_LENGTH") or 512),
        rerank_provider = rerank_provider,
        rerank_model_name = os.environ.get("RERANK_MODEL_NAME", "").strip() or None,
        local_vllm_rerank_base_url = os.environ.get("LOCAL_VLLM_RERANK_BASE_URL", "").strip() or None,
        rerank_timeout_seconds = float(os.environ.get("RERANK_TIMEOUT_SECONDS") or 30),
        qdrant_concept_threshold = float(os.environ.get("QDRANT_CONCEPT_THRESHOLD") or 0.80),
        answer_max_tokens = answer_max_tokens,
        # Il grader ora restituisce un JSON strutturato (verdict/reason/
        # missing_targets/note), non più "YES"/"NO": 32 token si troncavano
        # sistematicamente. Su modelli che contano il thinking sullo stesso
        # budget (gemini-3.1-flash-lite) serve margine abbondante.
        grader_max_tokens = int(os.environ.get("GRADER_MAX_TOKENS") or 256),

        allow_general_knowledge = _parse_bool(os.environ.get("ALLOW_GENERAL_KNOWLEDGE"), default=True),

        qdrant_syntactic_size = int(os.environ.get("QDRANT_SYNTACTIC_SIZE") or 20),
        keyword_max_hits = int(os.environ.get("KEYWORD_MAX_HITS") or 1000),
        qdrant_semantic_size = int(os.environ.get("QDRANT_SEMANTIC_SIZE") or 30),

        qdrant_semantic_threshold = float(os.environ.get("QDRANT_SEMANTIC_THRESHOLD") or 0.60),
        qdrant_chunks_quantization = _parse_bool(os.environ.get("QDRANT_CHUNKS_QUANTIZATION"), default=True),
        qdrant_oversampling = max(1.0, float(os.environ.get("QDRANT_OVERSAMPLING") or 2.0)),
        max_context_chars = max_context_chars,
        max_sub_queries = int(os.environ.get("MAX_SUB_QUERIES") or 5),

        # Vedi la tabella delle tre politiche nel commento sulla dataclass.
        context_floor_ratio = float(os.environ.get("CONTEXT_FLOOR_RATIO") or 0.60),
        context_cap_ratio = float(os.environ.get("CONTEXT_CAP_RATIO") or 0.40),
        context_score_weight = (os.environ.get("CONTEXT_SCORE_WEIGHT") or "best").lower(),
        context_score_source = context_score_source,

        context_overflow_ratio = context_overflow_ratio,
        context_hard_cap_ratio = context_hard_cap_ratio,
        context_hard_cap_chars = context_hard_cap_chars,
        context_snap_boundary = (os.environ.get("CONTEXT_SNAP_BOUNDARY") or "sentence").lower(),

        min_prob_threshold = float(os.environ.get("MIN_PROB_THRESHOLD") or 0.02),
        parents_per_query = int(os.environ.get("PARENTS_PER_QUERY") or 4),
        extra_parents = os.environ.get("EXTRA_PARENTS", "true").strip().lower()
                        not in ("0", "false", "no", "off"),
        extra_parents_min_prob = float(os.environ.get("EXTRA_PARENTS_MIN_PROB") or 0.5),
        relative_prob_ratio = max(0.0, min(1.0, float(os.environ.get("RELATIVE_PROB_RATIO") or 0.2))),

        date_order_documents = max(1, int(os.environ.get("DATE_ORDER_DOCUMENTS") or 5)),
        date_order_max_documents = max(1, int(os.environ.get("DATE_ORDER_MAX_DOCUMENTS") or 10)),
        date_order_pool = max(1, int(os.environ.get("DATE_ORDER_POOL") or 40)),

        mmr_similarity_threshold = float(os.environ.get("MMR_SIMILARITY_THRESHOLD") or 0.92),
        boilerplate_similarity_threshold = float(os.environ.get("BOILERPLATE_SIMILARITY_THRESHOLD") or 0.55),

        query_rewriter_model_name = os.environ.get("QUERY_REWRITER_MODEL_NAME", "gemini-3.1-flash-lite"),
        answer_generator_model_name = os.environ.get("ANSWER_GENERATOR_MODEL_NAME", "gemini-3.5-flash"),
        grader_model_name = os.environ.get("GRADER_MODEL_NAME", "gemini-3.1-flash-lite"),

        onnx_model_cache_path = os.environ.get("RERANKER_MODEL_PATH", "./model_cache/mmarco-mMiniLMv2-L12-H384-v1"),

        llm_provider = llm_provider,

        # Default "gemini" per compatibilità con le collection Qdrant già
        # esistenti: chi non imposta la variabile continua a produrre vettori
        # nello stesso spazio vettoriale di prima. Cambiarla richiede una
        # collection nuova e una ingestion completa (vedi embedding_provider
        # nella dataclass sopra).
        embedding_provider = os.environ.get("EMBEDDING_PROVIDER", "gemini").lower(),

        # Letti solo se embedding_provider="local". local_embedding_device
        # vuoto/non impostato -> None -> sentence-transformers auto-rileva
        # l'hardware disponibile (CPU/CUDA/MPS).
        local_embedding_model = os.environ.get("LOCAL_EMBEDDING_MODEL", "").strip() or "BAAI/bge-m3",
        local_embedding_device = os.environ.get("LOCAL_EMBEDDING_DEVICE", "").strip() or None,

        local_llm_host = os.environ.get("LOCAL_LLM_HOST", "").strip() or "http://localhost:11434",

        local_llm_backend = local_llm_backend,

        local_vllm_embedding_model = os.environ.get("LOCAL_VLLM_EMBEDDING_MODEL", "").strip() or None,
        local_vllm_embedding_base_url = os.environ.get("LOCAL_VLLM_EMBEDDING_BASE_URL", "").strip() or None,
        embedding_query_instruction = os.environ.get("EMBEDDING_QUERY_INSTRUCTION", "").strip() or None,
        local_vllm_base_url = os.environ.get("LOCAL_VLLM_BASE_URL", "").strip() or "http://localhost:8000/v1",
        local_vllm_api_key = os.environ.get("LOCAL_VLLM_API_KEY", "").strip() or None,

        # Default 768: dimensione con cui sono state create le collection
        # Qdrant originali (vedi embedding_provider sopra). Cambiarla NON
        # rende automaticamente compatibili le collection esistenti: come per
        # embedding_provider, serve una collection nuova + ingestion completa.
        embedding_dimension = int(os.environ.get("EMBEDDING_DIMENSION", "768")),

        protected_keys = {"topic_id", "sub_topic_id", "source", "parent_id", "content",
                  "parent_index", "child_index", "file_name", "_ingestion_error", "_ingestion_id", "content_hash"},

        max_reranker_thread = max_reranker_thread,
        answer_thinking_level = _thinking_level(os.environ.get("ANSWER_THINKING_LEVEL"), "LOW"),
        grader_thinking_level = _thinking_level(os.environ.get("GRADER_THINKING_LEVEL"), "MINIMAL"),

        reranker_pool_size = reranker_pool_size,

        # Core assegnati al pod (resources.limits.cpu nel deployment K8s), NON
        # letti da os.cpu_count() come unica fonte: quest'ultimo, in un
        # container Kubernetes, riflette i core del nodo host, non il CPU
        # limit imposto via CFS quota/period. Va impostato esplicitamente in
        # CPU_LIMIT nel ConfigMap, allineato al valore numerico di
        # resources.limits.cpu del pod worker (es. "4" -> CPU_LIMIT=4).
        # Se non impostato, ripiega su os.cpu_count() (i core della macchina)
        # come approssimazione — corretto in locale, sovrastimato in K8s.
        cpu_limit = int(os.environ.get("CPU_LIMIT") or os.cpu_count() or 1),

        # Deve combaciare col valore passato a --concurrency nel comando Celery
        # del deployment. Serve a get_reranker_pool() per capire quanti processi
        # Celery condividono gli stessi core (cpu_limit): senza questo, ogni
        # processo dimensionerebbe il proprio pool di reranker assumendo di
        # avere tutti i core del pod per sé, sovrasottoscrivendo quando più
        # processi fanno reranking nello stesso momento.
        celery_concurrency = int(os.environ.get("CELERY_CONCURRENCY") or 1),

        id_tipo_iter_atteso = {
            "decreto_presidenziale": _parse_set(os.environ.get("ID_TIPO_ITER_DECRETO_PRESIDENZIALE"), default={"8"}),
            "decreto_deliberativo": _parse_set(os.environ.get("ID_TIPO_ITER_DECRETO_DELIBERATIVO"), default={"9", "19"}),
        },

        max_allowed_pages = int(os.environ.get("MAX_ALLOWED_PAGES") or 300),

        max_model_retries = int(os.environ.get("MAX_MODEL_RETRIES") or 3),

        qdrant_concept_max_hits = int(os.environ.get("QDRANT_CONCEPT_MAX_HITS") or 3),
    )

settings = load_settings()