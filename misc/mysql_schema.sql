    --
    -- Struttura della tabella `chat_feedback`
    --

    CREATE TABLE `chat_feedback` (
      `id` int NOT NULL AUTO_INCREMENT PRIMARY KEY,
      `timestamp` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
      `topic_id` varchar(255) DEFAULT NULL,
      `user_query` text,
      `ai_response` text,
      `rating` int DEFAULT NULL,
      `chat_history` json DEFAULT NULL,
      `comment` text DEFAULT NULL,
      `reviewed` tinyint(1) DEFAULT '0'
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

    -- --------------------------------------------------------

    --
    -- Struttura della tabella `topics`
    --

    CREATE TABLE `topics` (
      `topic_id` varchar(100) NOT NULL PRIMARY KEY,
      `description` text NOT NULL,
      `created_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
      `aliases` text,
      `prompt` varchar(100) DEFAULT NULL,
      -- Documenti originali scaricabili da chiunque (TRUE) o solo da utenti
      -- autenticati e abilitati all'archivio (FALSE), vedi api/src/files_routes.py
      `public_access` BOOLEAN NOT NULL DEFAULT FALSE,
      -- Dati personali ammessi nelle risposte (TRUE) o sostituiti con omissis
      -- (FALSE), vedi remove_personal_data in api/src/rag/generation.py
      `personal_data_allowed` BOOLEAN NOT NULL DEFAULT TRUE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

    CREATE TABLE IF NOT EXISTS `sub_topics` (
      `id` int NOT NULL AUTO_INCREMENT PRIMARY KEY,
      `topic_id` varchar(100) NOT NULL,
      `sub_topic_id` varchar(100) NOT NULL,
      `description` varchar(255) NOT NULL,
      `description_long` varchar(255) NOT NULL,
      `chunk_size` int DEFAULT NULL,     
      `chunk_overlap` int DEFAULT 50,
      `parent_chunk_size` int DEFAULT 1500,
      `use_markdown_splitter` TINYINT(1) DEFAULT 1,
      UNIQUE KEY `unique_sub_topic` (`topic_id`, `sub_topic_id`),
      CONSTRAINT `fk_sub_topics_topic_id` 
        FOREIGN KEY (`topic_id`) 
        REFERENCES `topics` (`topic_id`) 
        ON DELETE CASCADE 
        ON UPDATE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

    CREATE TABLE IF NOT EXISTS system_logs (
        log_id BIGINT AUTO_INCREMENT PRIMARY KEY,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        log_level VARCHAR(15) NOT NULL,       -- e.g., 'ERROR', 'CRITICAL', 'WARNING'
        message TEXT NOT NULL,                -- The actual log message (TEXT to hold stack traces)
        file_name VARCHAR(255),               -- The python script name
        line_no INT,                          -- The line number where the error occurred
        pod_name VARCHAR(255) DEFAULT NULL,   -- The Kubernetes Pod name
        
        -- Indexes for faster querying when your log table grows
        INDEX idx_log_level (log_level),
        INDEX idx_created_at (created_at)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

    CREATE TABLE IF NOT EXISTS parent_documents (
        id VARCHAR(36) PRIMARY KEY,
        topic_id VARCHAR(255) NOT NULL,
        sub_topic_id VARCHAR(255) NOT NULL,
        source VARCHAR(255) NOT NULL,
        file_name VARCHAR(255),
        parent_index INT,
        content LONGTEXT NOT NULL,
        metadata JSON,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
        INDEX idx_search (source, topic_id, sub_topic_id),
        -- Download dei documenti: /files/<topic>/<sub_topic>/<file_name>
        INDEX idx_file (topic_id, sub_topic_id, file_name)
    );

    -- Tabella metriche per il RAG: una riga per ogni task processato da process_rag_query.
-- Segue lo stesso pattern di chat_feedback già presente nel DB.

  CREATE TABLE IF NOT EXISTS rag_metrics (
      id BIGINT AUTO_INCREMENT PRIMARY KEY,

      task_id VARCHAR(64) NOT NULL,
      topic_id VARCHAR(128),
      query_preview VARCHAR(255),

      cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
      is_satisfactory BOOLEAN,

      total_attempts TINYINT NOT NULL DEFAULT 0,
      duration_ms INT,

      -- Dettaglio per-tentativo: lista di oggetti con attempt, standalone_query,
      -- semantic_size, semantic_threshold, mmr_lambda, n_parent_candidates,
      -- n_mmr_candidates, n_mmr_penalized, n_parents_selected, n_parents_final.
      -- Vuoto ([]) per i cache hit, dato che non passano dal retrieval.
      attempts_detail JSON,

      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

      INDEX idx_task_id (task_id),
      INDEX idx_topic_created (topic_id, created_at),
      INDEX idx_created_at (created_at)
  ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

--  ==============================================================================
-- QUERY DI ESEMPIO PER L'ANALISI
-- ==============================================================================
 
-- 1. Quante query su 100 arrivano a ciascun numero di tentativi (cache hit esclusi)
-- SELECT total_attempts, COUNT(*) AS n, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct
-- FROM rag_metrics
-- WHERE cache_hit = FALSE AND created_at > NOW() - INTERVAL 7 DAY
-- GROUP BY total_attempts;
 
-- 2. Tasso di cache hit nel tempo
-- SELECT DATE(created_at) AS day, AVG(cache_hit) AS cache_hit_rate, COUNT(*) AS n
-- FROM rag_metrics
-- GROUP BY DATE(created_at)
-- ORDER BY day DESC;
 
-- 3. Quante volte MMR sceglie un parent "penalizzato" (segnale di redistribuzione
--    che sta comunque scegliendo qualcosa di simile a ciò che ha già in quota)
-- SELECT
--   JSON_EXTRACT(attempt, '$.attempt') AS attempt_n,
--   AVG(JSON_EXTRACT(attempt, '$.n_mmr_penalized') / NULLIF(JSON_EXTRACT(attempt, '$.n_mmr_candidates'), 0)) AS penalized_ratio
-- FROM rag_metrics, JSON_TABLE(attempts_detail, '$[*]' COLUMNS (attempt JSON PATH '$')) AS jt
-- GROUP BY attempt_n;
 
-- 4. Query non soddisfacenti anche dopo tutti i retry (candidate per audit manuale)
-- SELECT task_id, topic_id, query_preview, total_attempts, duration_ms, created_at
-- FROM rag_metrics
-- WHERE is_satisfactory = FALSE AND cache_hit = FALSE
-- ORDER BY created_at DESC
-- LIMIT 50;
 
 
 
-- 5. Motivi di fallimento piu' frequenti (richiede il verdetto strutturato)
-- SELECT JSON_UNQUOTE(JSON_EXTRACT(attempt, '$.grader_reason')) AS reason, COUNT(*) AS n
-- FROM rag_metrics, JSON_TABLE(attempts_detail, '$[*]' COLUMNS (attempt JSON PATH '$')) AS jt
-- WHERE cache_hit = FALSE AND created_at > NOW() - INTERVAL 30 DAY
-- GROUP BY reason ORDER BY n DESC;
 
-- 6. Entita' cronicamente scoperte: se una compare spesso, verificare se i suoi
--    documenti sono stati indicizzati (problema di ingestion) oppure se ci sono
--    ma il retrieval non li aggancia (problema di soglie).
-- SELECT target, COUNT(*) AS n
-- FROM rag_metrics,
--      JSON_TABLE(attempts_detail, '$[*]' COLUMNS (missing JSON PATH '$.missing_targets')) AS jt,
--      JSON_TABLE(jt.missing, '$[*]' COLUMNS (target VARCHAR(255) PATH '$')) AS t
-- WHERE created_at > NOW() - INTERVAL 30 DAY
-- GROUP BY target ORDER BY n DESC LIMIT 20;

-- =====================================================================
--  boilerplate_phrases
--  Frasi ricorrenti (intestazioni, firme, formule di rito) individuate
--  per (topic, sub_topic) dallo script notturno detect_boilerplate.py.
--
--  Il worker le rimuove dal SOLO testo passato al reranker, mai dal testo
--  mostrato all'utente o inviato al generatore: una frase erroneamente in
--  lista degrada al più il ranking di un chunk, non l'informazione resa.
--
--  Nulla entra in produzione senza revisione umana: lo script inserisce
--  con active = FALSE, un operatore promuove a TRUE dopo controllo.
-- =====================================================================
CREATE TABLE IF NOT EXISTS boilerplate_phrases (
    id            INT AUTO_INCREMENT PRIMARY KEY,

    topic_id      VARCHAR(255) NOT NULL,
    -- La frase è specifica di una serie documentaria (determine, regolamenti,
    -- decreti...): il boilerplate vive lì, non a livello di intero ente.
    -- L'intestazione delle determine non è quella dei decreti.
    sub_topic_id  VARCHAR(255) NOT NULL,

    phrase        VARCHAR(512) NOT NULL,

    -- md5 di normalize_ws(phrase), calcolato una sola volta da
    -- detect_boilerplate.py e scritto identico qui e nel payload Qdrant.
    -- È la chiave di JOIN robusta fra i due sistemi: il worker legge da MySQL
    -- le frasi attive con il loro hash e recupera da Qdrant i vettori PER
    -- HASH, evitando i join per stringa che divergerebbero al primo
    -- carattere di differenza nella normalizzazione.
    phrase_hash   CHAR(32)     NOT NULL,

    -- Frazione di DOCUMENTI DISTINTI del gruppo in cui la frase appare
    -- (document-frequency, non conteggio occorrenze). È il criterio di
    -- boilerplate: una frase in >50% dei documenti è struttura, non contenuto.
    doc_freq      FLOAT        NOT NULL,
    -- Numeratore grezzo: rende informata la revisione umana (0.62 significa
    -- cose diverse su 20 o 2000 documenti).
    doc_count     INT          NOT NULL,
    group_docs    INT          NOT NULL,   -- denominatore: documenti nel gruppo

    -- Interruttore della revisione umana. Default FALSE: nessuna frase
    -- viene applicata dal worker finché un operatore non la abilita.
    active        BOOLEAN      NOT NULL DEFAULT FALSE,

    detected_at   DATETIME     NOT NULL,
    -- Ultima notte in cui la frase è risultata ancora sopra soglia. Lo script
    -- non disattiva mai una frase già approvata (una decisione umana non va
    -- revocata da un automatismo): aggiorna questo campo, e una frase che non
    -- si vede da molte esecuzioni può essere rivista a mano.
    last_seen     DATETIME     NOT NULL,

    -- Un gruppo (topic, sub_topic) non può contenere due volte la stessa
    -- frase. L'unicità è sull'hash: è ciò che identifica il contenuto in modo
    -- stabile fra MySQL e Qdrant.
    UNIQUE KEY uq_group_hash (topic_id, sub_topic_id, phrase_hash),
    -- Lookup del worker: frasi attive di un gruppo.
    KEY idx_lookup (topic_id, sub_topic_id, active)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
 

-- =====================================================================
--  REVISIONE DOCUMENTALE (api/src/review_routes.py, rotte /review)
--  Utenti revisori, stato di revisione per documento e storico completo
--  delle modifiche. Un documento è identificato dalla terna
--  (source, topic_id, sub_topic_id), come in parent_documents.
-- =====================================================================

CREATE TABLE IF NOT EXISTS review_users (
    id             INT AUTO_INCREMENT PRIMARY KEY,
    username       VARCHAR(100) NOT NULL,
    display_name   VARCHAR(255),
    password_hash  VARCHAR(255) NOT NULL,
    active         BOOLEAN      NOT NULL DEFAULT TRUE,
    -- Incrementato a ogni cambio password/disattivazione: invalida i token
    -- di sessione già emessi senza bisogno di una blacklist.
    token_version  INT          NOT NULL DEFAULT 1,
    created_at     TIMESTAMP    DEFAULT CURRENT_TIMESTAMP,
    last_login_at  TIMESTAMP    NULL DEFAULT NULL,
    UNIQUE KEY uq_username (username)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

-- Ruoli degli utenti di revisione: un utente può averne più d'uno. I nomi
-- dei ruoli e i permessi che concedono sono definiti in
-- common/review_permissions.py (VARCHAR e non ENUM: un nuovo ruolo non
-- richiede di modificare lo schema).
CREATE TABLE IF NOT EXISTS review_user_roles (
    user_id  INT         NOT NULL,
    role     VARCHAR(50) NOT NULL,
    PRIMARY KEY (user_id, role),
    CONSTRAINT fk_review_user_roles_user FOREIGN KEY (user_id)
        REFERENCES review_users (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

-- Archivi (topic) su cui ogni utente di revisione può lavorare. Chi ha il
-- permesso topic.tutti (ruolo admin) li vede tutti senza assegnazione.
CREATE TABLE IF NOT EXISTS review_user_topics (
    user_id   INT          NOT NULL,
    topic_id  VARCHAR(255) NOT NULL,
    PRIMARY KEY (user_id, topic_id),
    CONSTRAINT fk_review_user_topics_user FOREIGN KEY (user_id)
        REFERENCES review_users (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS review_status (
    source        VARCHAR(255) NOT NULL,
    topic_id      VARCHAR(255) NOT NULL,
    sub_topic_id  VARCHAR(255) NOT NULL,
    status        ENUM('da_revisionare', 'in_revisione', 'revisionato') NOT NULL DEFAULT 'da_revisionare',
    note          TEXT,
    updated_by    VARCHAR(100),
    updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (source, topic_id, sub_topic_id),
    KEY idx_status (topic_id, sub_topic_id, status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS external_api_keys (
    -- Credenziali dei sistemi esterni (api/src/external_routes.py). Della chiave
    -- si conserva solo l'hash SHA-256: è casuale e lunga, e non si può rileggere.
    id            INT AUTO_INCREMENT PRIMARY KEY,
    name          VARCHAR(100) NOT NULL,
    key_hash      CHAR(64)     NOT NULL,
    key_prefix    VARCHAR(16)  NOT NULL,
    active        BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at    TIMESTAMP    DEFAULT CURRENT_TIMESTAMP,
    expires_at    TIMESTAMP    NULL DEFAULT NULL,
    last_used_at  TIMESTAMP    NULL DEFAULT NULL,
    UNIQUE KEY uq_external_name (name),
    UNIQUE KEY uq_external_hash (key_hash)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS external_api_key_topics (
    key_id    INT          NOT NULL,
    topic_id  VARCHAR(100) NOT NULL,
    PRIMARY KEY (key_id, topic_id),
    CONSTRAINT fk_external_key FOREIGN KEY (key_id)
        REFERENCES external_api_keys (id) ON DELETE CASCADE,
    CONSTRAINT fk_external_topic FOREIGN KEY (topic_id)
        REFERENCES topics (topic_id) ON DELETE CASCADE ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS review_login_failures (
    -- Tentativi di login falliti di fila, per chiave: "user:<nome utente>"
    -- (anche per nomi inesistenti) e, con TRUSTED_PROXY_HOPS > 0,
    -- "ip:<indirizzo>". Arrivati al massimo la chiave è bloccata fino a
    -- locked_until (LOGIN_LOCKOUT_SECONDS). Un login riuscito cancella le
    -- righe; utils/manage_review_users.py unlock toglie un blocco a mano.
    lkey            VARCHAR(160) NOT NULL PRIMARY KEY,
    failed_count    INT          NOT NULL DEFAULT 0,
    last_failed_at  TIMESTAMP    NULL DEFAULT NULL,
    locked_until    TIMESTAMP    NULL DEFAULT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS review_locks (
    -- Un documento aperto da un revisore è bloccato per gli altri finché il
    -- frontend rinnova il blocco; scade da solo dopo REVIEW_LOCK_TTL_SECONDS.
    -- Le righe scadute restano finché qualcuno non riprende il documento:
    -- contano solo quelle con expires_at > NOW().
    source        VARCHAR(255) NOT NULL,
    topic_id      VARCHAR(255) NOT NULL,
    sub_topic_id  VARCHAR(255) NOT NULL,
    user_id       INT          NOT NULL,
    username      VARCHAR(100) NOT NULL,
    display_name  VARCHAR(255),
    acquired_at   TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    expires_at    TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (source, topic_id, sub_topic_id),
    KEY idx_user (user_id),
    CONSTRAINT fk_review_locks_user FOREIGN KEY (user_id)
        REFERENCES review_users (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS review_audit (
    id            BIGINT AUTO_INCREMENT PRIMARY KEY,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    user_id       INT,
    username      VARCHAR(100) NOT NULL,
    action        ENUM('content', 'metadata', 'status') NOT NULL,
    source        VARCHAR(255) NOT NULL,
    topic_id      VARCHAR(255) NOT NULL,
    sub_topic_id  VARCHAR(255) NOT NULL,
    -- content: testo completo prima/dopo; metadata: JSON prima/dopo;
    -- status: stato prima/dopo.
    old_value     LONGTEXT,
    new_value     LONGTEXT,
    note          TEXT,
    details       JSON,
    KEY idx_doc (source, topic_id, sub_topic_id, created_at),
    KEY idx_user (username, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

-- Consigliato: l'elenco documenti del servizio di revisione filtra su
-- parent_index = 0 per topic/sub_topic.
-- CREATE INDEX idx_review_list ON parent_documents (topic_id, sub_topic_id, parent_index, created_at);

-- Siti della chat: il frontend è unico e riconosce il sito dal nome di dominio.
CREATE TABLE IF NOT EXISTS chat_sites (
    hostname           VARCHAR(255) NOT NULL PRIMARY KEY,
    topic_id           VARCHAR(100) NOT NULL,
    name               VARCHAR(255) NOT NULL,
    allow_date_filter  BOOLEAN      NOT NULL DEFAULT FALSE,
    allow_subtopic_selection BOOLEAN NOT NULL DEFAULT TRUE,
    active             BOOLEAN      NOT NULL DEFAULT TRUE,
    welcome_it         MEDIUMTEXT,
    welcome_en         MEDIUMTEXT,
    -- Pulsanti della home: JSON [{label_it, label_en, url}]
    home_buttons       TEXT,
    icon               MEDIUMBLOB,
    created_at         TIMESTAMP    DEFAULT CURRENT_TIMESTAMP,
    updated_at         TIMESTAMP    DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    -- Ogni archivio ha il suo sito.
    CONSTRAINT uq_chat_sites_topic UNIQUE (topic_id),
    CONSTRAINT fk_chat_sites_topic FOREIGN KEY (topic_id) REFERENCES topics (topic_id) ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

-- File caricati dal sito di amministrazione e loro stato nella pipeline.
CREATE TABLE IF NOT EXISTS document_uploads (
    id            INT          NOT NULL AUTO_INCREMENT PRIMARY KEY,
    topic_id      VARCHAR(100) NOT NULL,
    sub_topic_id  VARCHAR(100) NOT NULL,
    source        VARCHAR(700) NOT NULL,
    file_name     VARCHAR(255) NOT NULL,
    size_bytes    BIGINT       NOT NULL,
    sha256        CHAR(64)     NOT NULL,
    -- in_coda, da_inviare, in_lavorazione, indicizzato, errore
    status        VARCHAR(20)  NOT NULL,
    error         VARCHAR(1000),
    uploaded_by   VARCHAR(100) NOT NULL,
    created_at    TIMESTAMP    DEFAULT CURRENT_TIMESTAMP,
    updated_at    TIMESTAMP    DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT uq_document_uploads_source UNIQUE (source),
    KEY idx_document_uploads_hash (topic_id, sub_topic_id, sha256),
    KEY idx_document_uploads_updated (updated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

-- Pagine trascritte con l'OCR per ogni documento: le aggiorna il converter.
-- I documenti indicizzati prima di questa tabella non hanno riga: dato non noto.
CREATE TABLE IF NOT EXISTS document_ocr (
    source        VARCHAR(700) NOT NULL,
    topic_id      VARCHAR(100) NOT NULL,
    sub_topic_id  VARCHAR(100) NOT NULL,
    ocr_pages     INT          NOT NULL,
    total_pages   INT          NOT NULL,
    updated_at    TIMESTAMP    DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT uq_document_ocr UNIQUE (source(500), topic_id, sub_topic_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

-- Sessioni di documenti delle API esterne (api/src/external_sessions.py): dati
-- temporanei, fuori dai backup. Migrazione: misc/migrations/document_sessions.sql.
CREATE TABLE IF NOT EXISTS sessions (
    -- Contenitore temporaneo di documenti di una chiave esterna. owner è scelto
    -- dal sistema esterno (atti-pa: impronta di ente e utente) e non si interpreta.
    id          CHAR(32)     NOT NULL PRIMARY KEY,
    key_id      INT          NOT NULL,
    owner       VARCHAR(128) NOT NULL DEFAULT '',
    created_at  DATETIME     NOT NULL,
    expires_at  DATETIME     NOT NULL,
    KEY ix_sessions_expires (expires_at),
    CONSTRAINT fk_sessions_key FOREIGN KEY (key_id)
        REFERENCES external_api_keys (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS session_documents (
    -- status: queued, converting, indexing, ready, failed (con error).
    -- tokens: stima del testo convertito (cl100k), per l'indicatore nell'app.
    id          CHAR(32)     NOT NULL PRIMARY KEY,
    session_id  CHAR(32)     NOT NULL,
    file_name   VARCHAR(255) NOT NULL,
    status      VARCHAR(16)  NOT NULL,
    error       VARCHAR(1000) NULL,
    tokens      INT          NULL,
    sections    INT          NULL,
    created_at  DATETIME     NOT NULL,
    KEY ix_session_documents_session (session_id),
    CONSTRAINT fk_session_documents_session FOREIGN KEY (session_id)
        REFERENCES sessions (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS session_parents (
    -- Sezioni (parent) dei documenti, in ordine: i pezzi (child) sono in Qdrant,
    -- collection session_chunks, con doc_id e parent_index.
    session_id    CHAR(32)    NOT NULL,
    doc_id        CHAR(32)    NOT NULL,
    parent_index  INT         NOT NULL,
    content       MEDIUMTEXT  NOT NULL,
    metadata      JSON        NULL,
    PRIMARY KEY (doc_id, parent_index),
    KEY ix_session_parents_session (session_id),
    CONSTRAINT fk_session_parents_document FOREIGN KEY (doc_id)
        REFERENCES session_documents (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
