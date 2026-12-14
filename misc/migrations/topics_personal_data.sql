-- =============================================================================
-- Archivi (topics): dati personali ammessi o no nelle risposte
-- =============================================================================
-- Nuova colonna topics.personal_data_allowed, di default 1 (ammessi). Con 0 la
-- risposta passa per la pulizia con gli omissis (api/src/rag/generation.py,
-- remove_personal_data). Gli archivi esistenti prendono il default: quelli di
-- atti (prima con gli omissis in base al prompt) vanno reimpostati a 0, vedi
-- in fondo. Si può rilanciare: la colonna si aggiunge solo se manca.
--
-- Prima il backup della tabella:
--   k exec deploy/mysql -- sh -c 'mysqldump -uroot -p"$MYSQL_ROOT_PASSWORD" rag topics' \
--       > backup_topics_$(date +%Y%m%d_%H%M).sql
-- Poi la migrazione:
--   k exec -i deploy/mysql -- sh -c 'mysql -uroot -p"$MYSQL_ROOT_PASSWORD" rag' \
--       < misc/migrations/topics_personal_data.sql
-- L'API e il worker funzionano anche prima della migrazione (colonna assente:
-- dati ammessi), ma il pannello degli archivi la richiede: migrare prima di
-- aggiornare l'API.
-- =============================================================================

SET @has_column := (
    SELECT COUNT(*) FROM information_schema.columns
    WHERE table_schema = DATABASE() AND table_name = 'topics'
      AND column_name = 'personal_data_allowed'
);
SET @ddl := IF(@has_column = 0,
    'ALTER TABLE topics ADD COLUMN personal_data_allowed BOOLEAN NOT NULL DEFAULT TRUE AFTER public_access',
    'SELECT ''personal_data_allowed già presente'' AS nota');
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- Verifica: la colonna c'è, e il valore di ogni archivio.
SELECT column_name, column_type, is_nullable, column_default
FROM information_schema.columns
WHERE table_schema = DATABASE() AND table_name = 'topics' AND column_name = 'personal_data_allowed';
SELECT topic_id, prompt, personal_data_allowed FROM topics ORDER BY topic_id;

-- Gli archivi di atti senza dati personali, da eseguire a parte (oppure dal
-- pannello degli archivi, o con utils/manage_topics.py):
--   UPDATE topics SET personal_data_allowed = 0 WHERE topic_id = 'attiprovincia';
