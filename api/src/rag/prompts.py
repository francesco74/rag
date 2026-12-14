"""Template dei prompt (cartella prompts/ e prompt per topic su MySQL).

Il campo topics.prompt indica il file in prompts/ (general se vuoto o inesistente). Ogni
prompt può avere un grader suo, prompts/<nome>_grader; senza, vale prompts/grader."""

import logging
import os

from common.db_logger import get_db_connection

log = logging.getLogger("WORKER")


# api/src/prompts: la cartella è accanto al pacchetto rag/, non dentro.
PROMPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'prompts')


def load_prompt_template(filename):
    """Load a prompt template from the prompts directory."""
    try:
        file_path = os.path.join(PROMPTS_DIR, filename)
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        log.error(f"Prompt template '{filename}' not found. Using fallback.")
        return "{context_str}\n\nQuestion: {query}\n\nAnswer:"
    except Exception as e:
        log.error(f"Error loading prompt {filename}: {e}")
        return "{context_str}\n\nQuestion: {query}\n\nAnswer:"


DEFAULT_PROMPT = "general"
DEFAULT_GRADER = "grader"
GRADER_SUFFIX = "_grader"


def prompt_exists(name):
    """True se prompts/<name> è un file (nome semplice, senza percorsi)."""
    return bool(name) and os.path.basename(name) == name and os.path.isfile(os.path.join(PROMPTS_DIR, name))


def grader_name(prompt_name):
    """Il grader del prompt: prompts/<prompt>_grader se esiste, altrimenti prompts/grader."""
    candidate = f"{prompt_name}{GRADER_SUFFIX}" if prompt_name else ""
    return candidate if prompt_exists(candidate) else DEFAULT_GRADER


def get_topic_settings(topic_id):
    """Impostazioni del topic per la risposta: {"prompt": nome del prompt (general se
    vuoto o inesistente), "personal_data_allowed": se la risposta può contenere dati
    personali (altrimenti omissis, vedi generation.remove_personal_data)}. Con il
    database non raggiungibile: general e dati ammessi, il default della colonna."""
    result = {"prompt": DEFAULT_PROMPT, "personal_data_allowed": True}
    conn = get_db_connection()
    if not conn:
        return result

    try:
        with conn.cursor(dictionary=True) as cursor:
            # SELECT *: prima della migrazione la colonna personal_data_allowed non
            # c'è, e vale il suo default (ammessi).
            cursor.execute("SELECT * FROM topics WHERE topic_id = %s", (topic_id,))
            row = cursor.fetchone() or {}
        name = row.get("prompt") or DEFAULT_PROMPT
        if not prompt_exists(name):
            log.warning(f"Topic '{topic_id}': prompt '{name}' inesistente, uso '{DEFAULT_PROMPT}'.")
            name = DEFAULT_PROMPT
        allowed = row.get("personal_data_allowed")
        return {"prompt": name, "personal_data_allowed": True if allowed is None else bool(allowed)}
    except Exception as e:
        log.error(f"Errore durante il recupero delle impostazioni del topic '{topic_id}': {e}")
        return result
    finally:
        conn.close()


def get_topic_prompt(topic_id):
    """Il prompt del topic ('general' come fallback)."""
    return get_topic_settings(topic_id)["prompt"]
