"""
Point de reprise du workflow LangGraph dans PostgreSQL.

Une proposition en attente de décision humaine survit ainsi à un redémarrage de l'API et reste visible depuis
l'autre client (Streamlit, bot, API). Repli en mémoire si le paquet ou la base sont indisponibles :
WORKFLOW_CHECKPOINT=postgres (défaut) | memory.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from langgraph.checkpoint.memory import InMemorySaver

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_checkpointer():
    if os.getenv("WORKFLOW_CHECKPOINT", "postgres") == "memory":
        return InMemorySaver()
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        from src.database.connection import connection_params, get_connection

        get_connection().close()                          # échec immédiat et explicite si la base est absente
        pool = ConnectionPool(kwargs={**connection_params(), "autocommit": True, "prepare_threshold": 0,
                                      "row_factory": dict_row}, min_size=0, max_size=4, open=True)
        saver = PostgresSaver(pool)
        saver.setup()                                     # tables checkpoint*, additif et idempotent
        return saver
    except Exception as exc:
        logger.warning("Points de reprise en mémoire seulement (%s) : une décision en attente serait perdue au "
                       "redémarrage.", exc.__class__.__name__)
        return InMemorySaver()
