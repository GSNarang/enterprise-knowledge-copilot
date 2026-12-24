"""Where paused runs are kept: Postgres when configured, otherwise process memory."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from copilot.config import Settings

logger = logging.getLogger(__name__)


@contextmanager
def open_checkpointer(settings: Settings) -> Iterator[BaseCheckpointSaver]:
    if settings.database_url is None or not settings.database_url.get_secret_value():
        logger.warning("DATABASE_URL is not set: tickets awaiting approval are lost on restart")
        yield InMemorySaver()
        return

    # Imported here so the app runs without a Postgres driver when it isn't used.
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    with ConnectionPool(
        settings.database_url.get_secret_value(),
        min_size=1,
        max_size=5,
        open=False,
        # PostgresSaver requires autocommit and dict rows on the connections it is given.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    ) as pool:
        # Fail at startup if the database is unreachable, not on the first question.
        pool.wait(timeout=10)
        saver = PostgresSaver(pool)
        saver.setup()
        yield saver
