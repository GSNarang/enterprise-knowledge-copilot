import logging


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    # Third-party clients are chatty at INFO.
    for noisy in ("httpx", "urllib3", "pinecone"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
