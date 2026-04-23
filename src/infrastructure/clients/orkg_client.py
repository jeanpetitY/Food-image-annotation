import logging

from orkg import ORKG

from src.config.settings import EMAIL, ORKG_HOST, PASSWORD

LOGGER = logging.getLogger(__name__)


def create_orkg_client() -> ORKG:
    if EMAIL and PASSWORD:
        return ORKG(host=ORKG_HOST, creds=(EMAIL, PASSWORD))

    LOGGER.warning("EMAIL/PASSWORD not set; trying ORKG client without credentials")
    return ORKG(host=ORKG_HOST)
