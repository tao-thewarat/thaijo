import hashlib
import logging
import os

from redis import Redis
from redis.exceptions import RedisError

logger = logging.getLogger("thaijo-api.cache")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_PREFIX = os.getenv("CACHE_PREFIX", "pdf_cache")

redis_client = Redis.from_url(REDIS_URL, decode_responses=True)


def init_db():
    try:
        redis_client.ping()
        logger.info("Redis cache connected")
    except RedisError as err:
        logger.warning("Redis cache unavailable: %s", err)


def _cache_key(pdf_url: str) -> str:
    digest = hashlib.sha256(pdf_url.encode("utf-8")).hexdigest()
    return f"{CACHE_PREFIX}:{digest}"


def get_summary(pdf_url: str):
    try:
        return redis_client.get(_cache_key(pdf_url))
    except RedisError as err:
        logger.warning("Redis get failed for %s: %s", pdf_url, err)
        return None


def save_summary(pdf_url: str, summary: str):
    try:
        redis_client.set(_cache_key(pdf_url), summary)
    except RedisError as err:
        logger.warning("Redis set failed for %s: %s", pdf_url, err)


init_db()
