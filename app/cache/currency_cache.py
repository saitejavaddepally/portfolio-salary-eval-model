"""
Currency cache configuration.
"""
from cachetools import TTLCache
from app.utils.constants import CURRENCY_CACHE_TTL, CURRENCY_CACHE_MAXSIZE

# Application-wide currency cache instance
currency_cache = TTLCache(
    maxsize=CURRENCY_CACHE_MAXSIZE,
    ttl=CURRENCY_CACHE_TTL
)
