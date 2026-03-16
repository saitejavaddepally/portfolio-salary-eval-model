"""
Currency conversion service.
"""
import requests
from app.utils.constants import API_EXCHANGE_RATE_URL
from app.cache.currency_cache import currency_cache

class CurrencyService:
    """Service to handle currency rates."""

    @staticmethod
    def get_currency_rate(currency: str) -> float:
        """
        Fetches the exchange rate for the specified currency, 
        using cache if available.
        """
        currency = currency.upper()
        
        if currency == "USD":
            return 1.0

        # Check cache first
        if currency in currency_cache:
            return currency_cache[currency]

        # Fetch from API
        try:
            response = requests.get(API_EXCHANGE_RATE_URL, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            rate = data.get("rates", {}).get(currency)
            if rate is None:
                raise ValueError(f"Currency {currency} not found in response.")

            # Set in cache
            currency_cache[currency] = float(rate)
            return float(rate)
        except Exception as e:
            print(f"Error fetching exchange rates for {currency}: {e}")
            # Fallback handling might return 1.0 or raise an exception.
            # Defaulting to 1.0 implies treating the value as USD.
            return 1.0
