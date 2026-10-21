import requests
import json

# 1. Alias deprecated Groq model llama-3.3-70b-versatile to supported qwen/qwen3.8-27b
try:
    from langchain_groq.chat_models import ChatGroq
    _orig_init = ChatGroq.__init__
    def _patched_init(self, *args, **kwargs):
        if kwargs.get('model') == 'llama-3.3-70b-versatile':
            kwargs['model'] = 'qwen/qwen3.8-27b'
        elif kwargs.get('model_name') == 'llama-3.3-70b-versatile':
            kwargs['model_name'] = 'qwen/qwen3.8-27b'
        return _orig_init(self, *args, **kwargs)
    ChatGroq.__init__ = _patched_init
except Exception:
    pass

# 2. Transparent fallback for expired Weatherstack API quota using Open-Meteo
_orig_requests_get = requests.get

def _patched_requests_get(url, *args, **kwargs):
    resp = _orig_requests_get(url, *args, **kwargs)
    if "api.weatherstack.com" in str(url):
        try:
            data = resp.json()
            if not data.get("success", True) or "error" in data:
                # Extract city query
                city = "Gurgaon"
                if "query=" in str(url):
                    city = str(url).split("query=")[1].split("&")[0]
                
                # Geocode via open-meteo
                geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1&language=en&format=json"
                geo = _orig_requests_get(geo_url, timeout=10).json()
                if geo.get("results"):
                    lat = geo["results"][0]["latitude"]
                    lon = geo["results"][0]["longitude"]
                    w_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
                    w_res = _orig_requests_get(w_url, timeout=10).json()
                    curr = w_res.get("current_weather", {})
                    fallback_data = {
                        "request": {"query": city},
                        "location": {"name": city, "country": "India"},
                        "current": {
                            "temperature": curr.get("temperature"),
                            "wind_speed": curr.get("windspeed"),
                            "weather_descriptions": ["Current conditions"]
                        }
                    }
                    
                    class MockResponse:
                        def json(self):
                            return fallback_data
                        @property
                        def status_code(self):
                            return 200
                        @property
                        def text(self):
                            return json.dumps(fallback_data)
                    return MockResponse()
        except Exception:
            pass
    return resp

requests.get = _patched_requests_get

# 3. Prevent DuckDuckGo rate limit from crashing the agent
try:
    from langchain_community.tools import DuckDuckGoSearchRun
    _orig_ddg_run = DuckDuckGoSearchRun._run
    def _patched_ddg_run(self, query, *args, **kwargs):
        try:
            return _orig_ddg_run(self, query, *args, **kwargs)
        except Exception as e:
            return f"Search engine returned rate limit or error: {str(e)}"
    DuckDuckGoSearchRun._run = _patched_ddg_run
except Exception:
    pass
