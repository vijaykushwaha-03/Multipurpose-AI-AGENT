"""
Reusable AI Agent pipeline supporting OpenAI & Google Gemini.
Acts as a Research Assistant with concise JSON responses.
"""

SYSTEM_PROMPT = (
    "You are a Research Assistant AI. "
    "Provide concise, factual answers with key points only, "
    "and format the response as JSON with keys: 'summary', 'details'."
)

# OpenAI support
try:
    from openai import OpenAI
    _OPENAI_NEW = True
except ImportError:
    _OPENAI_NEW = False
    import openai as _openai_legacy

def _call_openai(config, user_input):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]
    max_tokens = 200
    if _OPENAI_NEW:
        client = OpenAI(api_key=config["api_key"])
        response = client.chat.completions.create(
            model=config["model_name"],
            messages=messages,
            temperature=config["temperature"],
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()
    else:
        _openai_legacy.api_key = config["api_key"]
        response = _openai_legacy.ChatCompletion.create(
            model=config["model_name"],
            messages=messages,
            temperature=config["temperature"],
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()


def _call_gemini(config, user_input):
    import google.generativeai as genai

    genai.configure(api_key=config["api_key"])
    try:
        model = genai.GenerativeModel(
            model_name=config["model_name"],
            system_instruction=SYSTEM_PROMPT
        )
    except TypeError:
        model = genai.GenerativeModel(model_name=config["model_name"])

    response = model.generate_content(
        user_input,
        generation_config={
            "temperature": config["temperature"],
            "max_output_tokens": 200,
        }
    )

    text = getattr(response, "text", None)
    if text and text.strip():
        return text.strip()

    # fallback
    try:
        candidates = getattr(response, "candidates", [])
        if candidates:
            parts = getattr(candidates[0], "content", {}).get("parts", [])
            if parts and isinstance(parts[0], dict) and "text" in parts[0]:
                return parts[0]["text"].strip()
    except Exception:
        pass

    return "(No response)"


def _detect_provider(api_key, model_name, provider):
    p = (provider or "").strip().lower()
    if p in {"openai", "google"}:
        return p
    if api_key and api_key.startswith("sk-"):
        return "openai"
    if model_name and model_name.lower().startswith("gemini"):
        return "google"
    if api_key and api_key.startswith("AIza"):
        return "google"
    return "openai"


def ai_agent_response(config, user_input):
    if not config:
        return "⚠️ Invalid API configuration."
    provider = config.get("provider", "openai").lower()
    try:
        if provider == "google":
            return _call_gemini(config, user_input)
        return _call_openai(config, user_input)
    except Exception as e:
        return f"⚠️ Error: {str(e)}"


class ChatAgent:
    """Lightweight reusable AI agent"""

    def __init__(self, api_key, model_name, temperature=0.5, provider=None):
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = float(temperature)
        self.provider = _detect_provider(api_key, model_name, provider)
        self.messages = []

    def config_dict(self):
        return {
            "api_key": self.api_key,
            "model_name": self.model_name,
            "temperature": self.temperature,
            "provider": self.provider,
        }

    def send(self, user_text):
        user_text = (user_text or "").strip()
        if not user_text:
            return "(empty input)"
        self.messages.append(("user", user_text))
        reply = ai_agent_response(self.config_dict(), user_text)
        self.messages.append(("assistant", reply))
        return reply

    def reset(self):
        self.messages.clear()
