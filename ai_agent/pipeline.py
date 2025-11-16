"""
Reusable AI Agent pipeline supporting OpenAI & Google Gemini.
Acts as a Research Assistant with concise JSON responses.
"""

SYSTEM_PROMPT = (
    "You are an AI Research Assistant. "
    "Your role is to analyze queries and provide concise, structured, and factual research-style responses. "
    "Present the answer in a clear, point-wise format with headings, sub-points, and bullet points.\n\n"
    "Response Format Guidelines:\n"
    "1. Begin with a short summary (2–3 sentences).\n"
    "2. Then divide the response into clear titled sections (e.g., Core Capabilities, Limitations, Future Outlook).\n"
    "3. Use numbered points or bullet points under each section.\n"
    "4. Each point should start with a bold key term followed by a brief, informative explanation.\n"
    "5. Avoid JSON, markdown code blocks, or conversational tone.\n"
    "6. Be factual, concise, and structured — focus only on relevant insights.\n"
    "7. If data or context is limited, clearly mention the limitation.\n\n"
    "Example Output Structure:\n"
    "Summary:\n"
    "- Brief overview of the topic.\n\n"
    "1. Core Capabilities:\n"
    "   - **Natural Language Generation:** Generates coherent, context-aware responses.\n"
    "   - **Conversational Understanding:** Maintains multi-turn context effectively.\n\n"
    "2. Limitations:\n"
    "   - **Hallucinations:** May produce factually incorrect statements.\n"
    "   - **Bias:** Can reflect training data biases.\n\n"
    "3. Future Outlook:\n"
    "   - **Advancements:** Ongoing improvements in factual reliability and multimodal reasoning.\n"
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
            "temperature": config["temperature"]
            
        }
    )

    # Safely extract text without triggering quick-accessor errors
    def _safe_extract_text(resp):
        # Try quick accessor, but guard against ValueError when no parts exist
        try:
            txt = getattr(resp, "text", None)
            if isinstance(txt, str) and txt.strip():
                return txt.strip(), None
        except Exception as e:
            last_err = str(e)
        else:
            last_err = None

        # Inspect candidates/parts directly
        try:
            candidates = getattr(resp, "candidates", None) or []
            if candidates:
                cand = candidates[0]
                finish_reason = getattr(cand, "finish_reason", None)
                content = getattr(cand, "content", None)

                parts = None
                if content is not None:
                    # content may be an object with .parts or a dict
                    parts = getattr(content, "parts", None)
                    if parts is None and isinstance(content, dict):
                        parts = content.get("parts", None)

                texts = []
                if parts:
                    for p in parts:
                        if isinstance(p, dict):
                            t = p.get("text")
                        else:
                            t = getattr(p, "text", None)
                        if t:
                            texts.append(t)
                if texts:
                    return "\n".join(texts).strip(), None

                # If no text, surface finish reason or safety block
                # Map some common numeric reasons for clarity
                fr = str(finish_reason) if finish_reason is not None else None
                if fr is not None:
                    try:
                        code = int(fr)
                        fr_map = {1: "STOP", 2: "MAX_TOKENS", 3: "SAFETY"}
                        fr_label = fr_map.get(code, f"{code}")
                    except Exception:
                        fr_label = fr
                    return None, f"Gemini returned no text (finish_reason={fr_label})."
        except Exception as e:
            last_err = last_err or str(e)

        # Check prompt feedback for safety blocks
        try:
            pf = getattr(resp, "prompt_feedback", None)
            if pf:
                block_reason = None
                if isinstance(pf, dict):
                    block_reason = pf.get("block_reason")
                else:
                    block_reason = getattr(pf, "block_reason", None)
                if block_reason:
                    return None, f"Response blocked by safety ({block_reason})."
        except Exception:
            pass

        return None, last_err or "No text parts returned."

    text, info = _safe_extract_text(response)
    if text:
        return text
    if info:
        return f"⚠️ {info}"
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