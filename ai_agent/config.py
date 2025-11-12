import os
from dotenv import load_dotenv


def get_api_config():
	"""Load API configuration from environment or .env file.

	Returns a dict with: api_key, model_name, temperature, provider
	or None if required variables are missing.
	"""
	# Load variables from a local .env file if present and override existing env
	load_dotenv(override=True)

	api_key = os.getenv("API_KEY")
	model_name = os.getenv("MODEL_NAME")
	temperature = os.getenv("TEMPERATURE", "0.7")
	provider = os.getenv("PROVIDER")  # optional: 'openai' or 'google'

	# Infer provider if not explicitly set
	if not provider:
		if api_key and api_key.startswith("sk-"):
			provider = "openai"
		elif (model_name and model_name.lower().startswith("gemini")) or (
			api_key and api_key.startswith("AIza")
		):
			provider = "google"
		else:
			provider = "openai"  # default

	if not api_key or not model_name:
		# Avoid non-ASCII symbols for Windows cp1252 terminals
		print("[ERROR] Missing API_KEY or MODEL_NAME in environment variables.")
		return None

	print(f"[OK] API config loaded successfully. Provider={provider}")
	return {
		"api_key": api_key,
		"model_name": model_name,
		"temperature": float(temperature),
		"provider": provider,
	}


__all__ = ["get_api_config"]
