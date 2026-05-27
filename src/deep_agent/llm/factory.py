from deep_agent.config import get_settings


def resolve_model(model_choice: str):
    """model_choice format: 'provider:model_name', e.g. 'openai:gpt-4o' or 'gemini:gemini-1.5-pro'."""
    if ":" not in model_choice:
        raise ValueError(f"Invalid model_choice (need 'provider:name'): {model_choice}")
    provider, name = model_choice.split(":", 1)
    s = get_settings()
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=name, api_key=s.openai_api_key, temperature=0)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=name, google_api_key=s.google_api_key, temperature=0)
    raise ValueError(f"Unsupported provider: {provider}")
