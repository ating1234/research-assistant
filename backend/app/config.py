from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str

    llm_provider: str = "groq"  # "groq" | "openai" | "anthropic"

    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    openai_api_key: str = ""
    openai_model: str = "gpt-4.1"
    openai_base_url: str = ""  # 留空則使用 OpenAI 官方端點

    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"

    tavily_api_key: str = ""

    agent_enabled: bool = True
    agent_max_iterations: int = 6

    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 5

    # Upload limits
    max_pdf_mb: int = 50  # reject PDFs larger than this

    reranker_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_fetch_k: int = 30

    # Vision LLM caption — 上傳圖片時除了 OCR 還會跑一次 vision model 描述
    # 走的是 openai_api_key + openai_base_url（共用 chat 那條 proxy）
    vision_caption_enabled: bool = True
    vision_model: str = "qwen3-vl:235b-a22b-instruct"
    vision_max_tokens: int = 800

    # Whisper 音訊轉錄 (mlx-whisper, Apple Silicon 加速)
    # 模型尺寸 → 速度/品質/檔案大小:
    #   tiny   ~75MB   最快、英文 OK、中文勉強
    #   base   ~150MB  好用的預設，多語言可用
    #   small  ~500MB  更準
    #   medium ~1.5GB  接近 large
    #   large  ~3GB    最佳，中文表現好但慢
    whisper_model: str = "base"
    whisper_language: str = ""  # 空字串 = auto-detect

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
