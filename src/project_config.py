import yaml, logging
from pathlib import Path
from dataclasses import dataclass

@dataclass
class ProjectPaths:
    root_dir = Path(__file__).parent.parent.resolve()
    output_dir = root_dir / "output"
    data_dir = root_dir / "data"
    config_dir = root_dir / "config"

@dataclass
class SummarizerConfig:
    model: str
    max_chunk_tokens: int
    max_output_tokens: int
    llm_url: str

@dataclass
class TranscriptionConfig:
    model_size: str
    device: str
    device_index: int
    compute_type: str
    beam_size: int
    language: str  
    min_duration: int
    min_text_length: int

@dataclass
class AudioConfig:
    sample_rate: str
    chunk_seconds: int

@dataclass
class DiarizationConfig:
    model: str
    device: str
    hf_token: str
    min_duration: int
    max_gap: int

@dataclass
class FiltersConfig:
    llm_client: str
    keywords_file: str

@dataclass
class Settings:
    summarizer: SummarizerConfig
    transcription: TranscriptionConfig
    audio: AudioConfig
    diarization: DiarizationConfig
    filters: FiltersConfig

def load_settings():
    with open(paths.config_dir / "settings.yaml", "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    
    return Settings(
        summarizer = SummarizerConfig(**raw["summarizer"]),
        transcription = TranscriptionConfig(**raw["transcription"]),
        audio = AudioConfig(**raw["audio"]),
        diarization = DiarizationConfig(**raw["diarization"]),
        filters = FiltersConfig(**raw["filters"])
    )

paths = ProjectPaths()
logging.basicConfig(filename=paths.root_dir/"logs/pipeline.log", level=logging.INFO)