from typing import List, Dict
from src.project_config import ProjectPaths, load_settings

class FilterEngine:
    def __init__(self, use_llm=True):
        self.paths = ProjectPaths()
        self.config = load_settings().filters
        self.use_llm = use_llm
        self.noise_keywords = self.load_keywords(self.paths.config_dir / "irrelevant_keywords.txt")

    def load_keywords(self, filename: str) -> List[str]:
        with open(filename, "r", encoding="utf-8") as f:
            keywords = [line.strip().lower() for line in f if line.strip()]

        return keywords
        
    def rule_based_filter(self, text: str) -> bool:
        txt = text.lower()

        # Noise
        if len(txt.split()) <= 3:
            return False

        # Irrelevant keywords
        for kw in self.noise_keywords:
            if kw in txt:
                return False

        return True

    def llm_filter(self, segment: str) -> bool:
        prompt = f"""
        Tu es un assistant expert en jeux de rôle. Classifie ce segment en fonction de sa pertinence IN-GAME.
        Répond STRICTEMENT par :
        - PERTINENT
        - NON_PERTINENT

        Critères NON_PERTINENTS :
        - blagues
        - hors jeu
        - commentaires IRL
        - discussions techniques (micro, règle, pause, etc.)
        - bruit, hésitations, rien d’important

        Critères PERTINENTS :
        - dialogues en jeu
        - actions
        - descriptions
        - décisions
        - interactions avec PNJ

        Segment :
        \"\"\"{segment}\"\"\"
        """

        answer = self.config.llm(prompt).strip().upper()
        return answer == "PERTINENT"

    def filter_segments(self, aligned_transcript):
        result = dict()

        for audio_file, segments in aligned_transcript.items():
            filtered_segments = list()
            
            for segment in segments:
                text = segment["text"].strip()

                if not text:
                    continue

                # rule based filter
                rule = self.rule_based_filter(text)

                if rule is True:
                    filtered_segments.append(segment)
                    continue

                if rule is False:
                    continue

                # LLM filter
                if self.use_llm:
                    if self.llm_filter(text):
                        filtered_segments.append(segment)
                else:
                    filtered_segments.append(segment)
                
            result[audio_file] = filtered_segments

        return result
