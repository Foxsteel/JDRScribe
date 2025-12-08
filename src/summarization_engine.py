import tiktoken, requests, json
from typing import List
from src.project_config import load_settings

class SummarizationEngine:
    def __init__(self):
        self.config = load_settings().summarizer
        self.encoder = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.encoder.encode(text))
    
    def chunk_text(self, text: str) -> List[str]:
        sentences = text.split(". ")
        chunks = []

        current_chunk = ""
        current_tokens = 0

        for sentence in sentences:
            sent_tokens = self.count_tokens(sentence)

            # Single sentence is too big
            if sent_tokens > self.config.max_chunk_tokens:
                sentence_parts = self.split_big_sentence(sentence)
                chunks.extend(sentence_parts)
                continue

            # Normal append
            if current_tokens + sent_tokens < self.config.max_chunk_tokens:
                current_chunk += sentence + ". "
                current_tokens += sent_tokens
            else:
                chunks.append(current_chunk.strip())
                current_chunk = sentence + ". "
                current_tokens = sent_tokens

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks
    
    def split_big_sentence(self, sentence: str) -> List[str]:
        words = sentence.split(" ")
        chunks = []
        current = []
        token_count = 0

        for w in words:
            t = self.count_tokens(w)
            if token_count + t > self.config.max_chunk_tokens:
                chunks.append(" ".join(current))
                current = [w]
                token_count = t
            else:
                current.append(w)
                token_count += t

        if current:
            chunks.append(" ".join(current))

        return chunks
    
    def send_prompt(self, prompt: str) -> str:
        response = requests.post(
            self.config.llm_url,
            json={
                "model": self.config.model,
                "prompt": prompt,
                "stream": False
            }
        )

        return response.json()["response"]
    
    def summarize_chunk(self, chunk: str) -> str:
        prompt =  f"""
            Tu es une IA spécialisée dans l'analyse de parties de jeux de rôle. Voici les dialogues, chaque ligne étant déjà associée à un speaker
            Résume ce texte de façon synthétique, structurée, en gardant :
            - les éléments importants
            - les interactions clés
            - les décisions prises
            - les événements de jeu de rôle
            Texte :
            \"\"\"{chunk}\"\"\"
            """
        
        return self.send_prompt(prompt)
    
    def summarize(self, text: str) -> str:
        chunks = self.chunk_text(text)
        print(f"--> Chunks generated. Summarization of {len(chunks)} chunks...")

        partial_summaries = []
        for i, chunk in enumerate(chunks):
            print(f"--> Chunk {i+1}/{len(chunks)}")
            summary = self.summarize_chunk(chunk)
            partial_summaries.append(summary)

        combined_summaries = "\n".join(partial_summaries)

        prompt = f"""
        Tu es une IA experte en synthèse longue. Produit une fiche de notes en markdown claire et organisée comprenant :
        1. Résumé global de la session

        2. Personnages rencontrés
        - noms
        - motivations
        - relations importantes

        3. Actions importantes
        - événements clés
        - conséquences
        - objets / informations obtenues

        4. Arcs narratifs en cours
        - résumés
        - priorités

        Résumés des segments:
        \"\"\"{combined_summaries}\"\"\"
        """

        return self.send_prompt(prompt)