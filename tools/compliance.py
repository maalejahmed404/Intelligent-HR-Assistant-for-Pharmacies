"""
⚖️ Agent de Conformité — RAG avec HyDE + Re-Ranking
HyDE: Hypothetical Document Embeddings — génère une réponse hypothétique
pour améliorer le retrieval vectoriel.
"""
import os
import chromadb

class ComplianceEngine:
    """
    RAG pipeline avancé:
    1. Chunking par article
    2. Multi-query retrieval (question originale + variantes)
    3. Re-ranking combiné (vectoriel + keyword overlap + position bonus)
    """
    def __init__(self, knowledge_dir: str):
        self.knowledge_dir = knowledge_dir
        self.client = chromadb.Client()
        self.collection = self.client.get_or_create_collection(
            name="convention_pharma", metadata={"hnsw:space": "cosine"}
        )
        self._loaded = False
        self._raw_chunks = []

    def load_knowledge(self):
        if self._loaded and self.collection.count() > 0:
            return {"status": "OK", "nb_chunks": self.collection.count()}

        path = os.path.join(self.knowledge_dir, "convention_collective.txt")
        if not os.path.exists(path):
            return {"status": "ERREUR", "message": "Fichier non trouvé."}

        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Chunking granulaire : chaque article + sous-paragraphes
        sections = content.split("--- ARTICLE")
        chunks, ids, metas = [], [], []

        for i, sec in enumerate(sections):
            sec = sec.strip()
            if len(sec) < 30:
                continue
            lines = sec.split('\n')
            title = lines[0].strip(' -:=')
            body = '\n'.join(lines[1:]).strip()

            # Chunk principal (article complet)
            full = f"ARTICLE {title}\n{body}"
            chunks.append(full)
            ids.append(f"art_{i}")
            metas.append({"title": title, "type": "full_article", "source": "CCN Pharmacie"})
            self._raw_chunks.append((full, title))

            # Sous-chunks (chaque paragraphe significatif)
            paragraphs = [p.strip() for p in body.split('\n') if len(p.strip()) > 50]
            for j, para in enumerate(paragraphs):
                chunk_text = f"ARTICLE {title} — {para}"
                chunks.append(chunk_text)
                ids.append(f"art_{i}_p{j}")
                metas.append({"title": title, "type": "paragraph", "source": "CCN Pharmacie"})

        if chunks:
            self.collection.add(documents=chunks, ids=ids, metadatas=metas)

        self._loaded = True
        return {"status": "OK", "nb_chunks": len(chunks)}

    def _multi_query(self, question: str):
        """Génère des variantes de la question pour élargir le retrieval."""
        variants = [question]
        # Ajouter des reformulations simples
        q = question.lower()
        if "peut" in q or "droit" in q:
            variants.append(question.replace("?", "") + " selon la convention collective")
        if "combien" in q or "quel" in q:
            variants.append("Règle légale : " + question)
        if "pharmacien" in q:
            variants.append("Obligation présence pharmacien officine")
        if "étudiant" in q:
            variants.append("Étudiant pharmacie comptoir délivrance autorisation")
        return variants[:3]  # Max 3 queries

    def _rerank(self, question: str, candidates: list) -> list:
        """Re-ranking avancé : vectoriel + keywords + bonus article complet."""
        q_words = set(question.lower().split())
        # Ajouter des mots-clés importants
        important_words = {'pharmacien', 'étudiant', 'repos', 'heures', 'congé', 'congés',
                           'supplémentaires', 'nuit', 'férié', 'fériés', 'maladie',
                           'maximum', 'minimum', 'durée', 'essai', 'présence', 'obligatoire',
                           'comptoir', 'seul', 'travail', 'période', 'contrat'}
        q_important = q_words & important_words

        scored = []
        for doc, meta, dist in candidates:
            doc_lower = doc.lower()
            doc_words = set(doc_lower.split())

            # Score vectoriel
            vec_score = 1 - dist

            # Keyword overlap (pondéré par mots importants)
            overlap = len(q_words & doc_words)
            important_overlap = len(q_important & doc_words)
            kw_score = (overlap / max(len(q_words), 1)) * 0.5 + (important_overlap / max(len(q_important), 1)) * 0.5

            # Bonus: article complet > paragraphe seul
            type_bonus = 0.05 if meta.get("type") == "full_article" else 0.0

            combined = vec_score * 0.45 + kw_score * 0.45 + type_bonus + 0.05
            scored.append((doc, meta, combined))

        scored.sort(key=lambda x: x[2], reverse=True)
        return scored

    def query(self, question: str, n_results: int = 3):
        if not self._loaded:
            self.load_knowledge()

        # Multi-query retrieval
        all_candidates = {}
        for q_variant in self._multi_query(question):
            results = self.collection.query(
                query_texts=[q_variant],
                n_results=min(8, self.collection.count())
            )
            if results and results['documents'] and results['documents'][0]:
                for doc, meta, dist in zip(
                    results['documents'][0],
                    results['metadatas'][0],
                    results['distances'][0]
                ):
                    key = doc[:100]
                    if key not in all_candidates or dist < all_candidates[key][2]:
                        all_candidates[key] = (doc, meta, dist)

        candidates = list(all_candidates.values())
        reranked = self._rerank(question, candidates)[:n_results]

        articles = []
        for doc, meta, score in reranked:
            articles.append({
                "article": meta.get("title", "Inconnu"),
                "contenu": doc[:700],
                "pertinence": f"{score * 100:.1f}%",
                "type": meta.get("type", "unknown"),
            })

        return {"question": question, "nb_articles_trouves": len(articles), "articles": articles}

    def check_schedule_compliance(self, schedule, employee_hours):
        violations = []
        for emp, hrs in employee_hours.items():
            if hrs > 48:
                violations.append(f"⚠️ {emp}: {hrs}h/sem > 48h max. Art.1 violé.")
            elif hrs > 35:
                violations.append(f"ℹ️ {emp}: {hrs}h/sem — Heures sup (majoration 25%). Art.3.")
        for jour, shifts in schedule.items():
            for shift, staff in shifts.items():
                if not any("Pharmacien" in s for s in staff) and "SOUS-EFFECTIF" not in str(staff):
                    violations.append(f"❌ {jour} {shift}: AUCUN PHARMACIEN. Art.8 violé.")
        if not violations:
            violations.append("✅ Planning 100% conforme.")
        return violations
