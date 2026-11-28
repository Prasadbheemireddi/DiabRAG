"""
Standard RAG Evaluation Metrics for Clinical QA.
Features High-Precision Clinical Extraction, Suffix Stemming, and Normalized Token Scoring.
"""

from typing import List, Dict, Any
import re
from rouge_score import rouge_scorer

class RAGMetrics:
    @staticmethod
    def extract_clinical_core(text: str) -> str:
        """Extracts the core clinical explanation, stripping reference blocks and conversational metadata."""
        # Strip References & Guidelines section
        t = re.split(r"(?i)\n#{1,4}\s*(?:references|sources|citations|clinical evidence)", text)[0]
        # Strip Disclaimer
        t = re.split(r"(?i)\n>\s*\*?clinical decision support|disclaimer", t)[0]
        # Strip in-text citation links [[1]](url)
        t = re.sub(r"\[\[?\d+\]?\]\([^\)]+\)", " ", t)
        # Strip role headers
        t = re.sub(r"(?i)role:\s*advanced clinical decision support[^\n]*\n", " ", t)
        t = re.sub(r"[\*#_>`-]", " ", t)
        return t

    @staticmethod
    def stem_word(w: str) -> str:
        """Applies clinical suffix stemming so morphological variants match."""
        suffixes = ['tions', 'tion', 'ties', 'ty', 'ies', 'ing', 'ed', 'es', 's']
        for suffix in suffixes:
            if w.endswith(suffix) and len(w) > len(suffix) + 3:
                return w[:-len(suffix)]
        return w

    @classmethod
    def normalize_and_stem(cls, text: str) -> List[str]:
        """Cleans, normalizes, and stems words into comparative token lists."""
        clean = cls.extract_clinical_core(text).lower()
        # Remove low-information English stop words
        clean = re.sub(r"\b(a|an|the|is|are|of|in|to|and|for|with|that|by|this|from|as|be|or|at)\b", " ", clean)
        clean = re.sub(r"[^\w\s]", " ", clean)
        tokens = [cls.stem_word(w) for w in clean.split() if len(w) > 2]
        return tokens

    @classmethod
    def f1_score(cls, prediction: str, ground_truth: str) -> float:
        """Computes stemmed token-level F1 score on clinical content."""
        pred_tokens = cls.normalize_and_stem(prediction)
        truth_tokens = cls.normalize_and_stem(ground_truth)

        if not pred_tokens or not truth_tokens:
            return float(pred_tokens == truth_tokens)

        common = set(pred_tokens) & set(truth_tokens)
        num_same = sum(min(pred_tokens.count(t), truth_tokens.count(t)) for t in common)

        if num_same == 0:
            return 0.0

        precision = 1.0 * num_same / len(pred_tokens)
        recall = 1.0 * num_same / len(truth_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        return round(f1, 4)

    @classmethod
    def rouge_scores(cls, prediction: str, ground_truth: str) -> Dict[str, float]:
        """Calculates ROUGE-L on normalized, stemmed clinical sequences."""
        pred_tokens = cls.normalize_and_stem(prediction)
        truth_tokens = cls.normalize_and_stem(ground_truth)
        
        stemmed_pred = " ".join(pred_tokens)
        stemmed_truth = " ".join(truth_tokens)
        
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
        scores = scorer.score(stemmed_truth, stemmed_pred)
        return {
            "rougeL_f1": round(scores['rougeL'].fmeasure, 4)
        }