# -*- coding: utf-8 -*-
"""
Result Evaluation Processor

Evaluates RAG results using LLM scoring:
- llm_retrieval_score: How relevant is the retrieved context for answering the question
- llm_ans_score: How correct is the predicted answer compared to ground truth
- semantic_f1: BERTScore-based semantic similarity between prediction and ground truth

Input:
- RetrievalResultData/{method}/{model}/{dataset}/answer.jsonl
- RetrievalResultData/{method}/{model}/{dataset}/retrieval.jsonl
- RawData/{dataset}/Question.json (ground truth)

Output:
- EvaluationData/ResultEvaluation/{model}/{dataset}/{method}.json
"""
import json
import os
import numpy as np
import spacy
from typing import Dict, List, Any, Optional
from openai import OpenAI
from tqdm import tqdm
from bert_score import score as bert_score
from sentence_transformers import SentenceTransformer

from Config.LLMConfig import LLMConfig
from Config.PathConfig import PathConfig
from Config.EmbConfig import EmbConfig
from RAGCore.Prompt.PromptTemplate import PromptTemplate
from BenchCore.Evaluation.ResultEvaluation.EvaluationSave import EvaluationSaver


class ResultEvaluator:
    """Evaluate RAG results with LLM scoring"""

    def __init__(self):
        """Initialize evaluator with LLM client"""
        self._setup_llm_client()

    def _setup_llm_client(self):
        """Setup LLM client for evaluation"""
        model_config = LLMConfig.get_model_config()
        self.model_name = model_config["model"]
        self.llm_client = OpenAI(
            api_key=model_config["api_key"],
            base_url=model_config["base_url"]
        )
        print(f"Initialized Evaluator LLM: {self.model_name}")

    def load_questions(self, dataset_name: str) -> Dict[int, Dict[str, Any]]:
        """Load questions with ground truth answers

        Returns:
            Dict mapping id -> {question, answer}
        """
        question_path = PathConfig.get_question_path(dataset_name)

        with open(question_path, 'r', encoding='utf-8') as f:
            first_char = f.read(1)
            f.seek(0)

            if first_char == '[':
                questions = json.load(f)
            else:
                questions = [json.loads(line) for line in f if line.strip()]

        return {q['id']: q for q in questions}

    def load_answers(self, model_name: str, dataset_name: str, method: str) -> Dict[int, str]:
        """Load RAG answers

        Args:
            model_name: Model name (e.g., "deepseek-chat")
            dataset_name: Dataset name
            method: "NaiveRAG" or "GraphRAG"

        Returns:
            Dict mapping id -> rag_answer
        """
        if method.lower() == "naive_rag" or method == "NaiveRAG":
            answer_path = PathConfig.get_naive_rag_path(model_name, dataset_name)
        else:
            answer_path = PathConfig.get_graph_rag_path(model_name, dataset_name)

        answers = {}
        with open(answer_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    answers[record['id']] = record.get('rag_answer', '')

        return answers

    def load_retrievals(self, model_name: str, dataset_name: str, method: str) -> Dict[int, List[str]]:
        """Load retrieval results (source sentences)

        Returns:
            Dict mapping id -> list of source sentences
        """
        if method.lower() == "naive_rag" or method == "NaiveRAG":
            base_path = PathConfig.get_naive_rag_path(model_name, dataset_name)
        else:
            base_path = PathConfig.get_graph_rag_path(model_name, dataset_name)

        retrieval_path = base_path.replace("answer.jsonl", "retrieval.jsonl")

        retrievals = {}
        with open(retrieval_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    # GraphRAG uses source_sentences (list of strings)
                    # NaiveRAG uses chunks (list of dicts with 'text' field)
                    if 'source_sentences' in record:
                        retrievals[record['id']] = record['source_sentences']
                    elif 'chunks' in record:
                        # Extract text from chunk dicts
                        chunks = record['chunks']
                        if chunks and isinstance(chunks[0], dict):
                            retrievals[record['id']] = [c.get('text', '') for c in chunks]
                        else:
                            retrievals[record['id']] = chunks
                    else:
                        retrievals[record['id']] = []

        return retrievals

    def evaluate_semantic_f1(self, ground_truth: str, predicted: str) -> float:
        """Evaluate semantic similarity using BERTScore

        Args:
            ground_truth: Ground truth answer
            predicted: Predicted answer

        Returns:
            F1 score from 0-1 (returns 0.0 for refusal answers)
        """
        if not predicted or not ground_truth:
            return 0.0

        # Return 0 for refusal answers
        if self._is_refusal(predicted):
            return 0.0

        try:
            _, _, f1 = bert_score(
                [predicted],
                [ground_truth],
                model_type=EmbConfig.BERTSCORE_MODEL,
                lang=EmbConfig.BERTSCORE_LANG,
                device=EmbConfig.BERTSCORE_DEVICE,
                verbose=False
            )
            return float(f1[0])
        except Exception as e:
            print(f"Warning: Failed to compute semantic F1: {e}")
            return 0.0

    def evaluate_semantic_f1_batch(self, ground_truths: List[str], predictions: List[str]) -> List[float]:
        """Evaluate semantic similarity for a batch using BERTScore

        Args:
            ground_truths: List of ground truth answers
            predictions: List of predicted answers

        Returns:
            List of F1 scores from 0-1 (0.0 for refusal answers)
        """
        if not predictions or not ground_truths:
            return []

        try:
            _, _, f1 = bert_score(
                predictions,
                ground_truths,
                model_type=EmbConfig.BERTSCORE_MODEL,
                lang=EmbConfig.BERTSCORE_LANG,
                device=EmbConfig.BERTSCORE_DEVICE,
                verbose=True
            )
            scores = f1.tolist()

            # Set refusal answers to 0.0
            for i, pred in enumerate(predictions):
                if self._is_refusal(pred):
                    scores[i] = 0.0

            return scores
        except Exception as e:
            print(f"Warning: Failed to compute semantic F1 batch: {e}")
            return [0.0] * len(predictions)

    def evaluate_soft_coverage(self, ground_truth: str, predicted: str) -> float:
        """Evaluate soft coverage using SentenceTransformer

        Soft COV: Mean of max similarities between GT (as fact) and prediction sentences.
        Measures how well the prediction covers the ground truth semantically.

        Args:
            ground_truth: Ground truth answer (treated as a single fact)
            predicted: Predicted answer

        Returns:
            Soft coverage score from 0-1 (returns 0.0 for refusal answers)
        """
        if not ground_truth or not predicted or not predicted.strip():
            return 0.0

        # Return 0 for refusal answers
        if self._is_refusal(predicted):
            return 0.0

        try:
            # Lazy load spacy and sentence transformer
            if not hasattr(self, '_nlp'):
                self._nlp = spacy.load("en_core_web_sm")
            if not hasattr(self, '_st_model'):
                self._st_model = SentenceTransformer(
                    EmbConfig.SENTENCE_TRANSFORMER_MODEL,
                    device=EmbConfig.SENTENCE_TRANSFORMER_DEVICE
                )

            # Split prediction into sentences using spacy
            doc = self._nlp(predicted)
            pred_sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            if not pred_sentences:
                pred_sentences = [predicted]

            # Treat GT as a single fact
            facts = [ground_truth]

            # Compute embeddings
            fact_embs = self._st_model.encode(facts, normalize_embeddings=True)
            pred_embs = self._st_model.encode(pred_sentences, normalize_embeddings=True)

            # Compute cosine similarity matrix: facts x pred_sentences
            sim_matrix = np.dot(fact_embs, pred_embs.T)

            # For each fact, find max similarity with any prediction sentence
            max_sims = sim_matrix.max(axis=1)

            # Soft COV: mean of max similarities
            soft_cov = float(max_sims.mean())

            return soft_cov

        except Exception as e:
            print(f"Warning: Failed to compute soft coverage: {e}")
            return 0.0

    def _is_refusal(self, answer: str) -> bool:
        """Check if answer is a refusal to answer"""
        if not answer:
            return True
        answer_lower = answer.lower()
        return "i cannot answer" in answer_lower or "cannot answer" in answer_lower

    def evaluate_faithfulness(self, predicted: str, retrieval_texts: List[str],
                               threshold: float = None) -> Optional[float]:
        """Evaluate faithfulness score using SentenceTransformer

        Faithfulness Score (FS): Measures how well the answer is grounded in retrieval.
        Each answer sentence is checked if it has support from retrieval content.

        Hard FS = (number of faithful sentences) / (total sentences)
        A sentence is faithful if max_sim(sentence, any_retrieval_sentence) >= threshold

        Args:
            predicted: Predicted answer
            retrieval_texts: List of retrieval content (chunks or source_sentences)
            threshold: Similarity threshold for Hard FS (default: from EmbConfig)

        Returns:
            Faithfulness score from 0-1, or None if answer is refusal
        """
        # Skip if answer is refusal
        if self._is_refusal(predicted):
            return None

        if not retrieval_texts:
            return 0.0

        if threshold is None:
            threshold = EmbConfig.FAITHFULNESS_THRESHOLD

        try:
            # Lazy load spacy and sentence transformer
            if not hasattr(self, '_nlp'):
                self._nlp = spacy.load("en_core_web_sm")
            if not hasattr(self, '_st_model'):
                self._st_model = SentenceTransformer(
                    EmbConfig.SENTENCE_TRANSFORMER_MODEL,
                    device=EmbConfig.SENTENCE_TRANSFORMER_DEVICE
                )

            # Split answer into sentences
            doc = self._nlp(predicted)
            pred_sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            if not pred_sentences:
                pred_sentences = [predicted]

            # Split retrieval texts into sentences
            retrieval_sentences = []
            for text in retrieval_texts:
                if text:
                    ret_doc = self._nlp(text)
                    retrieval_sentences.extend([sent.text.strip() for sent in ret_doc.sents if sent.text.strip()])

            if not retrieval_sentences:
                return 0.0

            # Compute embeddings
            pred_embs = self._st_model.encode(pred_sentences, normalize_embeddings=True)
            ret_embs = self._st_model.encode(retrieval_sentences, normalize_embeddings=True)

            # Compute cosine similarity matrix: pred_sentences x retrieval_sentences
            sim_matrix = np.dot(pred_embs, ret_embs.T)

            # For each answer sentence, find max similarity with any retrieval sentence
            max_sims = sim_matrix.max(axis=1)

            # Hard FS: count sentences with max_sim >= threshold
            faithful_count = (max_sims >= threshold).sum()
            hard_fs = float(faithful_count / len(pred_sentences))

            return hard_fs

        except Exception as e:
            print(f"Warning: Failed to compute faithfulness: {e}")
            return 0.0

    def evaluate_faithfulness_soft(self, predicted: str, retrieval_texts: List[str]) -> Optional[float]:
        """Evaluate soft faithfulness score (mean of max similarities)

        Args:
            predicted: Predicted answer
            retrieval_texts: List of retrieval content

        Returns:
            Soft faithfulness score from 0-1, or None if answer is refusal
        """
        # Skip if answer is refusal
        if self._is_refusal(predicted):
            return None

        if not retrieval_texts:
            return 0.0

        try:
            # Lazy load spacy and sentence transformer
            if not hasattr(self, '_nlp'):
                self._nlp = spacy.load("en_core_web_sm")
            if not hasattr(self, '_st_model'):
                self._st_model = SentenceTransformer(
                    EmbConfig.SENTENCE_TRANSFORMER_MODEL,
                    device=EmbConfig.SENTENCE_TRANSFORMER_DEVICE
                )

            # Split answer into sentences
            doc = self._nlp(predicted)
            pred_sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            if not pred_sentences:
                pred_sentences = [predicted]

            # Split retrieval texts into sentences
            retrieval_sentences = []
            for text in retrieval_texts:
                if text:
                    ret_doc = self._nlp(text)
                    retrieval_sentences.extend([sent.text.strip() for sent in ret_doc.sents if sent.text.strip()])

            if not retrieval_sentences:
                return 0.0

            # Compute embeddings
            pred_embs = self._st_model.encode(pred_sentences, normalize_embeddings=True)
            ret_embs = self._st_model.encode(retrieval_sentences, normalize_embeddings=True)

            # Compute cosine similarity matrix
            sim_matrix = np.dot(pred_embs, ret_embs.T)

            # Soft FS: mean of max similarities
            max_sims = sim_matrix.max(axis=1)
            soft_fs = float(max_sims.mean())

            return soft_fs

        except Exception as e:
            print(f"Warning: Failed to compute soft faithfulness: {e}")
            return 0.0

    def classify_answer(self, question: str, ground_truth: str, predicted: str) -> Dict[str, str]:
        """Classify answer correctness using LLM

        Args:
            question: The question
            ground_truth: Ground truth answer
            predicted: Predicted answer

        Returns:
            Dict with keys: label (correct/incorrect/incomplete), reason
        """
        if not predicted or not predicted.strip():
            return {"label": "incomplete", "reason": "No answer provided."}

        try:
            messages = PromptTemplate.get_answer_label_messages(question, ground_truth, predicted)
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.0,
                max_tokens=150
            )
            content = response.choices[0].message.content.strip()

            # Parse JSON response
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]

            result = json.loads(content)

            # Validate label
            if result.get("label") not in ["correct", "incorrect", "incomplete"]:
                result["label"] = "incomplete"

            return result

        except Exception as e:
            print(f"Warning: Failed to classify answer: {e}")
            return {"label": "incomplete", "reason": "Classification failed."}

    def classify_answers_comparison(
        self,
        question: str,
        ground_truth: str,
        naive_answer: str,
        graph_answer: str,
        qid: Any,
        qtype: str = "unknown"
    ) -> Dict[str, Any]:
        """Classify both naive and graph answers for comparison

        Args:
            question: The question
            ground_truth: Ground truth answer
            naive_answer: Answer from Naive RAG
            graph_answer: Answer from Graph RAG
            qid: Question ID
            qtype: Question type

        Returns:
            Dict with keys: id, type, naive, graph
        """
        naive_result = self.classify_answer(question, ground_truth, naive_answer)
        graph_result = self.classify_answer(question, ground_truth, graph_answer)

        return {
            "id": qid,
            "type": qtype,
            "naive": naive_result,
            "graph": graph_result
        }

    def evaluate(self, model_name: str, dataset_name: str, method: str,
                 resume: bool = True) -> List[Dict[str, Any]]:
        """Evaluate all results for a dataset and method

        Args:
            model_name: Model name (e.g., "deepseek-chat")
            dataset_name: Dataset name
            method: "naive_rag" or "graph_rag"
            resume: If True, skip already evaluated questions

        Returns:
            List of evaluation results
        """
        print(f"Evaluating {method} on {dataset_name} (model: {model_name})")

        # Load data
        questions = self.load_questions(dataset_name)
        answers = self.load_answers(model_name, dataset_name, method)

        print(f"Loaded {len(questions)} questions, {len(answers)} answers")

        # Load existing results if resuming
        results = []
        evaluated_ids = set()

        if resume:
            results = EvaluationSaver.load(model_name, dataset_name, method)
            if results:
                evaluated_ids = {r['id'] for r in results}
                print(f"Resuming: Found {len(evaluated_ids)} already evaluated")

        # Evaluate each question
        to_evaluate = [qid for qid in questions.keys() if qid in answers and qid not in evaluated_ids]

        if not to_evaluate:
            print("All questions already evaluated!")
            return results

        print(f"Evaluating {len(to_evaluate)} questions...")

        for qid in tqdm(to_evaluate, desc="Evaluating"):
            q_data = questions[qid]
            question = q_data['question']
            ground_truth = q_data['answer']
            predicted = answers.get(qid, '')

            # Evaluate using label classification
            label_result = self.classify_answer(question, ground_truth, predicted)

            result = {
                "id": qid,
                "label": label_result.get("label", "incomplete"),
                "reason": label_result.get("reason", "")
            }
            results.append(result)

            # Save incrementally
            if resume:
                EvaluationSaver.save(results, model_name, dataset_name, method)

        # Final save
        EvaluationSaver.save(results, model_name, dataset_name, method)

        return results

    def _ensure_models_loaded(self):
        """Ensure spacy and sentence transformer models are loaded"""
        if not hasattr(self, '_nlp'):
            print("Loading spacy model...")
            self._nlp = spacy.load("en_core_web_sm")
        if not hasattr(self, '_st_model'):
            print("Loading SentenceTransformer model...")
            self._st_model = SentenceTransformer(
                EmbConfig.SENTENCE_TRANSFORMER_MODEL,
                device=EmbConfig.SENTENCE_TRANSFORMER_DEVICE
            )

    def _compute_faithfulness_fast(self, predicted: str, retrieval_texts: List[str]) -> tuple:
        """Fast faithfulness computation without sentence splitting for retrieval

        Returns:
            (hard_score, soft_score) or (None, None) if refusal
        """
        if self._is_refusal(predicted):
            return None, None

        if not retrieval_texts:
            return 0.0, 0.0

        try:
            # Split answer into sentences
            doc = self._nlp(predicted)
            pred_sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            if not pred_sentences:
                pred_sentences = [predicted]

            # Use retrieval texts directly (no sentence splitting - much faster)
            retrieval_texts_clean = [t for t in retrieval_texts if t and t.strip()]
            if not retrieval_texts_clean:
                return 0.0, 0.0

            # Compute embeddings
            pred_embs = self._st_model.encode(pred_sentences, normalize_embeddings=True)
            ret_embs = self._st_model.encode(retrieval_texts_clean, normalize_embeddings=True)

            # Compute similarity
            sim_matrix = np.dot(pred_embs, ret_embs.T)
            max_sims = sim_matrix.max(axis=1)

            # Hard FS
            threshold = EmbConfig.FAITHFULNESS_THRESHOLD
            hard_fs = float((max_sims >= threshold).sum() / len(pred_sentences))
            # Soft FS
            soft_fs = float(max_sims.mean())

            return hard_fs, soft_fs

        except Exception as e:
            print(f"Warning: Failed to compute faithfulness: {e}")
            return 0.0, 0.0

    def _compute_soft_coverage_fast(self, ground_truth: str, predicted: str) -> float:
        """Fast soft coverage computation"""
        if not ground_truth or not predicted or not predicted.strip():
            return 0.0
        if self._is_refusal(predicted):
            return 0.0

        try:
            # Split prediction into sentences
            doc = self._nlp(predicted)
            pred_sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            if not pred_sentences:
                pred_sentences = [predicted]

            # Compute embeddings
            gt_emb = self._st_model.encode([ground_truth], normalize_embeddings=True)
            pred_embs = self._st_model.encode(pred_sentences, normalize_embeddings=True)

            # Compute similarity
            sim_matrix = np.dot(gt_emb, pred_embs.T)
            return float(sim_matrix.max())

        except Exception as e:
            print(f"Warning: Failed to compute soft coverage: {e}")
            return 0.0

    def evaluate_comparison_batch(
        self,
        data_list: List[Dict[str, Any]],
        output_dir: str,
        dataset_name: str = "dataset"
    ) -> Dict[str, List[Dict]]:
        """Batch evaluate both NaiveRAG and GraphRAG results

        Args:
            data_list: List of dicts with keys:
                - id: question id
                - type: question type
                - ground_truth: ground truth answer
                - naive_ans: NaiveRAG answer
                - graph_ans: GraphRAG answer
                - naive_ret: NaiveRAG retrieval texts (list)
                - graph_ret: GraphRAG retrieval texts (list)
            output_dir: Directory to save evaluation results
            dataset_name: Name of dataset (for display)

        Returns:
            Dict with keys: semantic_f1, soft_coverage, faithfulness
        """
        os.makedirs(output_dir, exist_ok=True)

        # Extract lists for batch processing
        ids = [d['id'] for d in data_list]
        types = [d.get('type', 'unknown') for d in data_list]
        ground_truths = [d['ground_truth'] for d in data_list]
        naive_answers = [d['naive_ans'] for d in data_list]
        graph_answers = [d['graph_ans'] for d in data_list]

        # ============ Semantic F1 (BERTScore batch) ============
        print("\n[1/3] Computing Semantic F1 (BERTScore batch)...")
        print("  Computing naive BERTScore...")
        naive_f1_scores = self.evaluate_semantic_f1_batch(ground_truths, naive_answers)
        print("  Computing graph BERTScore...")
        graph_f1_scores = self.evaluate_semantic_f1_batch(ground_truths, graph_answers)

        semantic_f1_results = [
            {"id": ids[i], "type": types[i], "naive_score": naive_f1_scores[i], "graph_score": graph_f1_scores[i]}
            for i in range(len(data_list))
        ]

        # ============ Soft Coverage & Faithfulness (Fast mode) ============
        print("\n[2/3] Computing Soft Coverage...")
        print("[3/3] Computing Faithfulness...")

        self._ensure_models_loaded()

        soft_coverage_results = []
        faithfulness_results = []

        for i, d in enumerate(tqdm(data_list, desc="Coverage & Faithfulness")):
            gt = d['ground_truth']
            naive_ans = d['naive_ans']
            graph_ans = d['graph_ans']
            naive_ret = d.get('naive_ret', [])
            graph_ret = d.get('graph_ret', [])

            # Soft Coverage (fast)
            naive_cov = self._compute_soft_coverage_fast(gt, naive_ans)
            graph_cov = self._compute_soft_coverage_fast(gt, graph_ans)
            soft_coverage_results.append({
                "id": ids[i], "type": types[i],
                "naive_score": naive_cov, "graph_score": graph_cov
            })

            # Faithfulness (fast - no retrieval sentence splitting)
            naive_hard, naive_soft = self._compute_faithfulness_fast(naive_ans, naive_ret)
            graph_hard, graph_soft = self._compute_faithfulness_fast(graph_ans, graph_ret)
            faithfulness_results.append({
                "id": ids[i], "type": types[i],
                "hard": {"naive": naive_hard, "graph": graph_hard},
                "soft": {"naive": naive_soft, "graph": graph_soft}
            })

        # ============ Save Results ============
        with open(os.path.join(output_dir, "semantic_f1.json"), 'w', encoding='utf-8') as f:
            json.dump(semantic_f1_results, f, indent=2, ensure_ascii=False)
        with open(os.path.join(output_dir, "soft_coverage.json"), 'w', encoding='utf-8') as f:
            json.dump(soft_coverage_results, f, indent=2, ensure_ascii=False)
        with open(os.path.join(output_dir, "faithfulness.json"), 'w', encoding='utf-8') as f:
            json.dump(faithfulness_results, f, indent=2, ensure_ascii=False)

        print(f"\nResults saved to {output_dir}")

        return {
            "semantic_f1": semantic_f1_results,
            "soft_coverage": soft_coverage_results,
            "faithfulness": faithfulness_results
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate RAG results")
    parser.add_argument("--model", type=str, default="deepseek-chat", help="Model name")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name")
    parser.add_argument("--method", type=str, required=True, choices=["naive_rag", "graph_rag"],
                        help="Method to evaluate")
    parser.add_argument("--no-resume", action="store_true", help="Don't resume from existing results")
    args = parser.parse_args()

    evaluator = ResultEvaluator()
    results = evaluator.evaluate(
        model_name=args.model,
        dataset_name=args.dataset,
        method=args.method,
        resume=not args.no_resume
    )

    # Print summary
    if results:
        correct = sum(1 for r in results if r['label'] == 'correct')
        incorrect = sum(1 for r in results if r['label'] == 'incorrect')
        incomplete = sum(1 for r in results if r['label'] == 'incomplete')
        total = len(results)
        print(f"\nEvaluation Complete!")
        print(f"  Total: {total} questions")
        print(f"  Correct: {correct} ({correct/total*100:.1f}%)")
        print(f"  Incorrect: {incorrect} ({incorrect/total*100:.1f}%)")
        print(f"  Incomplete: {incomplete} ({incomplete/total*100:.1f}%)")
