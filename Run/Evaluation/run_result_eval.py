#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run Result Evaluation

Evaluates RAG results (both retrieval and answer quality) using LLM scoring.

Usage:
    python run_result_eval.py --dataset musique --method graph_rag
    python run_result_eval.py --dataset musique --method naive_rag
    python run_result_eval.py --dataset musique --method graph_rag --no-resume
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from BenchCore.Evaluation.ResultEvaluation.EvaluationDo import ResultEvaluator
from Config.PathConfig import PathConfig
from Config.LLMConfig import LLMConfig


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate RAG results (retrieval + answer quality)",
        epilog="Model is configured in LLMConfig.py"
    )
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g., musique)")
    parser.add_argument("--method", type=str, required=True, choices=["naive_rag", "graph_rag"],
                        help="Method to evaluate")
    parser.add_argument("--no-resume", action="store_true", help="Don't resume from existing results")
    args = parser.parse_args()

    # Get model name from config
    model_config = LLMConfig.get_model_config()
    model_name = model_config["model"]

    print("=" * 60)
    print("Result Evaluation")
    print("=" * 60)
    print(f"Dataset: {args.dataset}")
    print(f"Method: {args.method}")
    print(f"Model: {model_name}")
    print(f"Resume: {not args.no_resume}")
    print("=" * 60)

    # Run evaluation
    evaluator = ResultEvaluator()
    results = evaluator.evaluate(
        model_name=model_name,
        dataset_name=args.dataset,
        method=args.method,
        resume=not args.no_resume
    )

    # Print summary
    if results:
        avg_retrieval = sum(r['llm_retrieval_score'] for r in results) / len(results)
        avg_answer = sum(r['llm_ans_score'] for r in results) / len(results)

        print("\n" + "=" * 60)
        print("Evaluation Complete!")
        print("=" * 60)
        print(f"Total questions: {len(results)}")
        print(f"Avg Retrieval Score: {avg_retrieval:.2f} / 10")
        print(f"Avg Answer Score: {avg_answer:.2f} / 10")

        output_path = PathConfig.get_result_eval_path(model_name, args.dataset, args.method)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
