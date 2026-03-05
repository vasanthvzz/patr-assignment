import json
import os

from db import get_vector_db, get_hybrid_retriever
from agent import build_self_correction_agent, ask


TEST_QUERIES = {
    "test1_verification": "What is the total number of jobs reported, and where exactly is this stated?",
    "test2_data_synthesis": "Compare the concentration of 'Pure-Play' cybersecurity firms in the South-West against the National Average.",
    "test3_forecasting": "Based on our 2022 baseline and the stated 2030 job target, what is the required compound annual growth rate (CAGR) to hit that goal?",
}


def run_evaluations(output_dir: str = "logs") -> None:
    os.makedirs(output_dir, exist_ok=True)

    db = get_vector_db()
    retriever = get_hybrid_retriever(db, k=40, rerank_top_n=15)
    graph = build_self_correction_agent(retriever)

    for test_id, question in TEST_QUERIES.items():
        print(f"\nRunning {test_id}: {question}")
        result = ask(graph, question, collect_trace=True)

        out_path = os.path.join(output_dir, f"{test_id}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"Saved {test_id} trace to {out_path}")


if __name__ == "__main__":
    run_evaluations()

