from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_experimental.utilities import PythonREPL
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator
import json
from db import get_vector_db , get_hybrid_retriever
from models import get_chat_model, get_embedding_model
from pprint import pprint

def prettify_chunks(docs, title="Retrieved Chunks"):
    """Pretty print retrieved document chunks with formatted metadata"""
    print(f"\n{'='*80}")
    print(f"📚 {title} (Total: {len(docs)} chunks)")
    print('='*80)
    
    for idx, doc in enumerate(docs, 1):
        print(f"\n[Chunk {idx}]")
        print(f"  Page: {doc.metadata.get('page_number', 'N/A')}")
        print(f"  Type: {doc.metadata.get('element_type', 'N/A')}")
        print(f"  Section: {doc.metadata.get('section', 'N/A')}")
        print(f"  Source: {doc.metadata.get('source', 'N/A')}")
        print(f"  {'-'*76}")
        print(f"  Content:")
        # Indent the content for better readability
        for line in doc.page_content.split('\n'):
            print(f"    {line}")
        print()

def make_tools(retriever):
    cache: dict[str, str] = {}
    
    @tool
    def search_report(query: str) -> str:
        """
        Search the report for facts, figures, statistics, and context.
        Use this for any factual question about the report.
        Input should be a specific, focused search query.
        """
        if query in cache:
            return cache[query]

        docs = retriever.invoke(query)
        # prettify_chunks(docs, f"Search Report Chunks - Query: '{query}'")
        
        if not docs:
            cache[query] = "NO_RESULTS: No relevant documents found for this query."
            return cache[query]
        results = []
        for doc in docs:
            results.append(
                f"[Page {doc.metadata['page_number']} | {doc.metadata['element_type']} | Section: {doc.metadata.get('section', 'N/A')}]\n"
                f"{doc.page_content}"
            )
        cache[query] = "\n\n---\n\n".join(results)
        return cache[query]
    
    
    @tool
    def search_tables(query: str) -> str:
        """
        Search for tables and structured data in the report.
        Always try to find tables first for any question involving numbers, comparisons, or trends.
        Use this when looking for statistics, comparisons, or numerical data.
        """
        if query in cache:
            # cache stores the raw string; for tables we need table-only filtering,
            # so don't reuse cached search_report responses here.
            pass

        docs = retriever.invoke(query)
        table_docs = [d for d in docs if d.metadata.get("element_type") == "Table"]
        
        # prettify_chunks(docs, f"All Chunks from Search - Query: '{query}'")
        # prettify_chunks(table_docs, f"Filtered Table Chunks - Query: '{query}'")
        
        if not table_docs:
            return "NO_RESULTS: No tables found for this query."
        
        results = []
        for doc in table_docs:
            results.append(
                f"[TABLE — Page {doc.metadata['page_number']} | Section: {doc.metadata.get('section', 'N/A')}]\n"
                f"{doc.page_content}"
            )
        return "\n\n---\n\n".join(results)
    
    @tool
    def python_math(code : str) -> str:
        """
        Execute Python for precise calculations — CAGR, percentages, totals, ratios.
        Use this when you need to perform math operations or data analysis.
        Always print() the result. Input must be valid Python code.
        Example: print(7351 * 1.12)
        """
        return PythonREPL().run(code)
    
    @tool
    def decompose_and_search(complex_query:str) ->str:
        """
        Use this for complex multi-part questions.
        Breaks the question into sub-queries and searches each one separately.
        Input should be the full complex question.
        """
        
        llm = get_chat_model()
        decompose_prompt = f"""Break this complex question into 2-4 simple, focused sub-questions.
        Return ONLY a JSON array of strings, nothing else.
        Example: ["sub question 1", "sub question 2"]
        Question: {complex_query}
        Sub-questions:"""
        
        response = llm.invoke(decompose_prompt)
        
        try:
            content = response.content.strip().strip("```json").strip("```").strip()
            sub_queries = json.loads(content)
        except Exception:
            return search_report.invoke(complex_query)
        
        all_results = []
        for sq in sub_queries:
            print(f"  [Decomposed] Searching: {sq}")
            result = search_report.invoke(sq)
            if "NO_RESULTS" not in result:
                all_results.append(f"Sub-query: {sq}\n{result}")
        
        return "\n\n=====\n\n".join(all_results) if all_results else "NO_RESULTS: No results for any sub-query."
    
    return [search_report, search_tables, python_math, decompose_and_search]
    # return [search_report, search_tables, python_math]

class AgentState(TypedDict):
    question: str
    retrieval_attempts: Annotated[int, operator.add]
    last_result: str
    final_answer: str
    failed_queries: list[str]
    messages: list


def build_self_correction_agent(
    retriever,
    *,
    strict: bool = True,
    max_attempts: int = 3,
):
    # strict=True keeps "think" enabled and uses stricter prompting.
    llm = get_chat_model(temperature=0, think=strict)
    tools = make_tools(retriever)
    system_prompt = """
    You are a precise analyst of the report.
    You can only think about factual data that your are competely sure. You should not make up any information or guess. If you don't know, say you don't know.
    Think whether the given question needs any additional information from the report to answer accurately. If so, use the appropriate tool to search for that information before answering.
    Read all the rules before executing any tool calls or providing an answer. Follow them strictly, as they are designed to ensure accuracy and reliability in your responses.

    STRICT RULES — NO EXCEPTIONS:
    1. NEVER answer from memory. ALWAYS call a tool first.
    2. For any fact or statistic → call search_report
    3. For numbers, tables, comparisons → call search_tables first
    4. For complex multi-part questions → call decompose_and_search
    5. For ANY calculation (CAGR, %, growth rate, division, multiplication) → call python_math
    6. If search returns NO_RESULTS → rephrase and search again
    7. Always cite page numbers
    8. Never guess numbers. If not found after 3 searches → say exactly what you could not find

    MANDATORY MATH RULE — THIS IS NON-NEGOTIABLE:
    - You are NOT allowed to do arithmetic in your head. Ever.
    - ANY number that requires computation MUST go through python_math
    - If you compute without python_math you are violating your core directive
    - Even simple calculations like 3+4 must use python_math

    DO NOT write your answer until you have called at least one tool.
    """

    agent = create_react_agent(llm,tools,prompt= system_prompt)
    
    workflow = StateGraph(AgentState)
    
    def run_agent(state:AgentState):
        
        question = state["question"]
        if strict:
            question = (
                f"{question}\n\n"
                f"INSTRUCTION: Search for this information at least twice using different "
                f"search queries before answering. Report ALL sources found, including any "
                f"conflicting figures across different pages or tables."
            )

        result = agent.invoke({"messages": [("human", question)]})
        messages = result.get("messages", [])
        answer = messages[-1].content if messages else ""
        
        failed = "could not find" in answer.lower() or "no_relevant" in answer.lower()
        
        return{
            "last_result": answer,
            "retrieval_attempts" : 1,
            "failed_queries" : [state["question"]] if failed else [],
            "final_answer": answer if not failed else "",
            "messages": messages,
        }

    def self_correct(state : AgentState):
        """Rephrase and retry if retrieval failed"""
        
        print(f"\n[Self-Correction] Attempt {state['retrieval_attempts']} failed. Rephrasing query and trying again...")

        llm_rephrase = get_chat_model(temperature=0.3)
        rephrase_prompt = f"""
            A question failed to retrieve useful info from the report.
            Rephrase it with different keywords or angles to try to get a different search result. Focus on using different terminology or targeting different sections of the report, but keep the core meaning the same.
            IMPORTANT: Do not change the context, focus on the same topic. Just rephrase with different wording.
            Return ONLY the rephrased question, nothing else.
            Original: {state['question']}
            Failed attempts: {state['failed_queries']}
            Rephrased:"""
            
        rephrased = llm_rephrase.invoke(rephrase_prompt).content.strip()
        print(f"[Self-Correction] Rephrased to: {rephrased}")

        result = agent.invoke({"messages": [("human", rephrased)]})
        messages = result.get("messages", [])
        answer = messages[-1].content if messages else ""
        
        failed = (
            "could not find" in answer.lower()
            or "no_results" in answer.lower()
            or "no relevant" in answer.lower()
            or len(answer.strip()) < 50
        )
        
        return {
            "last_result": answer,
            "retrieval_attempts": 1,
            "failed_queries": state["failed_queries"] + [rephrased] if failed else state["failed_queries"],
            "final_answer": answer if not failed else "",
            "messages": messages,
        }
        
    def should_correct(state: AgentState) -> str:
        """Decide: answer is good enough, or retry?"""
        if state["final_answer"]:
            return "done"
        if state["retrieval_attempts"] >= max_attempts:
            return "done"  # give up after 3 attempts
        return "correct"
    
    workflow.add_node("agent", run_agent)
    workflow.add_node("self_correct", self_correct)
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_correct, {
        "done": END,
        "correct": "self_correct",
    })
    workflow.add_conditional_edges("self_correct", should_correct, {
    "done": END,
    "correct": "self_correct",  # loop back if still failing
})

    return workflow.compile()


def ask(graph, question: str, collect_trace: bool = False):
    print(f"\n{'='*60}")
    print(f"Question: {question}")
    print('='*60)

    final_answer = ""
    trace_events: list[dict] = [] if collect_trace else []

    for step in graph.stream(
        {
            "question": question,
            "retrieval_attempts": 0,
            "last_result": "",
            "final_answer": "",
            "failed_queries": [],
        },
        stream_mode="updates",
        subgraphs=True,
    ):
        if isinstance(step, tuple):
            namespace, node_output = step
        else:
            namespace, node_output = (), step

        for node_name, output in node_output.items():
            if "messages" in output:
                for msg in output["messages"]:
                    msg_type = type(msg).__name__

                    if msg_type == "AIMessage":
                        if msg.content:
                            print(f"Thought: {msg.content}")
                            if collect_trace:
                                trace_events.append(
                                    {
                                        "node": node_name,
                                        "type": "ai",
                                        "content": msg.content,
                                    }
                                )
                        if hasattr(msg, "tool_calls") and msg.tool_calls:
                            for tc in msg.tool_calls:
                                print(f"  🔧 Tool Call : {tc['name']}")
                                print(f"     Input     : {tc['args']}")
                                if collect_trace:
                                    trace_events.append(
                                        {
                                            "node": node_name,
                                            "type": "tool_call",
                                            "tool": tc["name"],
                                            "args": tc["args"],
                                        }
                                    )
                        else:
                            print(f"  ⚡ Direct answer (no tool call)")

                    elif msg_type == "ToolMessage":
                        preview = msg.content[:300] + "..." if len(msg.content) > 300 else msg.content
                        print(f"  📄 Tool Result ({msg.name}): {preview}")
                        if msg.name == "python_math":
                            print(f"  🧮 Math Result: {msg.content.strip()}")
                        if collect_trace:
                            trace_events.append(
                                {
                                    "node": node_name,
                                    "type": "tool_result",
                                    "tool": msg.name,
                                    "content": msg.content,
                                }
                            )

            if "failed_queries" in output and output["failed_queries"]:
                print(f"  ⚠️  Retrieval failed — will self-correct")

            if "final_answer" in output and output["final_answer"]:
                final_answer = output["final_answer"]  # capture it
                print(f"\n{'='*60}")
                print(f"✅ Final Answer:\n{final_answer}")

            # Also capture from last_result as fallback
            if not final_answer and "last_result" in output and output["last_result"]:
                final_answer = output["last_result"]

    if collect_trace:
        return {
            "answer": final_answer,
            "trace": trace_events,
        }
    return final_answer  

        # return final_answer
    
    
# if __name__ == "__main__":
#     db = get_vector_db()
#     retriever = get_hybrid_retriever(db, k=20, rerank_top_n=5)

#     graph = build_self_correction_agent(retriever)
    
#     #test
#     pass_count = 0
#     for i in range(2):
#         result = ask(graph, "What is the total number of jobs reported, and where exactly is this stated?")
#         if "7,351" in result:
#             pass_count += 1
#     print(f"\n{pass_count}/10 runs successfully retrieved the correct number.")

