import os
import json
import numpy as np
from datetime import datetime

# ----------------------
# Utility: Simple embeddings
# ----------------------
def embed_text(text: str) -> np.ndarray:
    """Simple embedding using character-level hashing into fixed vector."""
    vec = np.zeros(64)
    for ch in text.lower():
        vec[ord(ch) % 64] += 1
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ----------------------
# Memory System
# ----------------------
class MemoryAgent:
    def __init__(self):
        self.conversation_memory = []
        self.knowledge_base = []
        self.agent_state = {}

    def log_conversation(self, speaker, message):
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "speaker": speaker,
            "message": message,
        }
        self.conversation_memory.append(entry)
        return entry

    def store_knowledge(self, topic, content, source, agent, confidence=0.8):
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "topic": topic,
            "content": content,
            "source": source,
            "agent": agent,
            "confidence": confidence,
            "embedding": embed_text(content).tolist(),
        }
        self.knowledge_base.append(entry)
        return entry

    def update_agent_state(self, agent, task, status):
        self.agent_state.setdefault(agent, []).append(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "task": task,
                "status": status,
            }
        )

    def search_knowledge(self, query, top_k=3):
        q_emb = embed_text(query)
        scored = []
        for entry in self.knowledge_base:
            score = cosine_similarity(q_emb, np.array(entry["embedding"]))
            scored.append((score, entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:top_k]]

    def export_snapshot(self, folder="outputs"):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "memory_snapshot.json"), "w") as f:
            json.dump(
                {
                    "conversation": self.conversation_memory,
                    "knowledge": self.knowledge_base,
                    "agent_state": self.agent_state,
                },
                f,
                indent=2,
            )


# ----------------------
# Worker Agents
# ----------------------
class ResearchAgent:
    def __init__(self, knowledge_base):
        self.local_kb = knowledge_base

    def handle(self, query, memory: MemoryAgent):
        results = []
        for topic, data in self.local_kb.items():
            if topic.lower() in query.lower():
                results.extend(data)
        if not results:
            results = ["No direct information found."]
        memory.update_agent_state("ResearchAgent", query, "completed")
        return {
            "agent": "ResearchAgent",
            "results": results,
            "confidence": 0.7,
        }


class AnalysisAgent:
    def handle(self, task, inputs, memory: MemoryAgent):
        analysis = f"Analysis of {task}: Based on inputs: {inputs}."
        if "compare" in task.lower():
            analysis += " Comparison suggests each method has trade-offs."
        elif "analyze" in task.lower():
            analysis += " Analysis completed with basic reasoning."
        memory.update_agent_state("AnalysisAgent", task, "completed")
        memory.store_knowledge("analysis", analysis, "system", "AnalysisAgent")
        return {
            "agent": "AnalysisAgent",
            "analysis": analysis,
            "confidence": 0.8,
        }


# ----------------------
# Coordinator
# ----------------------
class Coordinator:
    def __init__(self, research_agent, analysis_agent, memory_agent):
        self.research = research_agent
        self.analysis = analysis_agent
        self.memory = memory_agent
        self.trace_log = []

    def log(self, message):
        entry = f"{datetime.utcnow().isoformat()} | {message}"
        print(entry)
        self.trace_log.append(entry)

    def handle_query(self, query):
        self.memory.log_conversation("user", query)
        self.log(f"Coordinator received query: {query}")

        # Step 1: Check if memory can answer directly
        prior = self.memory.search_knowledge(query, top_k=1)
        if prior and cosine_similarity(embed_text(query), np.array(prior[0]["embedding"])) > 0.85:
            self.log("Answer found in memory.")
            answer = prior[0]["content"]
            self.memory.log_conversation("system", answer)
            return answer

        # Step 2: Plan
        if any(word in query.lower() for word in ["analyze", "compare", "efficiency", "trade-off"]):
            plan = ["research", "analysis"]
        elif any(word in query.lower() for word in ["what", "list", "types", "find"]):
            plan = ["research"]
        elif "earlier" in query.lower() or "discuss" in query.lower():
            plan = ["memory"]
        else:
            plan = ["research"]

        self.log(f"Planned sequence: {plan}")

        # Step 3: Execute
        results = None
        for step in plan:
            if step == "research":
                res = self.research.handle(query, self.memory)
                results = res["results"]
                self.memory.store_knowledge("research", str(results), "mock", "ResearchAgent")
                self.log(f"ResearchAgent results: {results}")
            elif step == "analysis":
                res = self.analysis.handle(query, results, self.memory)
                results = res["analysis"]
                self.log(f"AnalysisAgent results: {results}")
            elif step == "memory":
                res = self.memory.search_knowledge(query, top_k=2)
                results = [r["content"] for r in res] if res else ["Nothing found in memory."]
                self.log(f"MemoryAgent results: {results}")

        # Step 4: Return
        final_answer = results if isinstance(results, str) else "\n".join(results)
        self.memory.log_conversation("system", final_answer)
        return final_answer

    def save_trace(self, folder="outputs"):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "trace_log.txt"), "w") as f:
            f.write("\n".join(self.trace_log))


# ----------------------
# Main Demo with Test Scenarios
# ----------------------
def run_demo():
    outputs_dir = "outputs"
    os.makedirs(outputs_dir, exist_ok=True)

    # Mock KB
    mock_kb = {
        "neural networks": [
            "Feedforward Neural Network",
            "Convolutional Neural Network",
            "Recurrent Neural Network",
        ],
        "transformer": [
            "Transformer uses self-attention mechanism",
            "Transformers are computationally intensive but parallelizable",
            "Trade-offs include efficiency vs. accuracy",
        ],
        "reinforcement learning": [
            "Policy gradient methods",
            "Q-learning",
            "Common challenges include sample inefficiency and instability",
        ],
        "optimizer": ["SGD", "Adam", "RMSprop"],
    }

    memory = MemoryAgent()
    research = ResearchAgent(mock_kb)
    analysis = AnalysisAgent()
    manager = Coordinator(research, analysis, memory)

    scenarios = {
        "simple_query": "What are the main types of neural networks?",
        "complex_query": "Research transformer architectures, analyze their computational efficiency, and summarize key trade-offs",
        "memory_test": "What did we discuss about neural networks earlier?",
        "multi_step": "Find recent papers on reinforcement learning, analyze their methodologies, and identify common challenges",
        "collaborative": "Compare Adam and SGD and recommend which is better for our use case.",
    }

    for name, query in scenarios.items():
        print(f"\n--- Running scenario: {name} ---")
        answer = manager.handle_query(query)
        with open(os.path.join(outputs_dir, f"{name}.txt"), "w") as f:
            f.write(f"Query: {query}\n\nAnswer:\n{answer}\n")
        print(f"Saved output to {outputs_dir}/{name}.txt")

    manager.save_trace(outputs_dir)
    memory.export_snapshot(outputs_dir)


if __name__ == "__main__":
    run_demo()

