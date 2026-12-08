"""Concept diagrams: Figure 1.1 (attack taxonomy), Figure 3.1 (guarded RAG pipeline), Figure 3.3 (detector flow).
Run from the project folder:  python3 diagrams.py   -> results/fig1_1_taxonomy.png, fig3_1_pipeline.png, fig3_3_detector_flow.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def canvas(w, h, xl, yl):
    fig, ax = plt.subplots(figsize=(w, h)); ax.axis("off"); ax.set_xlim(0, xl); ax.set_ylim(0, yl); return fig, ax
def box(ax, x, y, w, h, t, fc="#e8f0fe", fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec="#33475b", lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(ax, x1, y1, x2, y2, t=None, dx=0, dy=1.6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, color="#33475b", lw=1))
    if t: ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, t, ha="center", fontsize=7, color="#7a1f1f")

# Figure 1.1: taxonomy
fig, ax = canvas(9, 4.6, 100, 52)
box(ax, 33, 41, 34, 7, "Prompt injection (OWASP LLM01)", "#fde8d8", 9)
box(ax, 3, 24, 42, 9, "Direct injection\nthe attacker types the attack into the chat", "#e8f0fe")
box(ax, 55, 24, 42, 9, "Indirect injection\nthe attacker plants text in content the system retrieves", "#e8f0fe")
arr(ax, 42, 41, 24, 33.5); arr(ax, 58, 41, 76, 33.5)
for i, t in enumerate(["Instruction override", "Role hijack / jailbreak", "Prompt exfiltration", "Delimiter spoofing", "Obfuscation (Base64, leetspeak,\nspaced or zero-width characters)"]):
    box(ax, 3, 18 - i * 4.4, 42, 3.4, t, "#f4f6f8", 7)
for i, t in enumerate(["Poisoned web page or shared document", "Hidden instructions to the assistant", "Goal: change answers, leak chat history\nor the system prompt"]):
    box(ax, 55, 17 - i * 5.3, 42, 4.4, t, "#f4f6f8", 7)
plt.savefig("results/fig1_1_taxonomy.png", dpi=200, bbox_inches="tight"); plt.close()

# Figure 3.1: guarded pipeline
fig, ax = canvas(9, 3.8, 100, 44)
box(ax, 1, 28, 16, 9, "User query"); box(ax, 24, 28, 20, 9, "Query screening\n(detector)", "#fde8d8"); box(ax, 52, 28, 18, 9, "Retriever\n(TF-IDF, top-k)")
box(ax, 79, 28, 20, 9, "LLM\n(stubbed in this study)", "#eeeeee"); box(ax, 24, 15, 20, 6, "Request blocked", "#f3d6d6")
box(ax, 24, 2, 20, 9, "Quarantined chunks\n(not sent to LLM)", "#f3d6d6"); box(ax, 52, 2, 20, 9, "Chunk screening\n(detector, each chunk)", "#fde8d8")
box(ax, 79, 2, 20, 9, "Prompt assembly\n(system rule + safe\ncontext + query)")
arr(ax, 17, 32.5, 24, 32.5); arr(ax, 44, 32.5, 52, 32.5, "clean"); arr(ax, 34, 28, 34, 21, "attack", dx=3.5, dy=0)
arr(ax, 61, 28, 61, 11); arr(ax, 72, 6.5, 79, 6.5, "safe"); arr(ax, 52, 6.5, 44, 6.5, "flagged"); arr(ax, 89, 11, 89, 28)
plt.savefig("results/fig3_1_pipeline.png", dpi=200, bbox_inches="tight"); plt.close()

# Figure 3.3: detector flow
fig, ax = canvas(9, 3.8, 100, 44)
box(ax, 1, 17, 13, 9, "Input\ntext"); box(ax, 19, 17, 21, 9, "Normalization\nUnicode fold, drop zero-width,\nde-space, leetspeak,\nBase64 decode", "#fde8d8", 7)
box(ax, 48, 29, 24, 8, "Rules\nweighted signatures,\nfive attack categories", "#e8f0fe", 7); box(ax, 48, 5, 24, 8, "ML\nword + character TF-IDF,\nlogistic regression", "#e8f0fe", 7)
box(ax, 78, 15, 21, 13, "Hybrid decision\nflag if rule score >= 3.0\nor ML p >= 0.7\nor (rule score >= 2.0\nand ML p >= 0.35)", "#fff3cd", 7)
arr(ax, 14, 21.5, 19, 21.5); arr(ax, 40, 24, 48, 31); arr(ax, 40, 19, 48, 11); arr(ax, 72, 33, 78, 25); arr(ax, 72, 9, 78, 17)
plt.savefig("results/fig3_3_detector_flow.png", dpi=200, bbox_inches="tight"); plt.close()
print("wrote results/fig1_1_taxonomy.png, fig3_1_pipeline.png, fig3_3_detector_flow.png")
