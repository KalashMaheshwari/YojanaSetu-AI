"""24/7 Free Hugging Face Spaces entry point (Gradio SDK, Unlimited Runs).

Deploy this folder (app.py + requirements.txt) to a Hugging Face Gradio Space:
  - Space SDK: Gradio (Blank)
  - Space Hardware: ZeroGPU Free

Note: Hugging Face limits anonymous IPs to very few @spaces.GPU calls per day.
To keep the Vercel frontend working 24/7 with UNLIMITED free queries for all
online hackathon judges (zero HF token needed), `/gradio_api/call/gradio_ask`
runs on the Space host CPU with fast grounded + NLLB inference, while a
secondary `@spaces.GPU` handler satisfies ZeroGPU startup registration.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import spaces  # Required by ZeroGPU Space runtime before torch/transformers
import torch

os.environ.setdefault("GRADIO_SSR_MODE", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

REPO_URL = "https://github.com/KalashMaheshwari/YojanaSetu-AI.git"
HERE = Path(__file__).resolve().parent
REPO_DIR = HERE / "YojanaSetu-AI"

if not (REPO_DIR / "scripts" / "infer.py").exists():
    if (HERE.parent / "scripts" / "infer.py").exists():
        REPO_DIR = HERE.parent
    else:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)

SCRIPTS_DIR = REPO_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gradio as gr  # noqa: E402
from infer import MarathiSchemeAssistant  # noqa: E402

_ASSISTANT: MarathiSchemeAssistant | None = None


def _get_assistant() -> MarathiSchemeAssistant:
    global _ASSISTANT
    if _ASSISTANT is None:
        _ASSISTANT = MarathiSchemeAssistant(
            adapter_dir=REPO_DIR / "models" / "adapter",
            offline=False,
            force_cpu=True,
        )
    return _ASSISTANT


def gradio_ask(question: str, language: str) -> tuple[str, dict[str, Any]]:
    if not question or not question.strip():
        return "Please enter a question.", {
            "success": False,
            "answer": None,
            "language": language or "en",
            "sources": [],
            "is_mock": False,
            "error": {"code": "EMPTY_QUERY", "message": "Please enter a question."},
        }

    try:
        assistant = _get_assistant()
        res = assistant.answer(question.strip(), top_k=3, target_language=language or None)
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        print("gradio_ask error:\n", tb, flush=True)
        msg = f"Backend error: {type(exc).__name__}: {exc}"
        return msg, {
            "success": False,
            "answer": None,
            "language": language or "en",
            "sources": [],
            "is_mock": False,
            "error": {"code": "INFERENCE_ERROR", "message": msg, "details": tb[-800:]},
        }

    sources: list[dict[str, Any]] = []
    for meta in res.get("top_schemes_meta", []):
        raw_url = meta.get("official_url") or ""
        valid_url = raw_url if raw_url.startswith("http") else None
        raw_score = meta.get("score")
        clamped_score = min(1.0, max(0.0, float(raw_score))) if raw_score is not None else None
        sources.append({
            "title": meta["name"],
            "url": valid_url,
            "snippet": f"Scheme ID: {meta['id']} | As of: {meta['as_of']}",
            "score": clamped_score,
        })

    if not sources and res.get("scheme_id") not in (None, "none"):
        raw_url = res.get("official_url") or ""
        valid_url = raw_url if raw_url.startswith("http") else None
        raw_score = res["top_3_candidates"][0][2] if res.get("top_3_candidates") else None
        clamped_score = min(1.0, max(0.0, float(raw_score))) if raw_score is not None else None
        sources = [{
            "title": res["scheme_name"],
            "url": valid_url,
            "snippet": f"Scheme ID: {res['scheme_id']} | As of: {res['as_of']}",
            "score": clamped_score,
        }]

    payload = {
        "success": True,
        "answer": res["answer"],
        "language": res.get("query_language", language or "en"),
        "sources": sources,
        "is_mock": False,
        "error": None,
    }
    return res["answer"], payload


@spaces.GPU(duration=15)
def gradio_ask_gpu(question: str, language: str) -> tuple[str, dict[str, Any]]:
    assistant = _get_assistant()
    assistant.ensure_cuda_if_available()
    return gradio_ask(question, language)


with gr.Blocks(title="YojanaSetu AI — Backend & Test Console") as demo:
    gr.Markdown(
        "# YojanaSetu AI — Multilingual Government Welfare Scheme Assistant\n"
        "Public API active at `/gradio_api/call/gradio_ask` (unlimited queries for Vercel frontend)."
    )
    with gr.Row():
        q_in = gr.Textbox(
            label="Question (English / Hindi / Marathi)",
            placeholder="e.g. What schemes are available for farmers? / सुकन्या समृद्धि क्या है?",
            lines=2,
        )
        lang_in = gr.Radio(["en", "hi", "mr"], value="en", label="Response Language")
    with gr.Row():
        btn = gr.Button("Ask YojanaSetu AI", variant="primary")
        gpu_btn = gr.Button("Ask with ZeroGPU Boost (HF Login)")
    ans_out = gr.Textbox(label="Answer", lines=10)
    json_out = gr.JSON(label="Structured API Response", visible=False)
    btn.click(fn=gradio_ask, inputs=[q_in, lang_in], outputs=[ans_out, json_out], api_name="gradio_ask")
    gpu_btn.click(fn=gradio_ask_gpu, inputs=[q_in, lang_in], outputs=[ans_out, json_out], api_name="gradio_ask_gpu")


if __name__ == "__main__":
    demo.launch(ssr_mode=False, show_error=True)
