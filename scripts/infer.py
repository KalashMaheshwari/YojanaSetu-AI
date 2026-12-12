"""M5: Offline CLI & API inference module for multilingual government welfare scheme QA.

Supports Marathi (LoRA + NLLB expansion), Hindi (Qwen2.5 EN + NLLB-200),
and English (Qwen2.5-1.5B-Instruct grounded synthesis), handling:
- Specific scheme queries (structured Overview, Eligibility, Benefits, Docs, Apply)
- Broad / multi-scheme / persona queries (lists & explains top matching schemes)
- Greetings / identity queries
- Out-of-scope & missing-fact polite refusals

Usage:
    python scripts/infer.py --question "पीएम किसान योजनेतून किती पैसे मिळतात?"
    python scripts/infer.py "मी विधवा आहे, वय 45, पेन्शन योजना आहे का?"
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_training_data import ENGLISH_SYSTEM_PROMPT, SYSTEM_PROMPT, format_scheme_context
from retrieve import SchemeRetriever

ADAPTER_DIR = ROOT / "models" / "adapter"
NLLB_MODEL_ID = "facebook/nllb-200-distilled-600M"
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")

GREETING_PATTERNS = {
    "hi", "hello", "hey", "hii", "hlo", "namaste", "namaskar",
    "who are you", "what are you", "wht are u", "who r u",
    "what can you do", "help",
    "नमस्कार", "हॅलो", "हेलो", "नमस्ते",
    "तू कोण आहेस", "तुम्ही कोण आहात", "आप कौन हैं", "तुम कौन हो",
}

BROAD_QUERY_KEYWORDS = (
    "what schemes", "which schemes", "available for", "eligible for",
    "schemes for", "list of", "suggest schemes", "any scheme", "all schemes",
    "farmer schemes", "women schemes", "student schemes",
    "i am a", "i'm a",
    "कोणत्या योजना", "कोणती योजना", "योजना आहेत", "योजना उपलब्ध",
    "पात्र आहे", "मी शेतकरी", "मी विधवा", "मी विद्यार्थी",
    "कौन सी योजना", "कौनसी योजना", "कौन से योजना", "योजनाएं",
    "योजनाएँ", "योजना उपलब्ध", "योजना हैं", "किसानों के लिए",
    "महिलाओं के लिए", "छात्रों के लिए", "मैं किसान", "मैं महिला",
    "मैं छात्र", "पात्र हूं", "पात्र हूँ",
)

DOMAIN_KEYWORDS = (
    "scheme", "yojana", "yojna", "benefit", "eligible", "eligibility",
    "document", "apply", "application", "pension", "loan", "scholarship",
    "subsidy", "farmer", "kisan", "woman", "women", "student", "widow",
    "health", "housing", "awas", "insurance", "helpline", "ration", "card",
    "samridhi", "samriddhi", "sukanya", "ayushman", "mudra", "ujjwala",
    "योजना", "पात्रता", "लाभ", "कागदपत्रे", "दस्तावेज़", "दस्तावेज", "अर्ज",
    "आवेदन", "पेन्शन", "पेंशन", "कर्ज", "ऋण", "शिष्यवृत्ती", "छात्रवृत्ति",
    "शेतकरी", "किसान", "महिला", "विधवा", "विद्यार्थी", "छात्र", "आवास",
    "विमा", "बीमा", "हेल्पलाईन", "हेल्पलाइन", "सुकन्या", "आयुष्मान", "मुद्रा",
)

SECTION_LABELS = {
    "en": {
        "schemeName": "Scheme Name",
        "overview": "Overview",
        "eligibility": "Eligibility",
        "benefits": "Benefits",
        "requiredDocuments": "Required Documents",
        "applicationProcess": "Application Process",
        "whereToApply": "Official Portal",
        "lastUpdated": "As of",
    },
    "hi": {
        "schemeName": "योजना का नाम",
        "overview": "सारांश",
        "eligibility": "पात्रता",
        "benefits": "लाभ",
        "requiredDocuments": "आवश्यक दस्तावेज़",
        "applicationProcess": "आवेदन प्रक्रिया",
        "whereToApply": "आवेदन कहाँ करें",
        "lastUpdated": "अंतिम अद्यतन",
    },
    "mr": {
        "schemeName": "योजनेचे नाव",
        "overview": "संक्षिप्त माहिती",
        "eligibility": "पात्रतेचे निकष",
        "benefits": "योजनेचे लाभ",
        "requiredDocuments": "आवश्यक कागदपत्रे",
        "applicationProcess": "अर्ज प्रक्रिया",
        "whereToApply": "अर्ज कुठे करावा",
        "lastUpdated": "शेवटचे अद्यतन",
    },
}


class MarathiSchemeAssistant:
    def __init__(self, adapter_dir: Path = ADAPTER_DIR, offline: bool = True, force_cpu: bool = False) -> None:
        self.offline = offline
        # Run small 118M embedding retriever on CPU so the LLM + NLLB keep GPU VRAM
        self.retriever = SchemeRetriever(device="cpu", offline=offline)
        self.retriever._ensure_index()
        meta = json.loads((adapter_dir / "adapter_run_meta.json").read_text(encoding="utf-8"))
        base_model_id = meta["base_model"]
        use_cpu = force_cpu or os.getenv("FORCE_CPU", "0") == "1"
        self._force_cpu = use_cpu
        has_cuda = False if use_cpu else torch.cuda.is_available()
        has_bnb = importlib.util.find_spec("bitsandbytes") is not None

        self.tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), local_files_only=offline)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ) if (has_cuda and has_bnb and meta.get("use_4bit", True)) else None

        base = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            device_map="auto" if bnb_cfg is not None else None,
            dtype=torch.float16 if has_cuda else torch.float32,
            quantization_config=bnb_cfg,
            local_files_only=offline,
        )
        if has_cuda and bnb_cfg is None:
            base = base.to("cuda")
        self.model = PeftModel.from_pretrained(base, str(adapter_dir), local_files_only=offline)
        self.model.eval()

        # Lazy-loaded NLLB-200 translator (eng_Latn -> hin_Deva / mar_Deva)
        self._nllb_tokenizer: AutoTokenizer | None = None
        self._nllb_model: AutoModelForSeq2SeqLM | None = None
        self._nllb_device = "cuda" if has_cuda else "cpu"

    def ensure_cuda_if_available(self) -> None:
        """Move CPU-preloaded models onto CUDA when entering a ZeroGPU worker."""
        if not torch.cuda.is_available():
            return
        self._force_cpu = False
        if self.model.device.type != "cuda":
            self.model = self.model.to(device="cuda", dtype=torch.float16)
        self._nllb_device = "cuda"
        if self._nllb_model is not None and next(self._nllb_model.parameters()).device.type != "cuda":
            self._nllb_model = self._nllb_model.to(device="cuda", dtype=torch.float16)

    def _ensure_nllb(self) -> None:
        if not self._force_cpu and torch.cuda.is_available():
            self._nllb_device = "cuda"
        else:
            self._nllb_device = "cpu"
        if self._nllb_model is not None:
            return
        self._nllb_tokenizer = AutoTokenizer.from_pretrained(
            NLLB_MODEL_ID, src_lang="eng_Latn", local_files_only=self.offline
        )
        dtype = torch.float16 if self._nllb_device == "cuda" else torch.float32
        self._nllb_model = AutoModelForSeq2SeqLM.from_pretrained(
            NLLB_MODEL_ID, dtype=dtype, local_files_only=self.offline
        ).to(self._nllb_device)
        self._nllb_model.eval()

    def _translate_en_lines(self, lines: list[str], target_lang: str) -> list[str]:
        """Translate English lines to Hindi ('hi') or Marathi ('mr') while skipping empty lines."""
        if target_lang not in ("hi", "mr") or not lines:
            return lines
        self._ensure_nllb()
        assert self._nllb_tokenizer is not None and self._nllb_model is not None
        code = "hin_Deva" if target_lang == "hi" else "mar_Deva"
        forced_id = self._nllb_tokenizer.convert_tokens_to_ids(code)

        non_empty_idx = [i for i, ln in enumerate(lines) if ln.strip()]
        if not non_empty_idx:
            return lines
        batch_texts = [lines[i].strip() for i in non_empty_idx]

        translated_map: dict[int, str] = {}
        chunk_size = 8
        for start in range(0, len(batch_texts), chunk_size):
            # Normalize known scheme acronyms/terms so NLLB translates cleanly (e.g. "aadhaar" -> "Aadhaar Card")
            chunk = [
                re.sub(r"\baadhaar\b", "Aadhaar Card", t, flags=re.IGNORECASE)
                for t in batch_texts[start : start + chunk_size]
            ]
            idxs = non_empty_idx[start : start + chunk_size]
            inp = self._nllb_tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(self._nllb_device)
            with torch.no_grad():
                gen = self._nllb_model.generate(
                    **inp,
                    forced_bos_token_id=forced_id,
                    max_new_tokens=240,
                    num_beams=1,
                )
            decoded = self._nllb_tokenizer.batch_decode(gen, skip_special_tokens=True)
            for idx, txt in zip(idxs, decoded):
                translated_map[idx] = txt.strip()

        return [translated_map.get(i, lines[i]) for i in range(len(lines))]

    def _translate_to_en(self, text: str) -> str:
        """Translate Hindi/Marathi user question to clean English for English LLM reasoning."""
        if not DEVANAGARI_RE.search(text):
            return text
        self._ensure_nllb()
        assert self._nllb_tokenizer is not None and self._nllb_model is not None
        src_code = "mar_Deva" if any(w in text for w in ("आहे", "आहेत", "सांगा", "कोणत्या", "काय", "साठी", "मिळतात")) else "hin_Deva"
        prev_src = self._nllb_tokenizer.src_lang
        try:
            self._nllb_tokenizer.src_lang = src_code
            eng_id = self._nllb_tokenizer.convert_tokens_to_ids("eng_Latn")
            inp = self._nllb_tokenizer([text], return_tensors="pt", truncation=True, max_length=192).to(self._nllb_device)
            with torch.no_grad():
                gen = self._nllb_model.generate(**inp, forced_bos_token_id=eng_id, max_new_tokens=160, num_beams=1)
            return self._nllb_tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        finally:
            self._nllb_tokenizer.src_lang = prev_src

    def _generate_llm(
        self,
        messages: list[dict[str, str]],
        *,
        use_adapter: bool,
        max_new_tokens: int = 360,
        max_length: int = 1600,
    ) -> str:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to(self.model.device)
        with torch.no_grad():
            if use_adapter:
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.08,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                )
            else:
                with self.model.disable_adapter():
                    out = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        repetition_penalty=1.08,
                        pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                    )
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        reply = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return CJK_RE.sub("", reply).strip()

    def _build_structured_scheme_reply(self, scheme: dict[str, Any], lang: str) -> str:
        """Build a complete, grounded, multi-section reply rendered cleanly by answerParser.ts."""
        labels = SECTION_LABELS[lang]
        summary = (scheme.get("summary") or "").strip()
        elig = (scheme.get("eligibility_text") or "").strip()
        if "manually verified seed scheme" in elig.lower():
            elig = ""
        if not elig and isinstance(scheme.get("eligibility"), dict):
            ed = scheme["eligibility"]
            eparts = []
            if ed.get("gender"):
                eparts.append(f"Gender: {ed['gender']}")
            if ed.get("min_age") is not None or ed.get("max_age") is not None:
                lo = ed.get("min_age") if ed.get("min_age") is not None else "0"
                hi = ed.get("max_age") if ed.get("max_age") is not None else "any"
                eparts.append(f"Age: {lo} to {hi} years")
            if ed.get("occupation"):
                eparts.append("Occupation: " + ", ".join(ed["occupation"]))
            if ed.get("social_category"):
                eparts.append("Category: " + ", ".join(ed["social_category"]))
            if ed.get("other_conditions"):
                eparts.append("; ".join(ed["other_conditions"]))
            elig = " | ".join(eparts)
        benefits = (scheme.get("benefits") or "").strip()
        docs = [d.replace("_", " ").strip() for d in (scheme.get("documents_required") or []) if d and d.strip()][:8]
        steps = [st.strip() for st in (scheme.get("how_to_apply") or []) if st and st.strip()][:6]
        url = scheme.get("official_url") or "Not available"
        as_of = scheme.get("last_verified") or "Not available"

        if lang in ("hi", "mr"):
            to_translate: list[str] = []
            keys_order: list[str] = []
            if summary:
                to_translate.append(summary)
                keys_order.append("overview")
            if elig:
                to_translate.append(elig)
                keys_order.append("eligibility")
            if benefits:
                to_translate.append(benefits)
                keys_order.append("benefits")
            docs_start = len(to_translate)
            for d in docs:
                to_translate.append(d)
            steps_start = len(to_translate)
            for st in steps:
                to_translate.append(st)

            translated = self._translate_en_lines(to_translate, lang)
            tr_map = {k: translated[i] for i, k in enumerate(keys_order)}
            docs_tr = translated[docs_start:steps_start]
            steps_tr = translated[steps_start:]
        else:
            tr_map = {"overview": summary, "eligibility": elig, "benefits": benefits}
            docs_tr = docs
            steps_tr = steps

        sections: list[str] = [f"{labels['schemeName']}: {scheme['name']}"]
        if tr_map.get("overview"):
            sections.append(f"{labels['overview']}:\n{tr_map['overview']}")
        if tr_map.get("eligibility"):
            sections.append(f"{labels['eligibility']}:\n{tr_map['eligibility']}")
        if tr_map.get("benefits"):
            sections.append(f"{labels['benefits']}:\n{tr_map['benefits']}")
        if docs_tr:
            sections.append(f"{labels['requiredDocuments']}:\n" + "\n".join(f"- {d}" for d in docs_tr))
        if steps_tr:
            sections.append(f"{labels['applicationProcess']}:\n" + "\n".join(f"{i}. {st}" for i, st in enumerate(steps_tr, 1)))
        sections.append(f"{labels['whereToApply']}: {url}")
        sections.append(f"{labels['lastUpdated']}: {as_of}")
        return "\n\n".join(sections)

    def _answer_broad_query(self, question: str, hits: list[tuple[dict[str, Any], float]], lang: str) -> str:
        """Synthesize ALL top matching schemes, using LLM on GPU or fast grounded synthesis on CPU."""
        selected = hits[:4]
        if self.model.device.type == "cuda":
            ctx_blocks = []
            for idx, (s, _) in enumerate(selected, 1):
                lvl = s.get("level") or "central"
                st = s.get("state") or ("All India" if lvl == "central" else "State Scheme")
                ctx_blocks.append(
                    f"Scheme {idx}: {s['name']} | Level: {lvl} | Region: {st}\n"
                    f"Summary: {(s.get('summary') or 'Not specified')[:220]}\n"
                    f"Eligibility: {(s.get('eligibility_text') or 'Not specified')[:180]}\n"
                    f"Benefits: {(s.get('benefits') or 'Not specified')[:180]}"
                )
            ctx = "\n\n".join(ctx_blocks)
            en_question = self._translate_to_en(question) if DEVANAGARI_RE.search(question) else question

            msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are YojanaSetu AI, an Indian government welfare scheme assistant. "
                        "Using ONLY the schemes provided in the context, write a clear, helpful, explanatory English response "
                        f"that covers ALL {len(selected)} schemes (Scheme 1 through Scheme {len(selected)}). "
                        "For each scheme, format it as:\n"
                        "Scheme N: <Exact Scheme Name> (<Level / Region>)\n"
                        "- Overview & Eligibility: <1-2 sentences>\n"
                        "- Key Benefits: <1-2 sentences>\n"
                        "Do not invent facts, numbers, or skip any scheme."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {en_question}\n\n[Schemes Context]\n{ctx}",
                },
            ]
            en_reply = self._generate_llm(msgs, use_adapter=False, max_new_tokens=300, max_length=1500)
        else:
            # Fast grounded multi-scheme formatter on CPU-only deployments (avoids 60-90s CPU timeouts)
            en_blocks = ["Here are the matching government schemes:"]
            for idx, (s, _) in enumerate(selected, 1):
                lvl = s.get("level") or "central"
                st = s.get("state") or ("All India" if lvl == "central" else "State Scheme")
                sm = (s.get("summary") or "Not specified")[:240]
                el = (s.get("eligibility_text") or "")
                if "manually verified seed scheme" in el.lower():
                    el = "See official portal for detailed criteria."
                el = (el or "Not specified")[:200]
                bn = (s.get("benefits") or "Not specified")[:220]
                en_blocks.append(
                    f"Scheme {idx}: {s['name']} ({lvl}, {st})\n"
                    f"- Overview: {sm}\n"
                    f"- Eligibility: {el}\n"
                    f"- Key Benefits: {bn}"
                )
            en_reply = "\n\n".join(en_blocks)

        if lang in ("hi", "mr"):
            raw_lines = [ln.strip() for ln in en_reply.splitlines() if ln.strip()]
            tr_lines = self._translate_en_lines(raw_lines, lang)
            body = "\n".join(tr_lines)
        else:
            body = en_reply

        # Append exact official URLs cleanly outside NLLB so URLs never corrupt
        url_header = (
            "आधिकारिक स्रोत:" if lang == "hi" else ("अधिकृत स्रोत:" if lang == "mr" else "Official Sources:")
        )
        url_lines = [url_header]
        for idx, (s, _) in enumerate(selected, 1):
            url = s.get("official_url") or "Not available"
            as_of = s.get("last_verified") or "Not available"
            url_lines.append(f"{idx}. {s['name']} — {url} (As of: {as_of})")
        return f"{body}\n\n" + "\n".join(url_lines)

    def answer(self, question: str, top_k: int = 3, target_language: str | None = None) -> dict[str, Any]:
        has_devanagari = bool(DEVANAGARI_RE.search(question))
        lang = target_language if target_language in ("en", "hi", "mr") else ("mr" if has_devanagari else "en")
        q_clean = question.strip()
        q_lower = q_clean.lower()

        # 1. Greeting / identity guard
        if q_lower.rstrip("?!.") in GREETING_PATTERNS or any(
            q_lower.startswith(p) and len(q_lower.split()) <= 5
            for p in ("who are you", "what are you", "wht are u", "who r u", "who created", "what can you do")
        ):
            if lang == "mr":
                intro = (
                    "नमस्कार! मी योजनासेतू AI (YojanaSetu AI) आहे — भारतीय सरकारी कल्याणकारी योजनांबद्दल माहिती देणारा सहाय्यक. "
                    "तुम्ही मला कोणत्याही योजनेची पात्रता, फायदे, आवश्यक कागदपत्रे किंवा अर्ज प्रक्रिया मराठी, हिंदी किंवा इंग्रजीत विचारू शकता."
                )
            elif lang == "hi":
                intro = (
                    "नमस्ते! मैं योजनासेतू AI (YojanaSetu AI) हूँ — भारतीय सरकारी कल्याणकारी योजनाओं की जानकारी देने वाला सहायक। "
                    "आप मुझसे किसी भी योजना की पात्रता, लाभ, आवश्यक दस्तावेज़ या आवेदन प्रक्रिया के बारे में हिंदी, मराठी या अंग्रेज़ी में पूछ सकते हैं।"
                )
            else:
                intro = (
                    "Hello! I am YojanaSetu AI, an assistant for Indian government welfare schemes. "
                    "You can ask me about scheme eligibility, benefits, required documents, how to apply, or discover schemes for farmers, women, students, or senior citizens."
                )
            return {
                "question": question,
                "query_language": lang,
                "scheme_id": "none",
                "scheme_name": "YojanaSetu AI",
                "official_url": "Not available",
                "as_of": "Not available",
                "answer": intro,
                "top_3_candidates": [],
                "top_schemes_meta": [],
            }

        hits = self.retriever.search(question, top_k=max(top_k, 5))
        top_scheme, top_score = hits[0]

        # 2. Out-of-domain guard (unrelated non-scheme questions)
        has_domain_word = any(kw in q_lower for kw in DOMAIN_KEYWORDS)
        if not has_domain_word and top_score < 0.86:
            if lang == "mr":
                refusal = (
                    "क्षमस्व, मी फक्त भारतीय सरकारी कल्याणकारी योजनांबद्दल माहिती देऊ शकतो. "
                    "कृपया एखाद्या योजनेचे नाव किंवा विषय (उदा. शेतकरी योजना, शिष्यवृत्ती, पेन्शन, सुकन्या समृद्धी) विचारा."
                )
            elif lang == "hi":
                refusal = (
                    "क्षमा करें, मैं केवल भारतीय सरकारी कल्याणकारी योजनाओं के बारे में जानकारी दे सकता हूँ। "
                    "कृपया किसी योजना का नाम या श्रेणी (जैसे किसानों की योजनाएं, छात्रवृत्ति, पेंशन, सुकन्या समृद्धि) पूछें।"
                )
            else:
                refusal = (
                    "Sorry, I can only help with Indian government welfare schemes. "
                    "Please ask about a scheme name or category (such as farmer schemes, scholarships, pension, housing, or Sukanya Samriddhi)."
                )
            return {
                "question": question,
                "query_language": lang,
                "scheme_id": "none",
                "scheme_name": "Out of Scope",
                "official_url": "Not available",
                "as_of": "Not available",
                "answer": refusal,
                "top_3_candidates": [],
                "top_schemes_meta": [],
            }

        # 3. Broad / multi-scheme / persona query detection
        is_broad_query = any(kw in q_lower for kw in BROAD_QUERY_KEYWORDS)

        if is_broad_query and len(hits) > 1:
            reply = self._answer_broad_query(question, hits, lang)
            selected_hits = hits[:4]
            return {
                "question": question,
                "query_language": lang,
                "scheme_id": top_scheme["id"],
                "scheme_name": top_scheme["name"],
                "official_url": top_scheme.get("official_url") or "Not available",
                "as_of": top_scheme.get("last_verified") or "Not available",
                "answer": reply,
                "top_3_candidates": [(s["id"], s["name"], round(sc, 4)) for s, sc in hits[:4]],
                "top_schemes_meta": [
                    {
                        "id": s["id"],
                        "name": s["name"],
                        "official_url": s.get("official_url") or "Not available",
                        "as_of": s.get("last_verified") or "Not available",
                        "score": round(sc, 4),
                    }
                    for s, sc in selected_hits
                ],
            }

        # 4. Specific single-scheme query
        ctx = re.sub(r"Manually verified seed scheme\.?", "", format_scheme_context(top_scheme), flags=re.IGNORECASE)
        en_question = self._translate_to_en(question) if has_devanagari else question
        is_overview_q = any(
            kw in q_lower or kw in en_question.lower()
            for kw in (
                "what is", "about", "explain", "details", "overview", "tell me", "describe",
                "क्या है", "जानकारी", "बताएं", "बताइए", "विवरण",
                "काय आहे", "माहिती", "सांगा", "बद्दल",
            )
        )

        # First check unanswerable / targeted fact questions using the model
        if lang == "mr":
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{question}\n\n[योजनेचा संदर्भ / Scheme Context]\n{ctx}"},
            ]
            lora_reply = self._generate_llm(msgs, use_adapter=True, max_new_tokens=220, max_length=1400)
            refusal_markers = (
                "उपलब्ध नाही", "माहिती नाही", "संदर्भात नाही", "दिलेली नाही",
                "दिलेले नाही", "सापडली नाही", "नंबर नाही", "उल्लेख नाही",
                "not available", "cannot answer",
            )
            is_refusal = any(m in lora_reply.lower() for m in refusal_markers) or lora_reply.rstrip().endswith("नाही.")
            if is_refusal:
                reply = lora_reply
            elif not is_overview_q and len(lora_reply.split()) >= 18:
                reply = lora_reply
            else:
                reply = self._build_structured_scheme_reply(top_scheme, "mr")
        else:
            # For English / Hindi: check whether the asked fact exists (handles unanswerable queries cleanly)
            # and give an explanatory structured response when answering.
            # Check if user explicitly asks for contact/helpline/deadline details missing from scheme context
            missing_fact_checks = (
                (("helpline", "toll-free", "toll free", "phone number", "contact number", "customer care"), ("helpline", "toll-free", "toll free", "1800", "155261", "phone")),
                (("email", "e-mail"), ("@", "email")),
                (("last date", "deadline", "closing date"), ("last date", "deadline", "closing date", "valid till", "valid upto")),
            )
            ctx_lower = ctx.lower()
            q_check = en_question.lower()
            missing_hit = any(
                any(qk in q_check for qk in q_kws) and not any(ck in ctx_lower for ck in ctx_kws)
                for q_kws, ctx_kws in missing_fact_checks
            )
            if missing_hit:
                clean_refusal = (
                    f"The specific detail requested in your question is not available in the verified database record for {top_scheme['name']}. "
                    "Please check the official scheme portal for the latest contact or deadline details."
                )
                if lang == "hi":
                    clean_refusal = self._translate_en_lines([clean_refusal], "hi")[0]
                url = top_scheme.get("official_url") or "Not available"
                as_of = top_scheme.get("last_verified") or "Not available"
                lbl = SECTION_LABELS[lang]
                reply = f"{lbl['schemeName']}: {top_scheme['name']}\n\n{lbl['overview']}:\n{clean_refusal}\n\n{lbl['whereToApply']}: {url}\n{lbl['lastUpdated']}: {as_of}"
            elif is_overview_q:
                # Overview / "what is" questions directly get full explanatory structured cards
                reply = self._build_structured_scheme_reply(top_scheme, lang)
            else:
                msgs = [
                    {
                        "role": "system",
                        "content": (
                            "You are YojanaSetu AI. Answer ONLY using the provided Scheme Context. "
                            "If the user's specific question cannot be answered from the context, reply ONLY with "
                            "'NOT_IN_CONTEXT:' followed by one polite sentence explaining what information is missing. "
                            "Otherwise, explain the answer clearly in 3-5 sentences using ONLY facts from the context."
                        ),
                    },
                    {"role": "user", "content": f"Question: {en_question}\n\n[Scheme Context]\n{ctx}"},
                ]
                en_reply = self._generate_llm(
                    msgs,
                    use_adapter=False,
                    max_new_tokens=240 if self.model.device.type == "cuda" else 140,
                    max_length=1400,
                )

                en_refusal_markers = (
                    "not_in_context", "does not mention", "not mentioned",
                    "does not contain", "does not provide", "not provided",
                    "not available", "no mention", "no information",
                    "cannot find", "cannot answer", "not specified",
                    "no toll-free", "no toll free", "no helpline", "not listed",
                    "is not in the", "there is no", "could not find", "couldn't find",
                    "not found", "missing from", "unavailable", "doesn't mention",
                    "doesn't provide", "doesn't contain", "not include", "does not include",
                    "do not have", "don't have", "does not have", "doesn't have",
                    "no details", "i am sorry", "i'm sorry", "unfortunately",
                )
                is_short_refusal = len(en_reply.split()) < 45 and any(
                    m in en_reply.lower() for m in en_refusal_markers
                )
                if en_reply.lower().startswith("not_in_context:") or is_short_refusal:
                    clean_refusal = re.sub(r"^NOT_IN_CONTEXT:\s*", "", en_reply, flags=re.IGNORECASE).strip()
                    if not clean_refusal or clean_refusal.lower().rstrip(".") in ("brief reason", "reason"):
                        clean_refusal = f"That specific information is not available in our verified record for {top_scheme['name']}."
                    if lang == "hi":
                        clean_refusal = self._translate_en_lines([clean_refusal], "hi")[0]
                    url = top_scheme.get("official_url") or "Not available"
                    as_of = top_scheme.get("last_verified") or "Not available"
                    lbl = SECTION_LABELS[lang]
                    reply = f"{lbl['schemeName']}: {top_scheme['name']}\n\n{lbl['overview']}:\n{clean_refusal}\n\n{lbl['whereToApply']}: {url}\n{lbl['lastUpdated']}: {as_of}"
                elif len(en_reply.split()) < 40:
                    reply = self._build_structured_scheme_reply(top_scheme, lang)
                else:
                    if lang == "hi":
                        lines = [ln.strip() for ln in en_reply.splitlines() if ln.strip() and "http" not in ln.lower()]
                        body = "\n".join(self._translate_en_lines(lines, "hi"))
                    else:
                        body = re.sub(r"\(Official URL:.*?\)", "", en_reply).strip()
                    url = top_scheme.get("official_url") or "Not available"
                    as_of = top_scheme.get("last_verified") or "Not available"
                    lbl = SECTION_LABELS[lang]
                    reply = f"{lbl['schemeName']}: {top_scheme['name']}\n\n{lbl['overview']}:\n{body}\n\n{lbl['whereToApply']}: {url}\n{lbl['lastUpdated']}: {as_of}"

        return {
            "question": question,
            "query_language": lang,
            "scheme_id": top_scheme["id"],
            "scheme_name": top_scheme["name"],
            "official_url": top_scheme.get("official_url") or "Not available",
            "as_of": top_scheme.get("last_verified") or "Not available",
            "answer": reply,
            "top_3_candidates": [(s["id"], s["name"], round(sc, 4)) for s, sc in hits[:3]],
            "top_schemes_meta": [
                {
                    "id": top_scheme["id"],
                    "name": top_scheme["name"],
                    "official_url": top_scheme.get("official_url") or "Not available",
                    "as_of": top_scheme.get("last_verified") or "Not available",
                    "score": round(top_score, 4),
                }
            ],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Marathi/Hindi/English Welfare Scheme QA CLI")
    parser.add_argument("positional_question", nargs="?", help="Question in Marathi, Hindi, or English")
    parser.add_argument("-q", "--question", dest="flag_question", help="Question in Marathi, Hindi, or English")
    parser.add_argument("--lang", choices=["en", "hi", "mr"], default=None, help="Force output language")
    parser.add_argument("--online", action="store_true", help="Allow Hugging Face network access if not cached")
    args = parser.parse_args()

    question = args.flag_question or args.positional_question
    if not question:
        parser.error("Provide a question via --question or positional argument.")

    assistant = MarathiSchemeAssistant(offline=not args.online)
    res = assistant.answer(question, target_language=args.lang)
    print(f"Scheme Matched : {res['scheme_name']} ({res['scheme_id']})")
    print(f"Official URL   : {res['official_url']}")
    print(f"As of Date     : {res['as_of']}")
    print("-" * 60)
    print(res["answer"])


if __name__ == "__main__":
    main()
