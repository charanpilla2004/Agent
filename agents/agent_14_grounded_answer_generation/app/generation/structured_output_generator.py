"""Section 11: Structured JSON Parsing, Repair & Bounded Degraded Extractive Synthesizer."""
import json
import re
from typing import Any, Dict, List, Optional

from agents.agent_14_grounded_answer_generation.app.generation.query_scope_controller import (
    QueryScopeController,
)
from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
)
from agents.agent_14_grounded_answer_generation.app.prompts.templates import classify_question_style

JSON_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["answer", "status", "claims", "limitations"],
    "properties": {
        "answer": {"type": "string"},
        "status": {"type": "string", "enum": ["ANSWERED", "PARTIALLY_ANSWERED", "INSUFFICIENT_EVIDENCE", "CONFLICTED"]},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["claim_id", "text", "citations"],
                "properties": {
                    "claim_id": {"type": "string"},
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "sub_question_answers": {"type": "array"},
        "limitations": {"type": "array", "items": {"type": "string"}},
    },
}


class StructuredOutputParser:
    """Parses LLM JSON output defensively without silently accepting invalid schemas."""

    @staticmethod
    def parse(raw_text: str, parsed_json: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        if isinstance(parsed_json, dict) and "answer" in parsed_json:
            return parsed_json
        if not raw_text:
            return None
        s = raw_text.strip()
        fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.IGNORECASE)
        if fenced:
            s = fenced.group(1).strip()
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                return obj
        except Exception:
            m = re.search(r"\{[\s\S]*\}", s)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                        return obj
                except Exception:
                    return None
        return None

    @staticmethod
    def _clean_evidence_text(raw: str) -> str:
        """Strips contextual prefixes, URL page stamps, and citation bracket noise."""
        txt = (raw or "").strip()
        txt = re.sub(r"\[Document:[^\]]+\]\s*", "", txt)
        txt = re.sub(r"\[(?:CHUNK|CHK|CIT|ELEM)[A-Za-z0-9_.:-]*\]", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\blocalhost:\d+\s+\d+/\d+\b", "", txt, flags=re.IGNORECASE)
        return txt.strip()

    @staticmethod
    def _term_matched(qt: str, s_words: set[str]) -> float:
        if qt in s_words:
            return 1.0
        q_stem = qt[:-3] if (len(qt) > 6 and qt.endswith(("ion", "ing"))) else (qt[:-2] if (len(qt) > 5 and qt.endswith("ed")) else qt)
        for sw in s_words:
            if q_stem == sw or (len(q_stem) >= 5 and sw.startswith(q_stem)):
                return 0.9
            if qt.isalpha() and sw.isalpha() and len(qt) >= 6 and abs(len(qt) - len(sw)) <= 1:
                pref = 0
                while pref < min(len(qt), len(sw)) and qt[pref] == sw[pref]:
                    pref += 1
                suf = 0
                while suf < min(len(qt), len(sw)) - pref and qt[-(suf + 1)] == sw[-(suf + 1)]:
                    suf += 1
                if len(qt) == len(sw) and (len(qt) - pref - suf) <= 2:
                    return 0.85
                if abs(len(qt) - len(sw)) == 1 and (max(len(qt), len(sw)) - pref - suf) <= 1:
                    return 0.85
        return 0.0

    @staticmethod
    def _extract_structured_facts(raw_body: str, query_style: str, query_low: str, q_terms: set[str]) -> tuple[List[str], List[str]]:
        """Transforms raw pipe headers, certificate boilerplate, and multi-section chunks into focused natural claims."""
        caveats: List[str] = []
        lines = [ln.strip() for ln in re.split(r"\n+", raw_body or "") if ln.strip()]
        if not lines:
            return [], caveats

        if query_style == "exact_quote":
            return [" ".join(lines)], caveats

        # Split parent-expanded blocks into independent sections whenever a new date stamp or pipe header begins
        sections: List[Dict[str, Any]] = []
        cur_sec: Dict[str, Any] = {"title": None, "date": None, "items": [], "lines": []}
        for ln in lines:
            if re.fullmatch(r"[A-Za-z]{3,9}['’]?\s*\d{2,4}", ln):
                if cur_sec["lines"] or cur_sec["items"] or cur_sec["title"]:
                    sections.append(cur_sec)
                    cur_sec = {"title": None, "date": None, "items": [], "lines": []}
                cur_sec["date"] = ln
                continue
            if ln.count("|") >= 2:
                if cur_sec["lines"] or cur_sec["items"] or cur_sec["title"]:
                    sections.append(cur_sec)
                    cur_sec = {"title": None, "date": cur_sec.get("date") if not (cur_sec["lines"] or cur_sec["items"]) else None, "items": [], "lines": []}
                parts = [p.strip(" |-•") for p in ln.split("|") if p.strip(" |-•")]
                if parts:
                    cur_sec["title"] = parts[0]
                    cur_sec["items"].extend(parts[1:])
                continue
            cur_sec["lines"].append(ln)
        if cur_sec["lines"] or cur_sec["items"] or cur_sec["title"]:
            sections.append(cur_sec)

        # If chunk contains multiple titled project sections (e.g. expanded resume parent), filter to query-relevant section(s)
        titled_secs = [sec for sec in sections if sec["title"]]
        if len(titled_secs) > 1 and q_terms:
            scored_secs: List[Tuple[float, Dict[str, Any]]] = []
            for sec in sections:
                sec_blob = " ".join([sec["title"] or ""] + sec["items"] + sec["lines"]).lower()
                sec_words = set(re.findall(r"[a-z0-9]+", sec_blob))
                title_words = set(re.findall(r"[a-z0-9]+", (sec["title"] or "").lower()))
                title_hit = sum(StructuredOutputParser._term_matched(qt, title_words) for qt in q_terms)
                body_hit = sum(StructuredOutputParser._term_matched(qt, sec_words) for qt in q_terms)
                scored_secs.append((title_hit * 2.5 + body_hit, sec))
            best_sc = max(sc for sc, _ in scored_secs)
            if best_sc >= 1.0:
                sections = [sec for sc, sec in scored_secs if sc >= best_sc * 0.65]

        all_out_sents: List[str] = []
        wants_tech_list = query_style == "list" or bool(
            re.search(r"\b(?:technolog(?:y|ies)|tech\s*stack|tools?|frameworks?|libraries|skills?|languages?)\b", query_low)
        )

        for sec in sections:
            cleaned_segments: List[str] = []
            date_stamp: Optional[str] = sec.get("date")
            raw_sec_blob = "\n".join(sec["lines"])
            for ln in sec["lines"]:
                dm = re.search(
                    r"\b(?:[A-Z]{2,}\s+)?Date:\s*([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?)\s*(?:INTERNSHIP\s+CERTIFICATE)?",
                    ln,
                    re.IGNORECASE,
                )
                if dm:
                    cert_date = dm.group(1).strip()
                    ln = ln[dm.end():].strip()
                    if not re.search(r"\b\d{4}\b", cert_date):
                        caveats.append(f"Certificate date is listed as '{cert_date}' (year omitted in document).")
                    else:
                        date_stamp = cert_date
                    if not ln:
                        continue
                cert_m = re.match(
                    r"^(?:This is to certify that\s+)(.+?)\s+has successfully completed\s+(.+?)(?:\.|$)(.*)",
                    ln,
                    flags=re.IGNORECASE,
                )
                if cert_m:
                    subj = cert_m.group(1).strip()
                    completed_what = cert_m.group(2).strip()
                    rest = cert_m.group(3).strip()
                    if re.search(r"\bfor\s+months\b", completed_what, re.IGNORECASE):
                        completed_what = re.sub(r"\s*\bfor\s+months\b", "", completed_what, flags=re.IGNORECASE).strip()
                        caveats.append("Exact numeric duration in months is unspecified in the certificate text.")
                        dur_note = " with duration stated as 'for months'"
                    else:
                        dur_note = ""
                    d_match = date_stamp or (
                        re.search(r"Date:\s*([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?)", raw_sec_blob, re.IGNORECASE).group(1)
                        if re.search(r"Date:\s*([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?)", raw_sec_blob, re.IGNORECASE)
                        else None
                    )
                    if d_match:
                        if not re.search(r"\b\d{4}\b", d_match):
                            caveats.append(f"Certificate date is listed as '{d_match}' (year omitted in document).")
                        cleaned_segments.append(f"{subj} successfully completed {completed_what}{dur_note} (certificate dated {d_match}).")
                    else:
                        cleaned_segments.append(f"{subj} successfully completed {completed_what}{dur_note}.")
                    if rest:
                        ln = rest
                    else:
                        continue

                ln = re.sub(r"^(?:[-•*]+\s*)+", "", ln).strip()
                if ln and not re.fullmatch(r"[\W_]+", ln):
                    cleaned_segments.append(ln)

            merged_sents: List[str] = []
            buf = ""
            for seg in cleaned_segments:
                if not buf:
                    buf = seg
                elif seg[0].islower() or not buf.endswith((".", "!", "?", ":")):
                    joiner = " " if not buf.endswith("-") else ""
                    buf = f"{buf.rstrip('-')}{joiner}{seg}".strip()
                else:
                    merged_sents.append(buf)
                    buf = seg
            if buf:
                merged_sents.append(buf)

            sec_sents: List[str] = []
            for blk in merged_sents:
                for s in re.split(r"(?<=[.!?])\s+", blk):
                    st = s.strip()
                    if len(st) >= 8:
                        sec_sents.append(st)

            if sec["items"]:
                title_lbl = sec["title"] or "the project"
                stack_str = ", ".join(sec["items"])
                if wants_tech_list:
                    sec_sents.insert(0, f"The technologies used in {title_lbl} are {stack_str}.")
                else:
                    summary_desc = sec_sents[0] if sec_sents else ""
                    if summary_desc:
                        first_char = summary_desc[0].lower() if (len(summary_desc) > 1 and not summary_desc[:3].isupper()) else summary_desc[0]
                        sec_sents[0] = f"{title_lbl} ({date_stamp + ', ' if date_stamp else ''}built with {stack_str}): {first_char}{summary_desc[1:]}"
                    else:
                        sec_sents.insert(0, f"{title_lbl} uses {stack_str}.")
            # Filter out trailing signature/greeting sign-off boilerplate unless specifically asking for contact info
            if not re.search(r"\b(?:contact|phone|address|sign|manager|hr)\b", query_low):
                sec_sents = [
                    s for s in sec_sents
                    if not re.search(r"\b(?:wish (?:him|her|them) all the best|please contact at|for myblocks name:)\b", s, re.IGNORECASE)
                ]
            all_out_sents.extend(sec_sents)

        return all_out_sents, caveats

    @staticmethod
    def build_extractive_fallback(
        *,
        request: Agent14GenerateRequest,
        evidence: List[ContextEvidenceItemInput],
    ) -> Dict[str, Any]:
        """Deterministic question-aware grounded synthesizer used ONLY when remote LLM providers are unavailable."""
        scoped_result = QueryScopeController.build_scoped_fallback(
            request=request,
            evidence=evidence,
        )
        if scoped_result and isinstance(scoped_result.get("answer"), str):
            return scoped_result

        q_raw = (request.original_query or "").strip()
        q_low = q_raw.lower()
        q_style = classify_question_style(q_raw)
        q_stopwords = {
            "what", "is", "are", "the", "a", "an", "of", "in", "on", "to", "for", "and", "or",
            "how", "many", "do", "does", "did", "explain", "describe", "tell", "me", "about",
            "our", "company", "documents", "across", "their", "what's", "was", "were", "which",
            "used", "this", "project", "summarize", "summary", "available", "information",
        }
        q_terms = {
            w for w in re.findall(r"[a-z0-9]+", q_low)
            if len(w) >= 2 and w not in q_stopwords
        }

        # Specific target metric/attribute check (never hallucinate or dump unrelated lines when absent!)
        specific_metric_tokens = [
            tok for tok in ("cgpa", "gpa", "cac", "ltv", "churn", "arr", "mrr", "ssn")
            if re.search(rf"\b{tok}\b", q_low)
        ]
        if specific_metric_tokens:
            all_ev_low = " ".join(StructuredOutputParser._clean_evidence_text(e.text).lower() for e in evidence)
            missing_metrics = [m.upper() for m in specific_metric_tokens if not re.search(rf"\b{m}\b", all_ev_low)]
            if len(missing_metrics) == len(specific_metric_tokens):
                msg = (
                    f"The provided documents do not contain {', '.join(missing_metrics)} "
                    f"information needed to answer this question."
                )
                return {
                    "answer": msg,
                    "status": "INSUFFICIENT_EVIDENCE",
                    "claims": [],
                    "sub_question_answers": [],
                    "limitations": [f"Requested attribute(s) not present in retrieved evidence: {', '.join(missing_metrics)}."],
                }

        scored_sentences: List[tuple[float, str, str]] = []
        all_caveats: List[str] = []
        for idx, item in enumerate(evidence[:6]):
            body = StructuredOutputParser._clean_evidence_text(item.text)
            sents, item_caveats = StructuredOutputParser._extract_structured_facts(body, q_style, q_low, q_terms)
            all_caveats.extend(item_caveats)
            if not sents and body:
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if len(s.strip()) >= 10] or [body[:280]]
            for s_idx, sent in enumerate(sents):
                s_low = sent.lower()
                s_words = set(re.findall(r"[a-z0-9]+", s_low))
                matched_w = sum(StructuredOutputParser._term_matched(qt, s_words) for qt in q_terms) if q_terms else 0.0
                overlap = (matched_w / len(q_terms)) if q_terms else 0.5
                # Slight bonus for position & item order when tie, plus lead structural summary sentence
                lead_bonus = 0.15 if (s_idx == 0 and idx == 0 and ":" in sent[:80]) else 0.0
                score = overlap + lead_bonus + max(0.0, 0.12 - idx * 0.02 - s_idx * 0.01)
                scored_sentences.append((score, sent, item.chunk_id))

        ev_doc_by_chunk = {e.chunk_id: e.document_id for e in evidence}
        scored_sentences.sort(key=lambda t: t[0], reverse=True)
        top_score = scored_sentences[0][0] if scored_sentences else 0.0
        top_doc_id = ev_doc_by_chunk.get(scored_sentences[0][2]) if scored_sentences else None
        max_claims = 5 if q_style in ("summarize", "describe", "compare", "list") else 3
        claims: List[Dict[str, Any]] = []
        answer_lines: List[str] = []
        seen_sents: set[str] = set()
        for score, sent, cid_chunk in scored_sentences:
            same_top_doc = top_doc_id is not None and ev_doc_by_chunk.get(cid_chunk) == top_doc_id
            rel_mult = 0.45 if same_top_doc else 0.55
            min_keep_score = max(0.30, top_score * rel_mult) if top_score >= 0.45 else 0.0
            if claims and score < min_keep_score:
                continue
            norm = re.sub(r"\W+", " ", sent.lower()).strip()
            if norm in seen_sents:
                continue
            seen_sents.add(norm)
            clm_id = f"CLM-{len(claims) + 1:03d}"
            claims.append({"claim_id": clm_id, "text": sent, "citations": [cid_chunk]})
            answer_lines.append(sent)
            if len(claims) >= max_claims:
                break

        limitations: List[str] = list(dict.fromkeys(all_caveats))
        status = "ANSWERED" if claims else "INSUFFICIENT_EVIDENCE"
        unresolved_confs = [c for c in request.conflicts if c.resolution_status == "UNRESOLVED"]
        if unresolved_confs:
            status = "CONFLICTED"
            for cf in unresolved_confs[:2]:
                if cf.explanation:
                    limitations.append(cf.explanation)
                    if q_style == "compare" and cf.explanation not in answer_lines:
                        answer_lines.append(cf.explanation)
        elif request.evidence_status.upper() == "PARTIAL_GENERATION" and claims:
            status = "PARTIALLY_ANSWERED"
            limitations.append("Only part of the user's question had verified supporting evidence.")

        if q_style == "summarize" and len(answer_lines) > 1:
            final_prose = "\n".join(f"- {line}" for line in answer_lines)
        else:
            final_prose = " ".join(answer_lines).strip()

        return {
            "answer": final_prose if final_prose else "Insufficient verified evidence was found to answer this question.",
            "status": status,
            "claims": claims,
            "sub_question_answers": [],
            "limitations": limitations,
        }
