"""Section 7: Role-Separated Message & Safe Prompt Builder (Zero Unsafe Template Evaluation)."""
import json
from typing import List, Tuple

from agents.agent_14_grounded_answer_generation.app.generation.query_scope_controller import (
    QueryScopeAnalyzer,
    QueryScopeController,
)
from agents.agent_14_grounded_answer_generation.app.models.request_models import Agent14GenerateRequest
from agents.agent_14_grounded_answer_generation.app.prompts.prompt_registry import prompt_registry
from agents.agent_14_grounded_answer_generation.app.prompts.templates import (
    QUESTION_STYLE_INSTRUCTIONS,
    classify_question_style,
)
from agents.agent_14_grounded_answer_generation.app.providers.base import ProviderMessage
from agents.agent_14_grounded_answer_generation.app.safety.prompt_injection_guard import (
    sanitize_untrusted_text,
)

OUTPUT_JSON_SCHEMA_INSTRUCTION = (
    "Return valid JSON ONLY matching this exact schema:\n"
    "{\n"
    '  "answer": "<complete self-contained grounded user answer containing all requested facts, items, counts, or bullets directly — NEVER end with a colon leaving details only in claims>",\n'
    '  "status": "ANSWERED | PARTIALLY_ANSWERED | INSUFFICIENT_EVIDENCE | CONFLICTED",\n'
    '  "claims": [\n'
    '    {"claim_id": "CLM-001", "text": "<atomic factual claim>", "citations": ["<exact chunk_id>"]}\n'
    "  ],\n"
    '  "sub_question_answers": [\n'
    '    {"subquestion_id": "<id>", "question_text": "<text>", "answer": "<sub-answer>", "citations": ["<chunk_id>"], "status": "ANSWERED | INSUFFICIENT"}\n'
    "  ],\n"
    '  "limitations": ["<explicit unsupported gap or uncertainty if any>"]\n'
    "}"
)


class PromptMessageBuilder:
    """Separates system/developer rules, query, decomposition, delimited untrusted evidence & JSON instructions."""

    @staticmethod
    def build(
        *,
        request: Agent14GenerateRequest,
        profile: str,
        repair_hint: str | None = None,
    ) -> Tuple[List[ProviderMessage], str, str]:
        reg = prompt_registry.get(profile)
        messages: List[ProviderMessage] = []

        # 1. System Instructions (trusted root)
        messages.append(ProviderMessage(role="system", content=reg.spec.system_prompt))

        # 2. Application / Developer Instructions + Question-Aware Synthesis & Strict Query Scope
        q_style = classify_question_style(request.original_query)
        style_guidance = QUESTION_STYLE_INSTRUCTIONS.get(q_style, QUESTION_STYLE_INSTRUCTIONS["factual_qa"])
        scope_spec = QueryScopeAnalyzer.analyze(
            request.original_query,
            sub_questions=[sq.question_text for sq in (request.sub_questions or []) if sq.question_text],
        )
        scope_guidance = QueryScopeController.build_prompt_guidance(scope_spec)
        dev_instr = f"{reg.spec.developer_instructions}\nQUESTION_TYPE ({q_style}): {style_guidance}\n{scope_guidance}"
        if repair_hint:
            dev_instr = f"{dev_instr}\nREPAIR REQUIREMENT FROM VALIDATION: {repair_hint}"
        messages.append(ProviderMessage(role="developer", content=dev_instr))

        # 3. Runtime Metadata (developer role, never from untrusted text)
        meta_block = json.dumps(
            {
                "request_id": request.request_id,
                "context_package_id": request.context_package_id,
                "evidence_count": len(request.evidence),
                "conflict_count": len(request.conflicts),
                "sub_question_count": len(request.sub_questions),
            }
        )
        messages.append(ProviderMessage(role="developer", content=f"RUNTIME_METADATA: {meta_block}"))

        # 4. Question Decomposition (separated cleanly)
        if request.sub_questions:
            sq_lines = [
                f"- [{sq.subquestion_id}] {sanitize_untrusted_text(sq.question_text)}"
                for sq in request.sub_questions
            ]
            messages.append(
                ProviderMessage(role="user", content="DECOMPOSED_SUB_QUESTIONS:\n" + "\n".join(sq_lines))
            )

        # 4.5 Persistent Conversational Memory (strictly separated from verified company documents)
        mem_text = (request.conversation_memory_context or "").strip()
        if not mem_text and request.conversation_history:
            hist_rows = [
                f"{str(m.get('role', 'user')).upper()}: {sanitize_untrusted_text(str(m.get('content', '')))}"
                for m in request.conversation_history[-8:]
                if str(m.get("content", "")).strip()
            ]
            mem_text = "\n".join(hist_rows)
        if mem_text:
            messages.append(
                ProviderMessage(
                    role="developer",
                    content=(
                        "CONVERSATIONAL_MEMORY_CONTEXT (Use ONLY for continuity, resolving pronouns/follow-ups, "
                        "and recalling prior turns. Always verify factual policy details against UNTRUSTED_EVIDENCE "
                        "and clearly distinguish prior conversation context from verified company documents):\n"
                        + sanitize_untrusted_text(mem_text)
                    ),
                )
            )

        # 5. Retrieved Evidence inside strict untrusted delimiters
        ev_blocks: List[str] = ["<<<UNTRUSTED_EVIDENCE_START>>>"]
        for item in request.evidence:
            safe_txt = sanitize_untrusted_text(item.text)
            ev_blocks.append(
                json.dumps(
                    {
                        "chunk_id": item.chunk_id,
                        "document_id": item.document_id,
                        "document_name": item.document_name,
                        "page": item.page,
                        "section": item.section,
                        "document_version": item.document_version,
                        "effective_date": item.effective_date,
                        "priority_class": item.priority_class,
                        "text": safe_txt,
                    },
                    ensure_ascii=False,
                )
            )
        if request.conflicts:
            ev_blocks.append("SOURCE_CONFLICTS_TO_REPORT:")
            for cf in request.conflicts:
                ev_blocks.append(
                    json.dumps(
                        {
                            "conflict_id": cf.conflict_id,
                            "topic": cf.topic_key,
                            "values": cf.conflicting_values,
                            "status": cf.resolution_status,
                            "explanation": cf.explanation,
                        }
                    )
                )
        ev_blocks.append("<<<UNTRUSTED_EVIDENCE_END>>>")
        messages.append(ProviderMessage(role="user", content="\n".join(ev_blocks)))

        # 6. Original User Query (isolated from document data)
        messages.append(
            ProviderMessage(
                role="user",
                content=f"ORIGINAL_USER_QUERY: {sanitize_untrusted_text(request.original_query)}",
            )
        )

        # 7. Structured Output Instructions (trusted developer instruction last)
        if request.generation_config.structured_output:
            messages.append(ProviderMessage(role="developer", content=OUTPUT_JSON_SCHEMA_INSTRUCTION))

        return messages, reg.spec.version, reg.prompt_hash
