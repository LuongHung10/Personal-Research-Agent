from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agent.llm import get_llm
from src.agent.nodes import _format_evidence, _parse_json, _text

logger = logging.getLogger(__name__)

JUDGE_EVIDENCE_CHARS = 1500

JUDGE_SYSTEM = """You grade a research answer against the numbered evidence it was written from.

1. Split the answer into its distinct factual claims (ignore headings, transitions and statements that the evidence is missing).
2. For each claim, decide whether the evidence supports it. A claim is supported only if the evidence states it or clearly implies it. Plausible-but-absent facts are NOT supported.
3. Decide whether the answer actually addresses the question.

Reply with JSON only:
{"claims": [{"claim": "short claim text", "supported": true|false, "evidence_ids": [1]}], "answers_question": true|false}"""


async def judge_faithfulness(
    question: str,
    answer: str,
    evidence: list[dict[str, Any]],
    model: str | None = None,
) -> dict[str, Any]:
    """Return {"faithfulness", "n_claims", "unsupported", "answers_question", "error"?}.

    `faithfulness` is None when the answer contains no checkable claims.
    """
    user = (
        f"Question: {question}\n\nEvidence:\n{_format_evidence(evidence, JUDGE_EVIDENCE_CHARS)}"
        f"\n\nAnswer:\n{answer}"
    )
    try:
        resp = await get_llm(max_tokens=2000, model=model).ainvoke(
            [SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=user)]
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Judge call failed: %s", exc)
        return {"faithfulness": None, "n_claims": 0, "unsupported": [], "answers_question": None,
                "error": str(exc)}

    data = _parse_json(_text(resp), None)
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        return {"faithfulness": None, "n_claims": 0, "unsupported": [], "answers_question": None,
                "error": "judge returned unparseable output"}

    claims = [c for c in data["claims"] if isinstance(c, dict)]
    unsupported = [str(c.get("claim", ""))[:200] for c in claims if not c.get("supported", False)]
    return {
        "faithfulness": round(1 - len(unsupported) / len(claims), 4) if claims else None,
        "n_claims": len(claims),
        "unsupported": unsupported,
        "answers_question": data.get("answers_question"),
    }