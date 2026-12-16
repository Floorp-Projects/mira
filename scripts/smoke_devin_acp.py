"""Opt-in authenticated smoke test. Sends only a synthetic diff, never posts."""

import asyncio
import os

from mira.config import LLMConfig
from mira.core.passes import agentic_review_loop
from mira.llm import create_llm
from mira.llm.response_parser import parse_llm_response


async def main() -> None:
    llm = create_llm(
        LLMConfig(
            provider="devin-acp",
            model=os.getenv("MIRA_MODEL", "devin-default"),
            devin_socket=os.getenv("MIRA_DEVIN_SOCKET"),
            devin_command=os.getenv("MIRA_DEVIN_COMMAND", "devin"),
        )
    )
    result = await agentic_review_loop(
        llm,
        [
            {
                "role": "system",
                "content": "Review the diff for correctness. Include a nonempty summary.",
            },
            {
                "role": "user",
                "content": "diff --git a/demo.py b/demo.py\n--- a/demo.py\n+++ b/demo.py\n@@ -1 +1 @@\n-x = 1\n+x = 1 / 0",
            },
        ],
        object(),
    )
    if result.error or not parse_llm_response(result.raw_arguments).summary:
        raise SystemExit("ACP review failed")
    print("ACP review passed")


if __name__ == "__main__":
    asyncio.run(main())
