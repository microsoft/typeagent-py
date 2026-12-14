# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Chat version of query.py: ask questions about demo.db in a loop.
"""

import asyncio

from dotenv import load_dotenv

from typeagent import create_conversation
from typeagent.transcripts.transcript import TranscriptMessage

load_dotenv()


async def main() -> None:
    conversation = await create_conversation("demo.db", TranscriptMessage)
    message_count = await conversation.messages.size()
    if message_count == 0:
        print("demo.db has no messages. Run ingest.py from this folder first.")
        return

    print(f"The context contains {message_count} messages. Type 'quit' to stop.")

    while True:
        try:
            question = input("\nAsk: ").strip()
        except EOFError:
            break
        if not question:
            continue
        if question.lower() in ("quit", "exit"):
            break
        answer = await conversation.query(question)
        print("TypeAgent:", answer)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print()
