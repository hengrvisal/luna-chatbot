#!/usr/bin/env python3
"""Validate and report stats on a JSONL chat dataset."""

import json
import sys
from pathlib import Path


def validate_dataset(filepath: str) -> bool:
    path = Path(filepath)
    if not path.exists():
        print(f"Error: File not found: {filepath}")
        return False

    errors = []
    valid_roles = {"system", "user", "assistant"}
    total_lines = 0
    total_turns = 0
    has_system = 0

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total_lines += 1

            # Parse JSON
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"Line {i}: Invalid JSON — {e}")
                continue

            # Check top-level structure
            if "messages" not in entry:
                errors.append(f"Line {i}: Missing 'messages' key")
                continue

            messages = entry["messages"]
            if not isinstance(messages, list) or len(messages) < 2:
                errors.append(f"Line {i}: 'messages' must be a list with at least 2 entries")
                continue

            # Check each message
            for j, msg in enumerate(messages):
                if not isinstance(msg, dict):
                    errors.append(f"Line {i}, message {j}: Not a dict")
                    continue
                if "role" not in msg or "content" not in msg:
                    errors.append(f"Line {i}, message {j}: Missing 'role' or 'content'")
                    continue
                if msg["role"] not in valid_roles:
                    errors.append(f"Line {i}, message {j}: Invalid role '{msg['role']}'")
                    continue

            # Check conversation flow
            roles = [m.get("role") for m in messages]
            if roles[0] == "system":
                has_system += 1
                roles = roles[1:]

            if not roles:
                errors.append(f"Line {i}: No user/assistant messages after system prompt")
                continue

            if roles[0] != "user":
                errors.append(f"Line {i}: First non-system message should be 'user', got '{roles[0]}'")

            if roles[-1] != "assistant":
                errors.append(f"Line {i}: Last message should be 'assistant', got '{roles[-1]}'")

            total_turns += len([r for r in roles if r == "assistant"])

    # Report
    print(f"\n{'='*50}")
    print(f"Dataset: {filepath}")
    print(f"{'='*50}")
    print(f"Total examples:        {total_lines}")
    print(f"With system prompt:    {has_system}")
    print(f"Total assistant turns: {total_turns}")
    print(f"Errors found:          {len(errors)}")

    if errors:
        print(f"\n{'='*50}")
        print("ERRORS:")
        print(f"{'='*50}")
        for err in errors:
            print(f"  - {err}")
        return False
    else:
        print("\nAll checks passed!")
        return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python prepare_data.py <path_to_dataset.jsonl>")
        sys.exit(1)

    success = validate_dataset(sys.argv[1])
    sys.exit(0 if success else 1)
