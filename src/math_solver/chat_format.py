from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from math_solver.prompts import ASSISTANT_ROLE, SYSTEM_ROLE, USER_ROLE, ChatMessage

END_OF_TURN_TOKEN = "<end_of_turn>"
PROMPT_TOKENIZE_KWARGS: Mapping[str, Any] = {"add_special_tokens": False}
INPUT_IDS_KEY = "input_ids"


class ChatTokenizer(Protocol):
    pad_token_id: int | None

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...

    def __call__(self, text: Any, **kwargs: Any) -> Any: ...

    def convert_tokens_to_ids(self, token: str) -> Any: ...

    def decode(self, token_ids: Sequence[int], **kwargs: Any) -> str: ...


def render_generation_prompt(tokenizer: ChatTokenizer, messages: Sequence[ChatMessage]) -> str:
    return tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)


def render_conversation(tokenizer: ChatTokenizer, messages: Sequence[ChatMessage]) -> str:
    return tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=False)


def encode_text(tokenizer: ChatTokenizer, text: str) -> list[int]:
    return list(tokenizer(text, **PROMPT_TOKENIZE_KWARGS)[INPUT_IDS_KEY])


class MockChatTokenizer:
    BOS = "<bos>"
    PAD = "<pad>"
    START_OF_TURN = "<start_of_turn>"
    SPECIAL_TOKENS: tuple[str, ...] = (PAD, BOS, START_OF_TURN, END_OF_TURN_TOKEN)
    CHARACTER_OFFSET = 100
    MODEL_ROLE = "model"
    _SPECIAL_PATTERN = re.compile("|".join(re.escape(token) for token in SPECIAL_TOKENS))

    def __init__(self) -> None:
        self._special_ids = {token: index for index, token in enumerate(self.SPECIAL_TOKENS)}
        self.pad_token_id: int | None = self._special_ids[self.PAD]
        self.eos_token_id = self._special_ids[END_OF_TURN_TOKEN]

    def apply_chat_template(
        self,
        conversation: Sequence[ChatMessage],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        if tokenize:
            raise ValueError("MockChatTokenizer only renders text")
        turns = list(conversation)
        system = ""
        if turns and turns[0]["role"] == SYSTEM_ROLE:
            system = turns.pop(0)["content"].strip() + "\n\n"
        parts = [self.BOS]
        for index, turn in enumerate(turns):
            role = self.MODEL_ROLE if turn["role"] == ASSISTANT_ROLE else USER_ROLE
            prefix = system if index == 0 else ""
            parts.append(f"{self.START_OF_TURN}{role}\n{prefix}{turn['content'].strip()}{END_OF_TURN_TOKEN}\n")
        if add_generation_prompt:
            parts.append(f"{self.START_OF_TURN}{self.MODEL_ROLE}\n")
        return "".join(parts)

    def __call__(self, text: str, *, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = [self._special_ids[self.BOS]] if add_special_tokens else []
        position = 0
        for match in self._SPECIAL_PATTERN.finditer(text):
            ids.extend(self._characters(text[position : match.start()]))
            ids.append(self._special_ids[match.group(0)])
            position = match.end()
        ids.extend(self._characters(text[position:]))
        return {INPUT_IDS_KEY: ids}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._special_ids[token]

    def decode(self, token_ids: Sequence[int], **_: Any) -> str:
        names = {index: token for token, index in self._special_ids.items()}
        return "".join(names[token] if token in names else chr(token - self.CHARACTER_OFFSET) for token in token_ids)

    def _characters(self, text: str) -> list[int]:
        return [ord(character) + self.CHARACTER_OFFSET for character in text]
