import json
from typing import Any, Optional

from openai import AzureOpenAI


class Claude:
    def __init__(
        self,
        model: str,
        api_key: str,
        azure_endpoint: str,
        api_version: str,
    ):
        self.client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
        )
        self.model = model

    def add_user_message(self, messages: list, message):
        user_message = {
            "role": "user",
            "content": message,
        }
        messages.append(user_message)

    def add_assistant_message(self, messages: list, message):
        assistant_message = (
            message.get("assistant_message", message)
            if isinstance(message, dict)
            else message
        )
        messages.append(assistant_message)

    def text_from_message(self, message: dict[str, Any]) -> str:
        return message.get("text", "")

    def _map_tools(self, tools: Optional[list[dict[str, Any]]]) -> list[dict[str, Any]]:
        if not tools:
            return []

        mapped_tools: list[dict[str, Any]] = []
        for tool in tools:
            mapped_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get(
                            "input_schema",
                            {"type": "object", "properties": {}},
                        ),
                    },
                }
            )

        return mapped_tools

    def chat(
        self,
        messages,
        system=None,
        temperature=1.0,
        stop_sequences=[],
        tools=None,
        thinking=False,
        thinking_budget=1024,
    ) -> dict[str, Any]:
        chat_messages = list(messages)
        if system:
            chat_messages = [{"role": "system", "content": system}] + chat_messages

        params = {
            "model": self.model,
            "max_tokens": 2000,
            "messages": chat_messages,
            "temperature": temperature,
            "stop": stop_sequences,
        }

        if tools:
            params["tools"] = self._map_tools(tools)

        completion = self.client.chat.completions.create(**params)
        choice = completion.choices[0]
        message = choice.message

        tool_calls: list[dict[str, Any]] = []
        if message.tool_calls:
            for call in message.tool_calls:
                tool_calls.append(
                    {
                        "id": call.id,
                        "name": call.function.name,
                        "arguments": json.loads(call.function.arguments or "{}"),
                        "arguments_json": call.function.arguments or "{}",
                    }
                )

        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": message.content or "",
        }

        if message.tool_calls:
            assistant_message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments or "{}",
                    },
                }
                for call in message.tool_calls
            ]

        return {
            "stop_reason": "tool_use" if tool_calls else "end_turn",
            "text": message.content or "",
            "tool_calls": tool_calls,
            "assistant_message": assistant_message,
        }
