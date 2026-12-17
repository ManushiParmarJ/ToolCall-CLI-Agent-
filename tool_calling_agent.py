import json
from pathlib import Path
from typing import Any

from openai import AzureOpenAI, OpenAIError

from tools import execute_tool, tool_definitions
from utils import FinalResponse, Settings, load_history, parse_final_response, save_history


class ToolCallingAgent:
	def __init__(self, settings: Settings):
		self.settings = settings
		# print(self.settings.azure_openai_api_key)
		self.client = AzureOpenAI(
			api_key=settings.azure_openai_api_key,
			azure_endpoint=settings.azure_openai_endpoint,
			api_version=settings.azure_openai_api_version,
		)
		self.history = load_history(settings.session_file)
		self.messages: list[dict[str, Any]] = [
			{"role": "system", "content": Path("system_prompt").read_text(encoding="utf-8")}
		]
		self.messages.extend(self._conversation_messages())

    # sends user-assistant entries to msgs that is sent to LLM
	def _conversation_messages(self) -> list[dict[str, Any]]:
		return [
			{"role": item["role"], "content": item["content"]}
			for item in self.history
			if item.get("role") in {"user", "assistant"}
		]

	def _request(self, response_format: dict[str, Any] | None = None):
		options: dict[str, Any] = {
			"model": self.settings.azure_openai_deployment,
			"messages": self.messages,
			"tools": tool_definitions(),
			"tool_choice": "auto",
		}
		if response_format is not None:
			options["response_format"] = response_format
		return self.client.chat.completions.create(**options)

	def _final_response_format(self) -> dict[str, Any]:
		schema = FinalResponse.model_json_schema()
		schema["additionalProperties"] = False
		schema["required"] = list(schema.get("properties", {}).keys())
		return {
			"type": "json_schema",
			"json_schema": {
				"name": "final_response",
				"strict": True,
				"schema": schema,
			},
		}

	def ask(self, user_input: str) -> FinalResponse:
		# add the user message
		self.messages.append({"role": "user", "content": user_input})
		used_tools: list[str] = []
		for _ in range(8):
			response = self._request()
			message = response.choices[0].message
			# print(message)
			if not message.tool_calls:
				break
			self.messages.append(message.model_dump(exclude_none=True))
			for call in message.tool_calls:
				used_tools.append(call.function.name)
				result = execute_tool(call.function.name, call.function.arguments)
				self.messages.append(
					{
						"role": "tool",
						"tool_call_id": call.id,
						"content": result.model_dump_json(),
					}
				)
		else:
			raise RuntimeError("The model requested too many tool calls for one turn")

		final = self._request(response_format=self._final_response_format())
		content = final.choices[0].message.content or "I could not produce a response."
		parsed = parse_final_response(content, used_tools)
		self.messages.append({"role": "assistant", "content": parsed.answer})
		self.history.extend(
			[
				{"role": "user", "content": user_input},
				{"role": "assistant", "content": parsed.answer},
			]
		)
		save_history(self.settings.session_file, self.history)
		return parsed


def create_agent() -> ToolCallingAgent:
	return ToolCallingAgent(Settings())