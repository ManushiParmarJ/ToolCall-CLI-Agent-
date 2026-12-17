import ast
import json
import operator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, ValidationError


class CalculatorInput(BaseModel):
	expression: str = Field(min_length=1, max_length=200)


class WeatherInput(BaseModel):
	city: str = Field(min_length=1, max_length=100)


class SearchKnowledgeInput(BaseModel):
	query: str = Field(min_length=1, max_length=300)


class CurrentTimeInput(BaseModel):
	timezone: str = Field(min_length=1, max_length=80)


class ToolResult(BaseModel):
	ok: bool                     # indicates that tool succeded
	result: Any = None           #success tool o/p
	error: str | None = None 


ToolHandler = Callable[[dict[str, Any]], ToolResult]


@dataclass(frozen=True)
class ToolSpec:
	name: str
	description: str
	input_model: type[BaseModel]
	handler: ToolHandler


@dataclass
class ToolRegistry:
	_tools: dict[str, ToolSpec] = field(default_factory=dict)

	def register(
		self,
		name: str,
		description: str,
		input_model: type[BaseModel],
		handler: ToolHandler,
	) -> None:
		if name in self._tools:
			raise ValueError(f"Tool '{name}' is already registered")
		self._tools[name] = ToolSpec(name, description, input_model, handler)

	def definitions(self) -> list[dict[str, Any]]:
		return [
			{
				"type": "function",
				"function": {
					"name": spec.name,
					"description": spec.description,
					"parameters": self._strict_schema(spec.input_model),
					"strict": True,
				},
			}
			for spec in self._tools.values()
		]

	def execute(self, name: str, arguments: str) -> ToolResult:
		spec = self._tools.get(name)
		if spec is None:
			return ToolResult(ok=False, error=f"Unknown tool: {name}")
		try:
			parsed_arguments = json.loads(arguments)
			if not isinstance(parsed_arguments, dict):
				raise ValueError("tool arguments must be a JSON object")
			return spec.handler(parsed_arguments)
		except (json.JSONDecodeError, ValueError, TypeError) as exc:
			return ToolResult(ok=False, error=f"Invalid tool arguments: {exc}")

	@staticmethod
	def _strict_schema(model: type[BaseModel]) -> dict[str, Any]:
		schema = model.model_json_schema()
		schema["additionalProperties"] = False
		schema["required"] = list(schema.get("properties", {}).keys())
		return schema


KNOWLEDGE = {
	"python": "Python is a high-level programming language known for readability and a large standard library.",
	"pydantic": "Pydantic validates data using Python type annotations and produces clear validation errors.",
	"azure openai": "Azure OpenAI provides OpenAI models through Azure resources and deployment names.",
	"tool calling": "Tool calling lets a model request a named function with structured arguments; the application executes it and sends the result back.",
}

_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
	ast.Add: operator.add,
	ast.Sub: operator.sub,
	ast.Mult: operator.mul,
	ast.Div: operator.truediv,
	ast.FloorDiv: operator.floordiv,
	ast.Mod: operator.mod,
	ast.Pow: operator.pow,
}


def _evaluate(node: ast.AST) -> float:
	if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
		return node.value
	if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
		value = _evaluate(node.operand)
		return value if isinstance(node.op, ast.UAdd) else -value
	if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
		left = _evaluate(node.left)
		right = _evaluate(node.right)
		if isinstance(node.op, ast.Pow) and abs(right) > 100:
			raise ValueError("exponent is too large")
		return _OPERATORS[type(node.op)](left, right)
	raise ValueError("only numeric expressions and arithmetic operators are supported")


def calculator(arguments: dict[str, Any]) -> ToolResult:
	try:
		values = CalculatorInput.model_validate(arguments)
		tree = ast.parse(values.expression, mode="eval")
		result = _evaluate(tree.body)
		return ToolResult(ok=True, result=result)
	except (SyntaxError, ValueError, TypeError, ZeroDivisionError, ValidationError) as exc:
		return ToolResult(ok=False, error=f"Calculator error: {exc}")


def get_weather(arguments: dict[str, Any]) -> ToolResult:
	try:
		values = WeatherInput.model_validate(arguments)
		request = Request(
			f"https://wttr.in/{quote(values.city)}?format=j1",
			headers={"User-Agent": "cli-tool-calling-agent/1.0"},
		)
		with urlopen(request, timeout=10) as response:
			payload = json.load(response)
		current = payload["current_condition"][0]
		return ToolResult(
			ok=True,
			result={
				"city": values.city,
				"temperature_c": current.get("temp_C"),
				"feels_like_c": current.get("FeelsLikeC"),
				"condition": current.get("weatherDesc", [{}])[0].get("value"),
				"humidity_percent": current.get("humidity"),
				"wind_kph": current.get("windspeedKmph"),
			},
		)
	except (ValidationError, KeyError, IndexError, HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
		return ToolResult(ok=False, error=f"Weather error: {exc}")


def search_knowledge(arguments: dict[str, Any]) -> ToolResult:
	try:
		values = SearchKnowledgeInput.model_validate(arguments)
		query = values.query.lower()
		matches = [
			{"topic": topic, "content": content}
			for topic, content in KNOWLEDGE.items()
			if query in topic or any(word in content.lower() for word in query.split())
		]
		return ToolResult(ok=True, result=matches[:5])
	except ValidationError as exc:
		return ToolResult(ok=False, error=f"Knowledge search error: {exc}")


def get_current_time(arguments: dict[str, Any]) -> ToolResult:
	try:
		values = CurrentTimeInput.model_validate(arguments)
		zone = ZoneInfo(values.timezone)
		now = datetime.now(zone)
		return ToolResult(ok=True, result={"timezone": values.timezone, "iso_time": now.isoformat()})
	except (ValidationError, ZoneInfoNotFoundError) as exc:
		return ToolResult(ok=False, error=f"Time error: unknown timezone {exc}")


TOOL_REGISTRY = ToolRegistry()
TOOL_REGISTRY.register("calculator", "Perform arithmetic on a numeric expression.", CalculatorInput, calculator)
TOOL_REGISTRY.register("get_weather", "Get current weather for a city.", WeatherInput, get_weather)
TOOL_REGISTRY.register("search_knowledge", "Search the local knowledge base.", SearchKnowledgeInput, search_knowledge)
TOOL_REGISTRY.register("get_current_time", "Get the current time in an IANA timezone.", CurrentTimeInput, get_current_time)


def tool_definitions() -> list[dict[str, Any]]:
	return TOOL_REGISTRY.definitions()


def execute_tool(name: str, arguments: str) -> ToolResult:
	return TOOL_REGISTRY.execute(name, arguments)

