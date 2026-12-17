import json
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
	azure_openai_endpoint: str = Field(
		validation_alias=AliasChoices("AZURE_OPENAI_ENDPOINT", "AZURE_OAI_ENDPOINT")
	)
	azure_openai_api_key: str = Field(
		validation_alias=AliasChoices("AZURE_OAI_KEY")
	)
	azure_openai_api_version: str = "2024-10-21"
	azure_openai_deployment: str = Field(
		default="gpt-5-mini",
		validation_alias=AliasChoices("AZURE_OAI_DEPLOYMENT"),
	)
	session_file: str = "session.json"

	model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


class FinalResponse(BaseModel):
	answer: str
	tools_used: list[str] = Field(default_factory=list)


def load_history(path: str) -> list[dict[str, Any]]:
	file_path = Path(path)
	if not file_path.exists():
		return []
	try:
		history = json.loads(file_path.read_text(encoding="utf-8"))
		return history if isinstance(history, list) else []
	except (OSError, json.JSONDecodeError):
		return []


def save_history(path: str, history: list[dict[str, Any]]) -> None:
	Path(path).write_text(json.dumps(history, indent=2, ensure_ascii=True), encoding="utf-8")


def parse_final_response(content: str, tools_used: list[str]) -> FinalResponse:
	try:
		response = FinalResponse.model_validate_json(content)
		if not response.tools_used:
			response.tools_used = tools_used
		return response
	except Exception:
		return FinalResponse(answer=content.strip(), tools_used=tools_used)