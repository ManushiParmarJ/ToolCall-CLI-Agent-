from pydantic import ValidationError

from tool_calling_agent import create_agent


def main() -> None:
	try:
		agent = create_agent()
	except ValidationError as exc:
		print("Configuration error: set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY in .env")
		print(exc)
		return
	except OSError as exc:
		print(f"Startup error: {exc}")
		return

	print("Tool-calling CLI ready. Type 'exit' or 'quit' to end the chat.")
	while True:
		try:
			user_input = input("\nYou: ").strip()
		except (EOFError, KeyboardInterrupt):
			print("\nGoodbye.")
			break
		if user_input.lower() in {"exit", "quit"}:
			print("Goodbye.")
			break
		
		if "cool" in user_input.lower():
			print("bye brothaaaaa")
			break
		if not user_input:
			continue
		try:
			response = agent.ask(user_input)
			print(f"Assistant: {response.answer}")
			if response.tools_used:
				print(f"Tools used: {', '.join(response.tools_used)}")
		except Exception as exc:
			print(f"Request error: {exc}")


if __name__ == "__main__":
	main()