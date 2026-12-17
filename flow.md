# Tool Calling CLI Project Flow

## 1. Project Purpose

This project is a command-line conversational assistant that uses Azure OpenAI with the `gpt-5-mini` deployment. The model can choose from four application tools, receive their results, and produce a structured response for the user.

The conversation continues until the user enters `exit`, `quit`, presses `Ctrl+C`, or sends an EOF signal.

## 2. End-to-End Flow

```mermaid
flowchart TD
    A[Start main.py] --> B[Load Settings from .env]
    B --> C[Create AzureOpenAI client]
    C --> D[Load session.json history]
    D --> E[Read system_prompt]
    E --> F[Display CLI prompt]
    F --> G[Read user input]
    G --> H{Exit command?}
    H -- Yes --> I[End chat]
    H -- No --> J[Add user message to conversation]
    J --> K[Send messages and four tool schemas to Azure OpenAI]
    K --> L{Model requests tool?}
    L -- No --> M[Request structured final response]
    L -- Yes --> N[Parse tool name and JSON arguments]
    N --> O[Validate arguments with Pydantic]
    O --> P[Execute selected tool]
    P --> Q[Create ToolResult]
    Q --> R[Send tool result back to model]
    R --> K
    M --> S[Validate or parse final response]
    S --> T[Display answer and tools used]
    T --> U[Save user and assistant messages]
    U --> F
```

## 3. File Responsibilities

### `main.py`

CLI entry point and user interaction layer.

- `main()`
  - Creates the agent through `create_agent()`.
  - Handles startup configuration errors.
  - Displays the CLI welcome message.
  - Reads input continuously with `input()`.
  - Recognizes `exit` and `quit`.
  - Sends normal messages to `agent.ask()`.
  - Displays the assistant answer and tools used.
  - Catches request, keyboard interrupt, and EOF errors.

### `tool_calling_agent.py`

Azure OpenAI orchestration layer.

- `ToolCallingAgent.__init__(settings)`
  - Stores application settings.
  - Creates the `AzureOpenAI` client.
  - Loads saved history.
  - Reads the system instructions from `system_prompt`.
  - Builds the initial conversation message list.

- `_conversation_messages()`
  - Converts saved user and assistant history entries into messages that can be sent to the model.
  - Excludes malformed or unsupported history roles.

- `_request(response_format=None)`
  - Sends the current conversation to Azure OpenAI.
  - Includes the four tool schemas from `tool_definitions()`.
  - Uses `tool_choice="auto"`, allowing the model to decide whether a tool is needed.
  - Optionally includes the structured final response format.

- `_final_response_format()`
  - Builds the strict JSON schema for the final response.
  - Requires `answer` and `tools_used`.
  - Sets `additionalProperties` to `false` for Azure strict schema compatibility.

- `ask(user_input)`
  - Adds the user message to the active conversation.
  - Requests a model response.
  - Detects model-generated tool calls.
  - Executes every requested tool through `execute_tool()`.
  - Adds each tool result to the conversation.
  - Repeats the model request until no more tool calls are requested.
  - Limits a single turn to eight tool-call rounds.
  - Requests the final structured response.
  - Saves the user and assistant messages to `session.json`.
  - Returns a `FinalResponse` object.

- `create_agent()`
  - Loads `Settings` and creates a ready-to-use `ToolCallingAgent`.

### `tools.py`

Tool schemas, tool implementations, schema generation, and dispatch.

#### Input models

Each input model validates the JSON arguments supplied by the model.

- `CalculatorInput`
  - Requires an arithmetic `expression` between 1 and 200 characters.
- `WeatherInput`
  - Requires a `city` between 1 and 100 characters.
- `SearchKnowledgeInput`
  - Requires a `query` between 1 and 300 characters.
- `CurrentTimeInput`
  - Requires an IANA `timezone` name between 1 and 80 characters.

#### Result model

- `ToolResult`
  - `ok`: indicates whether the tool succeeded.
  - `result`: successful tool output.
  - `error`: user-safe error information when execution fails.

#### Calculator implementation

- `_evaluate(node)`
  - Recursively evaluates safe numeric AST nodes.
  - Supports addition, subtraction, multiplication, division, floor division, modulo, powers, and unary signs.
  - Rejects function calls, names, attributes, strings, and unsupported syntax.
  - Limits very large exponents.

- `calculator(arguments)`
  - Validates arguments with `CalculatorInput`.
  - Parses the expression with Python's AST parser.
  - Executes only the approved arithmetic operators.
  - Returns a `ToolResult`.

#### Weather implementation

- `get_weather(arguments)`
  - Validates the city name with `WeatherInput`.
  - Calls the `wttr.in` JSON endpoint over HTTPS.
  - Extracts temperature, feels-like temperature, condition, humidity, and wind speed.
  - Converts network, timeout, JSON, and response-shape failures into `ToolResult` errors.

#### Knowledge search implementation

- `search_knowledge(arguments)`
  - Validates the search query.
  - Searches the in-memory `KNOWLEDGE` dictionary by topic and content words.
  - Returns up to five matching entries.

#### Current time implementation

- `get_current_time(arguments)`
  - Validates the timezone name.
  - Uses Python `zoneinfo` to resolve the IANA timezone.
  - Returns the current time as an ISO 8601 string.
  - Returns an error for unknown timezone names.

#### Tool registration and dispatch

- `TOOL_FUNCTIONS`
  - Maps model tool names to Python functions.

- `tool_definitions()`
  - Creates the four OpenAI function tool definitions.
  - Converts Pydantic models into JSON schemas.
  - Adds `additionalProperties: false` and required fields for Azure strict mode.

- `execute_tool(name, arguments)`
  - Looks up the requested tool.
  - Parses the model's JSON argument string.
  - Rejects unknown tools and non-object arguments.
  - Calls the selected implementation.

### `utils.py`

Configuration, history, and response helpers.

- `Settings`
  - Loads environment variables from `.env` using Pydantic Settings.
  - Supports the existing `AZURE_OAI_ENDPOINT`, `AZURE_OAI_KEY`, and `AZURE_OAI_DEPLOYMENT` names.
  - Also supports `AZURE_OPENAI_ENDPOINT` for the endpoint.
  - Stores the API version, deployment name, and history file path.

- `FinalResponse`
  - Defines the final response structure:
    - `answer`: response text shown to the user.
    - `tools_used`: tools used during the turn.

- `load_history(path)`
  - Reads `session.json` if it exists.
  - Returns an empty list for missing, invalid, or incorrectly shaped history.

- `save_history(path, history)`
  - Serializes conversation history as readable JSON.

- `parse_final_response(content, tools_used)`
  - Validates model output as `FinalResponse` JSON.
  - Falls back to plain text when the model returns non-JSON content.
  - Fills in the tool list when it is missing.

### `system_prompt`

Provides the model's general instructions. It lists the available tools and tells the model to analyze user requests, choose tools, wait for results, and respond clearly.

### `session.json`

Persistent conversation history. Each saved entry has a role such as `user` or `assistant` and the corresponding message content. The history is loaded when the CLI starts and updated after each successful turn.

### `requirements.txt`

Python dependencies required by the project:

- `openai`: Azure OpenAI client and Chat Completions API.
- `python-dotenv`: environment-file support used by the settings stack.
- `pydantic`: typed input and output validation.
- `pydantic-settings`: loading and validating `.env` configuration.
- `tzdata`: IANA timezone data, especially useful on Windows.

## 4. Tool Calling Sequence

For a request such as `What is 25 * 4?`:

1. The CLI reads the message.
2. `ToolCallingAgent.ask()` adds it to `messages`.
3. Azure OpenAI receives the conversation and all four tool schemas.
4. The model returns a tool call such as:

```json
{
  "name": "calculator",
  "arguments": {
    "expression": "25 * 4"
  }
}
```

5. `execute_tool()` parses the arguments and calls `calculator()`.
6. Pydantic validates the expression input.
7. The calculator returns a `ToolResult` containing `100`.
8. The result is sent back to Azure OpenAI as a `tool` message.
9. The model generates the final structured response.
10. The CLI displays the answer and saves the turn.

## 5. Error Handling

The project handles errors at several levels:

- Invalid or missing `.env` values are reported during startup.
- Invalid tool arguments are rejected by Pydantic.
- Unknown tool names return an error result instead of crashing tool dispatch.
- Invalid JSON tool arguments return an error result.
- Calculator syntax and unsupported operations return an error result.
- Weather network and API failures return an error result.
- Unknown timezones return an error result.
- A maximum of eight tool-call rounds prevents an infinite model/tool loop.
- CLI input handles `EOFError` and `KeyboardInterrupt`.
- Request exceptions are displayed and the CLI remains available for another message.

## 6. Configuration

Create or update `.env` in the project directory:

```env
AZURE_OAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OAI_KEY=your-api-key
- `Tool registry and dispatch`
```
- `ToolSpec`
The API key should remain local and should not be committed to source control.
-   - Stores one tool's name, description, Pydantic input model, and Python handler.
## 7. Running the Project
-   - Keeps all metadata needed for both Azure schema generation and local execution in one object.
```powershell
- `ToolRegistry`
```
-   - Stores registered `ToolSpec` objects in a name-to-spec dictionary.
-   - `register()` adds a new tool and rejects duplicate names.
-   - `definitions()` dynamically creates Azure OpenAI function definitions for every registered tool.
-   - `execute()` dynamically finds and runs a registered tool by name.
-   - `_strict_schema()` converts a Pydantic model into an Azure-compatible strict JSON schema.
.\venv\Scripts\python.exe main.py
- `TOOL_REGISTRY`

-   - The single source of truth for available tools.
-   - The four current tools are registered once after their implementations:

  ```python
  TOOL_REGISTRY.register(
    "calculator",
    "Perform arithmetic on a numeric expression.",
    CalculatorInput,
    calculator,
  )
  ```

- `tool_definitions()`

-   - Delegates to `TOOL_REGISTRY.definitions()`.

- `execute_tool(name, arguments)`

-   - Delegates to `TOOL_REGISTRY.execute()`.
-   - Parses the model's JSON argument string.
-   - Rejects unknown tools and non-object arguments.
-   - Calls the selected registered handler.

### Adding a New Tool

To add a new tool, define its Pydantic input model and handler, then add one registration entry to `TOOL_REGISTRY`. No changes are needed in `ToolCallingAgent`, `tool_definitions()`, or `execute_tool()`.

```python
class CurrencyInput(BaseModel):
  amount: float = Field(gt=0)


def convert_currency(arguments: dict[str, Any]) -> ToolResult:
  values = CurrencyInput.model_validate(arguments)
  return ToolResult(ok=True, result={"amount": values.amount})


TOOL_REGISTRY.register(
  "convert_currency",
  "Convert an amount between currencies.",
  CurrencyInput,
  convert_currency,
)
```

After registration, the new tool is automatically included in the model request schemas and can be dispatched when the model selects its name.
```

Example interaction:

```text
Tool-calling CLI ready. Type 'exit' or 'quit' to end the chat.

You: What is 12 squared?
Assistant: 12 squared is 144.
Tools used: calculator
```

## 8. Technology Summary

| Technology | Purpose |
|---|---|
| Python | Main programming language and CLI runtime |
| Azure OpenAI | Hosts and runs the `gpt-5-mini` language model |
| OpenAI Python SDK | Sends chat messages, tool schemas, and tool results to Azure OpenAI |
| Pydantic | Validates tool arguments and final response data |
| Pydantic Settings | Loads typed configuration from `.env` |
| Python `ast` | Safely parses calculator expressions without using unrestricted `eval()` |
| Python `urllib` | Calls the weather service without an additional HTTP dependency |
| Python `zoneinfo` | Converts IANA timezone names into localized current times |
| `tzdata` | Supplies timezone data on systems such as Windows |
| JSON | Represents tool arguments, tool results, final responses, and session history |
| Mermaid | Renders the architecture flow diagram inside Markdown viewers |

## 9. Important Runtime Notes

- Weather requires internet access to reach `wttr.in`.
- Azure OpenAI requires a valid endpoint, API key, API version, and deployment name.
- The Azure deployment name is configured as `gpt-5-mini` by default.
- The conversation history is local and stored in `session.json`.
- The model chooses tools, but the Python application validates and executes every tool call.
