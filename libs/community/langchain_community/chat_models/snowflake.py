import json
import logging
from collections.abc import AsyncIterator, Callable, Generator, Iterator, Sequence
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Sequence,
    Type,
    Union,
)

import httpx
from httpx_sse import aconnect_sse, connect_sse
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    ToolCallChunk,
    ToolMessage,
)
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils import (
    convert_to_secret_str,
    get_from_dict_or_env,
    get_pydantic_field_names,
)
from langchain_core.utils.function_calling import convert_to_openai_tool  # type: ignore
from langchain_core.utils.utils import _build_model_kwargs
from pydantic import Field, SecretStr, model_validator

logger = logging.getLogger(__name__)

SUPPORTED_ROLES: List[str] = [
    "system",
    "user",
    "assistant",
]


class ChatSnowflakeCortexError(Exception):
    """Error with Snowpark client."""


def _convert_message_to_dict(message: BaseMessage) -> dict:
    """Convert a LangChain message to a dictionary.

    Args:
        message: The LangChain message.

    Returns:
        The dictionary.
    """
    message_dict: Dict[str, Any] = {
        "content": message.content,
    }

    # Populate role and additional message data
    if isinstance(message, ChatMessage) and message.role in SUPPORTED_ROLES:
        message_dict["role"] = message.role
    elif isinstance(message, SystemMessage):
        message_dict["role"] = "system"
    elif isinstance(message, HumanMessage):
        message_dict["role"] = "user"
    elif isinstance(message, AIMessage):
        message_dict["role"] = "assistant"
    else:
        raise TypeError(f"Got unknown type {message}")
    return message_dict


def _truncate_at_stop_tokens(
    text: str,
    stop: Optional[List[str]],
) -> str:
    """Truncates text at the earliest stop token found."""
    if stop is None:
        return text

    for stop_token in stop:
        stop_token_idx = text.find(stop_token)
        if stop_token_idx != -1:
            text = text[:stop_token_idx]
    return text


class ChatSnowflakeCortex(BaseChatModel):
    """Snowflake Cortex based Chat model

    To use the chat model, you must have the ``snowflake-snowpark-python`` Python
    package installed and either:

        1. environment variables set with your snowflake credentials or
        2. directly passed in as kwargs to the ChatSnowflakeCortex constructor.

    Example:
        .. code-block:: python

            from langchain_community.chat_models import ChatSnowflakeCortex
            chat = ChatSnowflakeCortex()
    """

    # test_tools: Dict[str, Any] = Field(default_factory=dict)
    test_tools: Dict[str, Union[Dict[str, Any], Type, Callable, BaseTool]] = Field(
        default_factory=dict
    )

    session: Any = None
    """Snowpark session object."""

    model: str = "mistral-large"
    """Snowflake cortex hosted LLM model name, defaulted to `mistral-large`.
        Refer to docs for more options. Also note, not all models support
        agentic workflows."""

    cortex_function: str = "complete"
    """Cortex function to use, defaulted to `complete`.
        Refer to docs for more options."""

    temperature: float = 0
    """Model temperature. Value should be >= 0 and <= 1.0"""

    max_tokens: Optional[int] = None
    """The maximum number of output tokens in the response."""

    top_p: Optional[float] = 0
    """top_p adjusts the number of choices for each predicted tokens based on
        cumulative probabilities. Value should be ranging between 0.0 and 1.0.
    """

    snowflake_username: Optional[str] = Field(default=None, alias="username")
    """Automatically inferred from env var `SNOWFLAKE_USERNAME` if not provided."""
    snowflake_password: Optional[SecretStr] = Field(default=None, alias="password")
    """Automatically inferred from env var `SNOWFLAKE_PASSWORD` if not provided."""
    snowflake_account: Optional[str] = Field(default=None, alias="account")
    """Automatically inferred from env var `SNOWFLAKE_ACCOUNT` if not provided."""
    snowflake_database: Optional[str] = Field(default=None, alias="database")
    """Automatically inferred from env var `SNOWFLAKE_DATABASE` if not provided."""
    snowflake_schema: Optional[str] = Field(default=None, alias="schema")
    """Automatically inferred from env var `SNOWFLAKE_SCHEMA` if not provided."""
    snowflake_warehouse: Optional[str] = Field(default=None, alias="warehouse")
    """Automatically inferred from env var `SNOWFLAKE_WAREHOUSE` if not provided."""
    snowflake_role: Optional[str] = Field(default=None, alias="role")
    """Automatically inferred from env var `SNOWFLAKE_ROLE` if not provided."""

    def bind_tools(
        self,
        tools: Sequence[Union[Dict[str, Any], Type, Callable, BaseTool]],
        *,
        tool_choice: Optional[
            Union[dict, str, Literal["auto", "any", "none"], bool]
        ] = "auto",
        **kwargs: Any,
    ) -> "ChatSnowflakeCortex":
        """Bind tool-like objects to this chat model, ensuring they conform to
        expected formats."""

        formatted_tools = [convert_to_openai_tool(tool) for tool in tools]
        # self.test_tools.update(formatted_tools)
        formatted_tools_dict = {
            tool["name"]: tool for tool in formatted_tools if "name" in tool
        }
        self.test_tools.update(formatted_tools_dict)

        return self

    @model_validator(mode="before")
    @classmethod
    def build_extra(cls, values: Dict[str, Any]) -> Any:
        """Build extra kwargs from additional params that were passed in."""
        all_required_field_names = get_pydantic_field_names(cls)
        values = _build_model_kwargs(values, all_required_field_names)
        return values

    @model_validator(mode="before")
    def validate_environment(cls, values: Dict) -> Dict:
        try:
            from snowflake.snowpark import Session
        except ImportError:
            raise ImportError(
                """`snowflake-snowpark-python` package not found, please install:
                `pip install snowflake-snowpark-python`
                """
            )

        values["snowflake_username"] = get_from_dict_or_env(
            values, "snowflake_username", "SNOWFLAKE_USERNAME"
        )
        values["snowflake_password"] = convert_to_secret_str(
            get_from_dict_or_env(values, "snowflake_password", "SNOWFLAKE_PASSWORD")
        )
        values["snowflake_account"] = get_from_dict_or_env(
            values, "snowflake_account", "SNOWFLAKE_ACCOUNT"
        )
        values["snowflake_database"] = get_from_dict_or_env(
            values, "snowflake_database", "SNOWFLAKE_DATABASE"
        )
        values["snowflake_schema"] = get_from_dict_or_env(
            values, "snowflake_schema", "SNOWFLAKE_SCHEMA"
        )
        values["snowflake_warehouse"] = get_from_dict_or_env(
            values, "snowflake_warehouse", "SNOWFLAKE_WAREHOUSE"
        )
        values["snowflake_role"] = get_from_dict_or_env(
            values, "snowflake_role", "SNOWFLAKE_ROLE"
        )

        connection_params = {
            "account": values["snowflake_account"],
            "user": values["snowflake_username"],
            "password": values["snowflake_password"].get_secret_value(),
            "database": values["snowflake_database"],
            "schema": values["snowflake_schema"],
            "warehouse": values["snowflake_warehouse"],
            "role": values["snowflake_role"],
            "client_session_keep_alive": "True",
        }

        try:
            values["session"] = Session.builder.configs(connection_params).create()
        except Exception as e:
            raise ChatSnowflakeCortexError(f"Failed to create session: {e}")

        return values

    def __del__(self) -> None:
        if getattr(self, "session", None) is not None:
            self.session.close()

    @property
    def _llm_type(self) -> str:
        """Get the type of language model used by this chat model."""
        return f"snowflake-cortex-{self.model}"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        message_dicts = [_convert_message_to_dict(m) for m in messages]

        # Check for tool invocation in the messages and prepare for tool use
        tool_output = None
        for message in messages:
            if (
                isinstance(message.content, dict)
                and isinstance(message, SystemMessage)
                and "invoke_tool" in message.content
            ):
                tool_info = json.loads(message.content.get("invoke_tool"))
                tool_name = tool_info.get("tool_name")
                if tool_name in self.test_tools:
                    tool_args = tool_info.get("args", {})
                    tool_output = self.test_tools[tool_name](**tool_args)
                    break

        # Prepare messages for SQL query
        if tool_output:
            message_dicts.append(
                {"tool_output": str(tool_output)}
            )  # Ensure tool_output is a string

        # JSON dump the message_dicts and options without additional escaping
        message_json = json.dumps(message_dicts)
        options = {
            "temperature": self.temperature,
            "top_p": self.top_p if self.top_p is not None else 1.0,
            "max_tokens": self.max_tokens if self.max_tokens is not None else 2048,
        }
        options_json = json.dumps(options)  # JSON string of options

        # Form the SQL statement using JSON literals
        sql_stmt = f"""
            select snowflake.cortex.{self.cortex_function}(
                '{self.model}',
                parse_json('{message_json}'),
                parse_json('{options_json}')
            ) as llm_response;
        """

        try:
            # Use the Snowflake Cortex Complete function
            self.session.sql(
                f"USE WAREHOUSE {self.session.get_current_warehouse()};"
            ).collect()
            l_rows = self.session.sql(sql_stmt).collect()
        except Exception as e:
            raise ChatSnowflakeCortexError(
                f"Error while making request to Snowflake Cortex: {e}"
            )

        response = json.loads(l_rows[0]["LLM_RESPONSE"])
        ai_message_content = response["choices"][0]["messages"]

        content = _truncate_at_stop_tokens(ai_message_content, stop)
        message = AIMessage(
            content=content,
            response_metadata=response["usage"],
        )
        generation = ChatGeneration(message=message)
        return ChatResult(generations=[generation])

    def _stream_content(
        self, content: str, stop: Optional[List[str]]
    ) -> Iterator[ChatGenerationChunk]:
        """
        Stream the output of the model in chunks to return ChatGenerationChunk.
        """
        chunk_size = 50  # Define a reasonable chunk size for streaming
        truncated_content = _truncate_at_stop_tokens(content, stop)

        for i in range(0, len(truncated_content), chunk_size):
            chunk_content = truncated_content[i : i + chunk_size]

            # Create and yield a ChatGenerationChunk with partial content
            yield ChatGenerationChunk(message=AIMessageChunk(content=chunk_content))

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Stream the output of the model in chunks to return ChatGenerationChunk."""
        message_dicts = [_convert_message_to_dict(m) for m in messages]

        # Check for and potentially use a tool before streaming
        for message in messages:
            if (
                isinstance(message, str)
                and isinstance(message, SystemMessage)
                and "invoke_tool" in message.content
            ):
                tool_info = json.loads(message.content)
                tool_list = tool_info.get("invoke_tools", [])
                for tool in tool_list:
                    tool_name = tool.get("tool_name")
                    tool_args = tool.get("args", {})

                if tool_name in self.test_tools:
                    tool_args = tool_info.get("args", {})
                    tool_result = self.test_tools[tool_name](**tool_args)
                    additional_context = {"tool_output": tool_result}
                    message_dicts.append(
                        additional_context
                    )  # Append tool result to message dicts

        # JSON dump the message_dicts and options without additional escaping
        message_json = json.dumps(message_dicts)
        options = {
            "temperature": self.temperature,
            "top_p": self.top_p if self.top_p is not None else 1.0,
            "max_tokens": self.max_tokens if self.max_tokens is not None else 2048,
            # "stream": True,
        }
        options_json = json.dumps(options)  # JSON string of options

        # Form the SQL statement using JSON literals
        sql_stmt = f"""
            select snowflake.cortex.{self.cortex_function}(
                '{self.model}',
                parse_json('{message_json}'),
                parse_json('{options_json}')
            ) as llm_stream_response;
        """

        try:
            # Use the Snowflake Cortex Complete function
            self.session.sql(
                f"USE WAREHOUSE {self.session.get_current_warehouse()};"
            ).collect()
            result = self.session.sql(sql_stmt).collect()

            # Iterate over the generator to yield streaming responses
            for row in result:
                response = json.loads(row["LLM_STREAM_RESPONSE"])
                ai_message_content = response["choices"][0]["messages"]

                # Stream response content in chunks
                for chunk in self._stream_content(ai_message_content, stop):
                    yield chunk

        except Exception as e:
            raise ChatSnowflakeCortexError(
                f"Error while making request to Snowflake Cortex stream: {e}"
            )


class _EventToChunk:
    """Keep context of the snowflake response. Requires to create one instance per response."""

    last_type_was_tool = False
    tool_index = 0

    def add_event(self, event: dict[str, Any]) -> ChatGenerationChunk:
        usage_metadata: UsageMetadata | None = None
        if "usage" in event:
            usage_info = event["usage"]
            input_tokens = usage_info.get("prompt_tokens") or 0
            completion_tokens = usage_info.get("completion_tokens") or 0
            guard_tokens = usage_info.get("guard_tokens") or 0
            output_tokens = completion_tokens + guard_tokens
            total_tokens = usage_info.get("total_tokens") or (
                input_tokens + output_tokens
            )
            usage_metadata = UsageMetadata(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
            )
        delta = event["choices"][0]["delta"]

        delta_type = delta["type"]

        if self.last_type_was_tool and delta_type != "tool_use":
            self.tool_index += 1

        # --- normal text ---
        if delta_type == "text" and "content" in delta:
            return ChatGenerationChunk(
                message=AIMessageChunk(
                    content=delta["content"] or "", usage_metadata=usage_metadata
                )
            )

        # --- tool call start ---
        elif delta_type == "tool_use":
            self.last_type_was_tool = True
            tool_id: str | None = delta.get("tool_use_id", None)
            tool_name: str | None = delta.get("name", None)
            args: str | None = delta.get("input", None)
            return ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        ToolCallChunk(
                            id=tool_id, name=tool_name, index=self.tool_index, args=args
                        )
                    ],
                    usage_metadata=usage_metadata,
                )
            )
        else:
            return ChatGenerationChunk(
                message=AIMessageChunk(content="", usage_metadata=usage_metadata)
            )


class ChatSnowflakeCortexAPI(BaseChatModel):
    """LangChain ChatModel wrapper for Snowflake Cortex API.

    Supports sync/async, streaming, and structured tool calling.
    """

    """The model to use in snowflake"""
    model: str = Field(
        "claude-4-sonnet",
        description="The inference model to use. See https://docs.snowflake.com/en/user-guide/snowflake-cortex/aisql#label-cortex-llm-availability",
    )
    """Snowflake account identifier"""
    snowflake_account: str = Field(
        ...,
        description="account identifier. See https://docs.snowflake.com/en/user-guide/admin-account-identifier",
    )
    """Programmatic access token"""
    snowflake_pat: str = Field(
        ...,
        description="Programmatic Access Token. See https://docs.snowflake.com/en/developer-guide/snowflake-rest-api/authentication#label-sfrest-authenticating-pat",
        alias="api_key",
    )
    """Maximum request timeout"""
    timeout: int = 60
    """An object that controls whether Cortex Guard guardrails are used for the request. The object contains two fields:
        enabled:
            A boolean that controls whether guardrails are used for the request.
            If this field is not present or is not true, guardrails are not used.

        response_when_unsafe:
            A string that determines the response when the Cortex Guard model deems the response unsafe.
            This string, not the actual completion, is returned in the output.
            Default: “Response filtered by Cortex Guard”
    """
    guardrails: dict[str, Any] | None = None
    """A value between 1 and 16384 (inclusive) that controls the maximum number of tokens to output.
    Output is truncated after this number of tokens.
    Default: 16384
    """
    max_tokens: int | None = None
    """A value from 0 to 1 (inclusive) that controls the diversity of the language model
    by restricting the set of possible tokens that the model outputs.
    Default: 1.0
    """
    top_p: float | None = None
    """A value from 0 to 1 (inclusive) that controls the randomness of the output of the language model
    by influencing which possible token is chosen at each step.
    Default: 0.0
    """
    temperature: float | None = None
    """Define custom http_client"""
    # Configure a custom httpx client. See the
    # [httpx documentation](https://www.python-httpx.org/api/#client) for more details.
    http_client: httpx.Client | None = Field(default=None, exclude=True)
    """Optional ``httpx.Client``. Only used for async invocations. Must specify
        ``http_async_client`` as well if you'd like a custom client for async
        invocations.
    """
    http_async_client: httpx.AsyncClient | None = Field(default=None, exclude=True)

    @property
    def _http_complete_url(self) -> str:
        return f"https://{self.snowflake_account}.snowflakecomputing.com/api/v2/cortex/inference:complete"

    @property
    def _http_headers(self) -> dict[str, Any]:
        return {
            "Authorization": f"Bearer {self.snowflake_pat}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

    @property
    def _default_params(self) -> dict[str, Any]:
        """Get the default parameters for calling OpenAI API."""
        exclude_if_none: dict[str, Any] = {
            "guardrails": self.guardrails,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "temperature": self.temperature,
        }

        params: dict[str, Any] = {
            "model": self.model,
            **{k: v for k, v in exclude_if_none.items() if v is not None},
        }

        return params

    # ---------------------------
    # Required methods
    # ---------------------------
    @property
    def _llm_type(self) -> str:
        return "snowflake-chat"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model, **self._default_params}

    def _prepare_messages(
        self, messages: list[BaseMessage]
    ) -> list[dict[str, str | list[str | dict[Any, Any]]]]:
        """Convert LangChain messages into Snowflake-compatible format."""
        formatted: list[dict[str, str | list[str | dict[Any, Any]]]] = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = "user"
            elif isinstance(msg, AIMessage):
                role = "assistant"
            elif isinstance(msg, SystemMessage):
                role = "system"
            elif isinstance(msg, ToolMessage):
                role = "user"
            elif isinstance(msg, ChatMessage) and msg.role in SUPPORTED_ROLES:
                role = msg.role
            else:
                raise TypeError(f"Got unknown type {msg}")
            if isinstance(msg, ToolMessage):
                message: dict[str, Any] = {
                    "role": role,
                    "content_list": [
                        {
                            "type": "tool_results",
                            "tool_results": {
                                "tool_use_id": msg.tool_call_id,
                                "name": msg.name,
                                "content": [{"type": "text", "text": msg.content}],  # type: ignore
                            },
                        }
                    ],
                }
            else:
                message = {"role": role, "content": msg.content}  # type: ignore
            if isinstance(msg, AIMessage) and msg.tool_calls:
                message["content_list"] = [
                    {
                        "type": "tool_use",
                        "tool_use": {
                            "tool_use_id": tool_call.get("id", None),
                            "name": tool_call.get("name", None),
                            "input": tool_call.get("args", None),
                        },
                    }
                    for tool_call in msg.tool_calls
                ]
            formatted.append(message)
        return formatted

    # ---------------------------
    # Core generation
    # ---------------------------
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        chunks = list(
            self._stream(messages, stop=stop, run_manager=run_manager, **kwargs)
        )
        return self._combine_chunks(chunks)

    # ---------------------------
    # Streaming
    # ---------------------------
    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        # Connect to Cortex endpoint with SSE
        event_to_chunk = _EventToChunk()
        for event in self._sse_request(messages, **kwargs):
            chunk = event_to_chunk.add_event(event)
            if chunk:
                yield chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        event_to_chunk = _EventToChunk()
        async for event in self._sse_request_async(messages, **kwargs):
            chunk = event_to_chunk.add_event(event)
            if chunk:
                yield chunk

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        chunks = [
            c
            async for c in self._astream(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
        ]
        return self._combine_chunks(chunks)

    def _combine_chunks(self, chunks: list[ChatGenerationChunk]) -> ChatResult:
        """Combine streamed ChatGenerationChunks into a final message."""
        final_chunk: ChatGenerationChunk | None = None

        for chunk in chunks:
            if final_chunk is None:
                final_chunk = chunk
            else:
                final_chunk = final_chunk + chunk  # ChatGenerationChunk supports `+`

        # If nothing came back from the stream, we return an empty result
        if final_chunk is None:
            return ChatResult(generations=[])

        generation = ChatGeneration(
            message=final_chunk.message,
            generation_info=final_chunk.generation_info,
        )

        return ChatResult(generations=[generation])

    def _sse_request(
        self, messages: list[BaseMessage], **kwargs: Any
    ) -> Generator[dict[str, Any], None, None]:
        """Open a synchronous SSE stream to Snowflake Cortex."""
        payload = self._build_complete_payload(messages, **kwargs)
        final_http_client = self.http_client or httpx.Client(timeout=self.timeout)
        with final_http_client as client:
            with connect_sse(
                client,
                method="POST",
                url=self._http_complete_url,
                headers=self._http_headers,
                json=payload,
            ) as r:
                if not r.response.is_success:
                    r.response.read()
                    logger.error(
                        "HTTP error %d on POST %s with response: %s",
                        r.response.status_code,
                        r.response.url,
                        r.response.text,
                    )
                    r.response.raise_for_status()
                for event in r.iter_sse():
                    yield event.json()

    async def _sse_request_async(
        self,
        messages: list[BaseMessage],
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        """Open an async SSE stream to Snowflake Cortex."""
        payload = self._build_complete_payload(messages, **kwargs)
        final_http_client = self.http_async_client or httpx.AsyncClient(
            timeout=self.timeout
        )
        async with final_http_client as client:
            async with aconnect_sse(
                client,
                method="POST",
                url=self._http_complete_url,
                headers=self._http_headers,
                json=payload,
            ) as r:
                if not r.response.is_success:
                    await r.response.aread()
                    logger.error(
                        "HTTP error %d on POST %s with response: %s",
                        r.response.status_code,
                        r.response.url,
                        r.response.text,
                    )
                    r.response.raise_for_status()
                async for event in r.aiter_sse():
                    yield event.json()

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, BaseMessage]:
        """Return a new instance of the model with tools bound.

        Tools are serialized to Snowflake's API format under the `tools` field.
        """
        converted_tools: list[dict[str, Any]] = []
        converted_snowflake_tools: list[dict[str, Any]] = []

        #  """Bind tool-like objects to this chat model, ensuring they conform to
        # expected formats."""

        # formatted_tools = [convert_to_openai_tool(tool) for tool in tools]
        # # self.test_tools.update(formatted_tools)
        # formatted_tools_dict = {
        #     tool["name"]: tool for tool in formatted_tools if "name" in tool
        # }
        # self.test_tools.update(formatted_tools_dict)

        # return self

        for t in tools:
            converted_tool: dict[str, Any] = (
                t if isinstance(t, dict) else convert_to_openai_tool(t)
            )  # type: ignore
            if "function" in converted_tool and "name" in converted_tool["function"]:
                converted_tools.append(converted_tool)
                converted_snowflake_tools.append(
                    self._openai_tool_to_snowflake(converted_tool)
                )
            else:
                logger.warning("Ignoring tool %s", converted_tool)
        snowflake_tool_choice: dict[str, Any] | None = (
            {"type": "tool", "name": [tool_choice]} if tool_choice else None
        )
        model_with_tools = self.bind(
            tools=converted_tools,
            tool_choice=tool_choice,
            snowflake_tools=converted_snowflake_tools,
            snowflake_tool_choice=snowflake_tool_choice,
            **kwargs,
        )
        return model_with_tools

    def _build_complete_payload(
        self, messages: list[BaseMessage], **kwargs: Any
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._prepare_messages(messages),
        }
        payload.update(**self._default_params)
        if tools := kwargs.pop("snowflake_tools", None):
            payload["tools"] = tools

        if tool_choice := kwargs.pop("snowflake_tool_choice", None):
            payload["tool_choice"] = tool_choice
        return payload

    def _openai_tool_to_snowflake(self, tool: dict[str, Any]) -> dict[str, Any]:
        return {
            "tool_spec": {
                "type": "generic",
                "name": tool["function"]["name"],
                "input_schema": tool["function"]["parameters"],
            }
        }
