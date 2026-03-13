import logging
import os
from typing import Any, Dict, List, Tuple, Union

from tqdm import tqdm

from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval.models.utils import handle_stop_sequences, retry_on_specific_exceptions


eval_logger = logging.getLogger(__name__)


def _genai_generate(
    client,
    model: str,
    contents: Union[str, List[Dict]],
    max_output_tokens: int,
    temperature: float,
    stop_sequences: List[str],
    thinking_budget: int = 0,
    **kwargs: Any,
) -> str:
    """Wrapper around google-genai generate_content with retry on rate limit."""

    try:
        from google import genai
        from google.genai import types
    except ModuleNotFoundError as e:
        raise type(e)(
            "attempted to use 'google-genai' LM type, but package `google-genai` is not installed. "
            "Please install it via `pip install lm-eval[google-genai]` or `pip install -e '.[google-genai]'`",
        )
    from google.api_core import exceptions as google_exceptions

    def _exception_callback(e: Exception, sleep_time: float) -> None:
        eval_logger.warning(
            f"Google API error: {e}\n Retrying in {sleep_time} seconds"
        )

    @retry_on_specific_exceptions(
        on_exceptions=[
            google_exceptions.ResourceExhausted,
            google_exceptions.ServiceUnavailable,
            google_exceptions.TooManyRequests,
            google_exceptions.DeadlineExceeded,
        ],
        max_retries=None,
        on_exception_callback=_exception_callback,
    )
    def _generate():
        # Filter empty stop sequences
        filtered_stops = [s for s in stop_sequences if s and s.strip()] if stop_sequences else None
        # google-genai limits to 5 stop sequences
        if filtered_stops and len(filtered_stops) > 5:
            filtered_stops = filtered_stops[:5]

        # Gemini 2.5 models have "thinking" enabled by default.
        # Thinking tokens consume the max_output_tokens budget, causing
        # truncated visible output. Disable thinking by default for benchmarking.
        thinking_config = types.ThinkingConfig(thinking_budget=thinking_budget)

        config = types.GenerateContentConfig(
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            stop_sequences=filtered_stops or None,
            thinking_config=thinking_config,
            **kwargs,
        )

        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )

        if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
            # With thinking enabled, parts[0] may be the thinking part.
            # Return the last text part which contains the actual response.
            for part in reversed(response.candidates[0].content.parts):
                if part.text is not None:
                    return part.text
            return ""
        eval_logger.warning(
            f"Empty response from Google GenAI. Finish reason: "
            f"{response.candidates[0].finish_reason if response.candidates else 'no candidates'}"
        )
        return ""

    return _generate()


@register_model("google-genai")
class GoogleGenAI(LM):
    """Google GenAI (Gemini) model via the google-genai SDK.

    Supports both Vertex AI and Google AI Studio backends.

    Usage examples:
        # Vertex AI (set GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION env vars, or pass as model_args):
        lm_eval --model google-genai --model_args model=gemini-2.0-flash,vertexai=True

        # Google AI Studio (set GOOGLE_API_KEY env var):
        lm_eval --model google-genai --model_args model=gemini-2.0-flash
    """

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        batch_size: int = 1,
        max_tokens: int = 256,
        temperature: float = 0,
        thinking_budget: int = 0,
        vertexai: Union[bool, str] = False,
        project: str = None,
        location: str = None,
        **kwargs,
    ) -> None:
        super().__init__()

        try:
            from google import genai
        except ModuleNotFoundError as e:
            raise type(e)(
                "attempted to use 'google-genai' LM type, but package `google-genai` is not installed. "
                "Please install it via `pip install lm-eval[google-genai]` or `pip install -e '.[google-genai]'`",
            )

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.thinking_budget = int(thinking_budget)
        self.kwargs = kwargs

        # Handle string "True"/"False" from model_args parsing
        if isinstance(vertexai, str):
            vertexai = vertexai.lower() in ("true", "1", "yes")

        if vertexai:
            project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
            location = location or os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
            if not project:
                raise ValueError(
                    "Vertex AI requires a project. Set GOOGLE_CLOUD_PROJECT env var or pass project= in model_args."
                )
            self.client = genai.Client(
                vertexai=True,
                project=project,
                location=location,
            )
            eval_logger.info(f"Using Vertex AI: project={project}, location={location}")
        else:
            api_key = os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError(
                    "Google AI Studio requires an API key. Set the GOOGLE_API_KEY environment variable."
                )
            self.client = genai.Client(api_key=api_key)
            eval_logger.info("Using Google AI Studio")

    @property
    def max_length(self) -> int:
        return 2048

    @property
    def max_gen_toks(self) -> int:
        return self.max_tokens

    def generate_until(self, requests, disable_tqdm: bool = False) -> List[str]:
        if not requests:
            return []

        _requests: List[Tuple[str, dict]] = [req.args for req in requests]
        res = []

        for request in tqdm(_requests, disable=disable_tqdm):
            inp = request[0]
            request_args = request[1]
            until = request_args.get("until", [])
            max_gen_toks = request_args.get("max_gen_toks", self.max_tokens)
            temperature = request_args.get("temperature", self.temperature)
            stop = handle_stop_sequences(until, None)
            if not isinstance(stop, list):
                stop = [stop] if stop else []

            response = _genai_generate(
                client=self.client,
                model=self.model,
                contents=inp,
                max_output_tokens=max_gen_toks,
                temperature=temperature,
                stop_sequences=stop,
                thinking_budget=self.thinking_budget,
            )
            res.append(response)
            self.cache_hook.add_partial("generate_until", request, response)

        return res

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError(
            "Google GenAI API does not support returning log-likelihoods."
        )

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError(
            "Google GenAI API does not support returning log-likelihoods."
        )


@register_model("google-genai-chat")
class GoogleGenAIChat(GoogleGenAI):
    """Google GenAI chat-completions variant.

    Expects messages formatted as chat (list of dicts with role/content).
    Use with --apply_chat_template.

    Usage:
        lm_eval --model google-genai-chat --model_args model=gemini-2.0-flash,vertexai=True --apply_chat_template
    """

    def apply_chat_template(
        self, chat_history: List[Dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        """Convert chat history into Google GenAI format.

        We serialize to a JSON string here that will be parsed back in generate_until.
        This follows the same pattern as the Anthropic model.
        """
        import json

        from lm_eval.models.api_models import JsonChatStr

        return JsonChatStr(
            json.dumps(
                [{**item, "type": "text"} for item in chat_history],
                ensure_ascii=False,
            )
        )

    def _convert_chat_to_genai_contents(self, messages: List[Dict]) -> List[Dict]:
        """Convert standard chat messages to google-genai contents format."""
        contents = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            # Google GenAI uses "user" and "model" roles
            if role == "assistant":
                role = "model"
            elif role == "system":
                # Prepend system message as a user message (Gemini doesn't have system role in contents)
                role = "user"
            contents.append({
                "role": role,
                "parts": [{"text": content}],
            })
        return contents

    def generate_until(self, requests, disable_tqdm: bool = False) -> List[str]:
        import json

        from lm_eval.models.api_models import JsonChatStr

        if not requests:
            return []

        _requests: List[Tuple[str, dict]] = [req.args for req in requests]
        res = []

        for request in tqdm(_requests, disable=disable_tqdm):
            inp = request[0]
            request_args = request[1]
            until = request_args.get("until", [])
            max_gen_toks = request_args.get("max_gen_toks", self.max_tokens)
            temperature = request_args.get("temperature", self.temperature)
            stop = handle_stop_sequences(until, None)
            if not isinstance(stop, list):
                stop = [stop] if stop else []

            # Handle chat messages (JsonChatStr from apply_chat_template)
            if isinstance(inp, JsonChatStr):
                messages = json.loads(inp.prompt)
                contents = self._convert_chat_to_genai_contents(messages)
            elif isinstance(inp, str):
                contents = inp
            else:
                contents = str(inp)

            response = _genai_generate(
                client=self.client,
                model=self.model,
                contents=contents,
                max_output_tokens=max_gen_toks,
                temperature=temperature,
                stop_sequences=stop,
                thinking_budget=self.thinking_budget,
            )
            res.append(response)
            self.cache_hook.add_partial("generate_until", request, response)

        return res

    @property
    def tokenizer_name(self) -> str:
        return self.model

    def chat_template(self, chat_template: Union[bool, str] = False) -> str:
        # Return empty string - template is handled by the API
        return ""
