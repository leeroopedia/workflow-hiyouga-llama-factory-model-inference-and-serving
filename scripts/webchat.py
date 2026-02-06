#!/usr/bin/env python3
"""
Launch a Gradio web chat interface for interactive model demos.

Provides a browser-based chat UI powered by Gradio, suitable for
demonstrations, testing, and quick experimentation with the model.

Usage:
    python scripts/webchat.py --config config/serving_config.yaml
    python scripts/webchat.py --model meta-llama/Llama-2-7b-chat-hf --template llama2
    python scripts/webchat.py --share  # Creates a public URL
    python scripts/webchat.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.chat_model import ChatModel
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def create_web_interface(chat_model: ChatModel, config: object) -> object:
    """Build the Gradio chat interface.

    Args:
        chat_model: Initialized ChatModel instance.
        config: Serving configuration.

    Returns:
        A Gradio Blocks application.
    """
    try:
        import gradio as gr
    except ImportError:
        raise ImportError(
            "Gradio is required for the web chat interface. "
            "Install it with: pip install gradio"
        )

    def respond(
        message: str,
        history: list[list[str]],
        system_prompt: str,
        temperature: float,
        max_new_tokens: int,
        top_p: float,
    ):
        """Generate a streaming response for the Gradio chatbot.

        Args:
            message: Current user message.
            history: Previous conversation turns as [[user, assistant], ...].
            system_prompt: System prompt text.
            temperature: Sampling temperature.
            max_new_tokens: Maximum tokens to generate.
            top_p: Nucleus sampling parameter.

        Yields:
            Partial response strings as tokens are generated.
        """
        # Build messages from history
        messages: list[dict[str, str]] = []
        for user_msg, assistant_msg in history:
            messages.append({"role": "user", "content": user_msg})
            if assistant_msg:
                messages.append({"role": "assistant", "content": assistant_msg})
        messages.append({"role": "user", "content": message})

        system = system_prompt.strip() if system_prompt.strip() else None
        gen_kwargs = {
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "top_p": top_p,
        }

        partial_response = ""
        for chunk in chat_model.stream_chat(messages, system=system, **gen_kwargs):
            partial_response += chunk
            yield partial_response

    with gr.Blocks(
        title="LLaMA Factory Chat",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown("# LLaMA Factory Web Chat")
        gr.Markdown(
            f"**Model:** `{config.model.model_name_or_path}` | "
            f"**Backend:** `{config.model.infer_backend}` | "
            f"**Template:** `{config.model.template}`"
        )

        with gr.Row():
            with gr.Column(scale=4):
                chatbot = gr.ChatInterface(
                    fn=respond,
                    additional_inputs=[
                        gr.Textbox(
                            label="System Prompt",
                            value="You are a helpful assistant.",
                            lines=2,
                        ),
                        gr.Slider(
                            minimum=0.0,
                            maximum=2.0,
                            value=config.generation.temperature,
                            step=0.05,
                            label="Temperature",
                        ),
                        gr.Slider(
                            minimum=64,
                            maximum=4096,
                            value=config.generation.max_new_tokens,
                            step=64,
                            label="Max New Tokens",
                        ),
                        gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=config.generation.top_p,
                            step=0.05,
                            label="Top-p",
                        ),
                    ],
                    additional_inputs_accordion=gr.Accordion(
                        label="Generation Parameters", open=False
                    ),
                )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name or path (overrides config)",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="LoRA adapter path",
    )
    parser.add_argument(
        "--template",
        type=str,
        default=None,
        help="Chat template name",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["huggingface", "vllm"],
        help="Inference backend",
    )
    parser.add_argument(
        "--server-name",
        type=str,
        default=None,
        help="Gradio server name (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--server-port",
        type=int,
        default=None,
        help="Gradio server port (default: 7860)",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link",
    )
    parser.add_argument(
        "--quantization",
        type=int,
        default=None,
        choices=[4, 8],
        help="Quantization bits (4 or 8)",
    )

    args = parser.parse_args()

    # Build overrides
    overrides: dict[str, object] = {}
    if args.model:
        overrides["model.model_name_or_path"] = args.model
    if args.adapter:
        overrides["model.adapter_name_or_path"] = args.adapter
    if args.template:
        overrides["model.template"] = args.template
    if args.backend:
        overrides["model.infer_backend"] = args.backend
    if args.server_name:
        overrides["webchat.server_name"] = args.server_name
    if args.server_port is not None:
        overrides["webchat.server_port"] = args.server_port
    if args.share:
        overrides["webchat.share"] = True
    if args.quantization is not None:
        overrides["model.quantization_bit"] = args.quantization

    config_path = args.config
    if config_path is None:
        default_path = Path(__file__).resolve().parent.parent / "config" / "serving_config.yaml"
        if default_path.exists():
            config_path = str(default_path)

    config = load_config(config_path=config_path, overrides=overrides)

    logger.info("Loading model for web chat...")
    chat_model = ChatModel(config)

    demo = create_web_interface(chat_model, config)

    logger.info(
        "Launching web chat on %s:%d (share=%s)",
        config.webchat.server_name,
        config.webchat.server_port,
        config.webchat.share,
    )
    demo.launch(
        server_name=config.webchat.server_name,
        server_port=config.webchat.server_port,
        share=config.webchat.share,
    )


if __name__ == "__main__":
    main()
