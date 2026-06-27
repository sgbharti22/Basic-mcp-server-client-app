import asyncio
import sys
import os
import shutil
from dotenv import load_dotenv
from contextlib import AsyncExitStack

from mcp_client import MCPClient
from core.claude import Claude

from core.cli_chat import CliChat
from core.cli import CliApp

load_dotenv()

# Azure OpenAI Config
azure_openai_deployment = os.getenv(
    "AZURE_OPENAI_DEPLOYMENT",
    os.getenv("NEXUS_SISA_OPENAI_DEFAULT_LLM", ""),
)
azure_openai_api_key = os.getenv(
    "AZURE_OPENAI_API_KEY",
    os.getenv("NEXUS_SISA_OPENAI", os.getenv("NEXUS_SISA_OPENAI_API_KEY", "")),
)
azure_openai_endpoint = os.getenv(
    "AZURE_OPENAI_ENDPOINT",
    os.getenv("NEXUS_SISA_OPENAI_ENDPOINT", ""),
)
azure_openai_api_version = os.getenv(
    "AZURE_OPENAI_API_VERSION",
    os.getenv("NEXUS_SISA_OPENAI_API_VERSION", "2024-10-21"),
)

assert azure_openai_deployment, (
    "Error: AZURE_OPENAI_DEPLOYMENT cannot be empty. Update .env"
)
assert azure_openai_api_key, (
    "Error: AZURE_OPENAI_API_KEY cannot be empty. Update .env"
)
assert azure_openai_endpoint, (
    "Error: AZURE_OPENAI_ENDPOINT cannot be empty. Update .env"
)


def _resolve_server_command(script_name: str) -> tuple[str, list[str]]:
    use_uv = os.getenv("USE_UV", "0") == "1"
    has_uv = shutil.which("uv") is not None
    if use_uv and has_uv:
        return "uv", ["run", script_name]

    python_cmd = shutil.which("python3") or shutil.which("python") or sys.executable
    return python_cmd, [script_name]


async def main():
    claude_service = Claude(
        model=azure_openai_deployment,
        api_key=azure_openai_api_key,
        azure_endpoint=azure_openai_endpoint,
        api_version=azure_openai_api_version,
    )

    server_scripts = sys.argv[1:]
    clients = {}

    command, args = _resolve_server_command("mcp_server.py")

    async with AsyncExitStack() as stack:
        doc_client = await stack.enter_async_context(
            MCPClient(command=command, args=args)
        )
        clients["doc_client"] = doc_client

        for i, server_script in enumerate(server_scripts):
            client_id = f"client_{i}_{server_script}"
            server_command, server_args = _resolve_server_command(server_script)
            client = await stack.enter_async_context(
                MCPClient(command=server_command, args=server_args)
            )
            clients[client_id] = client

        chat = CliChat(
            doc_client=doc_client,
            clients=clients,
            claude_service=claude_service,
        )

        cli = CliApp(chat)
        await cli.initialize()
        await cli.run()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())
