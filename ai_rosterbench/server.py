"""Optional stdio integration. Tools accept values, never filesystem paths or commands."""

from . import Preferences, capabilities, plan, recommend, routes, screen


def create_server():
    # Keep the SDK optional. Loading the CLI or Python library starts no server.
    from mcp.server import MCPServer

    server = MCPServer("ai-rosterbench", log_level="WARNING")
    # Register the actual report functions so all three interfaces agree.
    # In particular, there is no general CLI bridge, upload or execution tool.
    for function in (routes, capabilities, plan, screen):
        server.tool()(function)

    @server.tool(name="recommend")
    def candidates(
        activity: str, preferences: Preferences | None = None, verbosity: int = 1
    ) -> dict:
        """Compare possible next experiments. No production approval or automatic fallback."""
        return recommend(activity, preferences, verbosity=verbosity)

    return server
