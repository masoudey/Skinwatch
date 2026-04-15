# MCP

Model Context Protocol assets and server utilities.

## Endpoints
- `GET /mcp/tools`
- `POST /mcp/run/{tool_name}`
- `GET /mcp/resources`
- `GET /mcp/resources/read?uri=...`
- `GET /mcp/prompts`
- `POST /mcp/prompts/{prompt_name}/render`

## Approval Hooks
High-risk tools require explicit approval header:
- `X-MCP-Approval: approved`

Scope and approval policy are defined in:
- `backend/mcp/manifests/tool_permissions.yaml`
