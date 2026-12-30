# Word Stats — Example JUGNU Plugin

Demonstrates a sandboxed third-party/user-authored plugin for JUGNU:

- **`manifest.json`**: Versioned schema (`"1.0"`) declaring `id`, `name`, `version`, `entrypoint`, `permissions`, and `commands`.
- **`plugin.py`**: Exports `create_plugin(context)` returning a plugin instance exposing `/wordstats <text>`.
- **Permissions**: Declares `[]` (no filesystem, clipboard, or network access required).

## Creating Your Own Plugin

1. Create a folder under `plugins/<your_plugin_id>/`.
2. Add a valid `manifest.json` declaring only the capabilities you need:
   - `filesystem:read`
   - `filesystem:write`
   - `clipboard:read`
   - `clipboard:write`
   - `network` (OFF by default; requires explicit user approval)
3. Implement `create_plugin(context)` in your entrypoint file and use `context` helpers (`read_file`, `write_file`, `read_clipboard`, `write_clipboard`, `http_get`) so capability checks are enforced automatically.
4. Open **Extensions Manager** and click **Reload Plugins**.
