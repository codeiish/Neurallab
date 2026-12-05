<!-- LOVABLE:BEGIN -->
> [!IMPORTANT]
> This project is connected to [Lovable](https://lovable.dev). Avoid rewriting
> published git history — force pushing, or rebasing/amending/squashing commits
> that are already pushed — as it rewrites history on Lovable's side and the
> user will likely lose their project history.
>
> Commits you push to the connected branch sync back to Lovable and show up in
> the editor, so keep the branch in a working state.

## What Lovable manages

Rules outside this block are the project's own. Change the pieces below in
Lovable, not by hand. With the [Lovable MCP](https://mcp.lovable.dev)
connected, `send_message` asks Lovable to do it; otherwise ask the user to
use the editor.

- **Database.** Do not add or edit `supabase/migrations/` or `drizzle/`.
  Ask Lovable to change the schema.
- **Generated files.** Do not edit a file whose header says it is automatically
  generated.
- **AI gateway.** Keep model calls on Lovable's gateway, and keep
  `LOVABLE_API_KEY` out of browser code.
- **Connectors.** Lovable provides native connectors. `list_connectors` shows
  which are enabled; `add_connector` only returns the dashboard link. When a
  connector is enabled, calls go through the connector gateway and need
  `LOVABLE_API_KEY`. When Lovable does not provide one, users can bring their
  own key and store it in Secrets.
- **Secrets.** Lovable manages them. Do not put secret values in the repo.
<!-- LOVABLE:END -->

## NeuralLab Architecture

- **Extensible module registry**: Register all learning labs in `src/modules/registry.ts` so landing cards, learning paths, and `/labs` stay driven by one source of truth without hardcoded duplicates.
- **Local math vs. external inference**: Keep all educational matrix operations deterministic in the browser and reserve trained-model classification strictly for the external FastAPI + PyTorch service configured via `VITE_API_BASE_URL` (never fabricate model outputs when offline).
- **Pure CNN math core**: Keep all numerical CNN operations under `src/lib/cnn/` free of React dependencies and share a single evaluation routine between full feature maps and per-cell inspection so displayed calculations never diverge from rendered outputs.
- **External model reference**: Keep Python service and training code under `backend/`, outside the TanStack import graph; require a hashed trained checkpoint and complete metadata before exposing inference.
- **Inference preprocessing boundary**: The browser sends an already resized/cropped PNG; the API only validates, composites and normalizes it. Training applies the same geometry once before normalization to prevent double cropping.
