## SkinWatch Web (React + Tailwind + TypeScript)

Single-page console that talks to the FastAPI/n8n stack:
- Load a patient profile via `/patients/by-external/{external_id}`
- Send chat messages through `/webhook/n8n`
- Run `/rag/search` queries for safe guidance snippets
- Preview outbound reminder text for the `/notify` endpoint

### Stack
- Vite + React 19 + TypeScript
- Tailwind CSS 3
- Fetch API helpers talking to back-end endpoints (base URL from `VITE_API_BASE_URL`)

### Getting started
```bash
cd frontend/web
cp .env.example .env
npm install
npm run dev
```

Default base URL is `http://localhost:8000`. Update `.env` if your API runs elsewhere.

### Project structure
- `src/lib/api.ts` – small fetch helpers for FastAPI endpoints.
- `src/components/*` – Patient lookup, chat console, and knowledge panel UI.
- `src/types.ts` – shared TS interfaces.
- `tailwind.config.js` – custom palette + scanning for TS files only.

### Accessibility
- Large touch targets/fonts for elderly/caregiver use.
- High-contrast palette using `brand` colors defined in Tailwind config.

Feel free to plug this into Auth0/Clerk, add routing, or wrap it inside Electron if you need a kiosk.
