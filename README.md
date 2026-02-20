# Eterna Shader

Aplikacja webowa z shaderem „Slice” (scrolling sawtooth) — React, Three.js, GLSL. Eksport do PNG, WebM, GIF.

## Uruchomienie lokalne

```bash
npm install
npm run dev
```

Otwórz w przeglądarce adres wyświetlony w terminalu (zazwyczaj http://localhost:5173).

## Wdrożenie na Vercel

1. Wrzuć repozytorium na GitHub (lub połącz istniejące).
2. Wejdź na [vercel.com](https://vercel.com) → **Add New Project** → zaimportuj ten repo.
3. Vercel wykryje Vite; **Build Command**: `npm run build`, **Output Directory**: `dist`.
4. Kliknij **Deploy**.

Alternatywnie z CLI:

```bash
npm i -g vercel
vercel
```

Projekt jest skonfigurowany pod Vercel (`vercel.json`).
