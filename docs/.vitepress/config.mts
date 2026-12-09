import { defineConfig } from 'vitepress';

const rawBase = process.env.DOCS_BASE || '/';
const base = rawBase === '//' ? '/' : rawBase.endsWith('/') ? rawBase : `${rawBase}/`;

export default defineConfig({
  lang: 'en-US',
  base,
  title: 'jix',
  description: 'Fast Rust Nix evaluator, flake CLI, binary-cache pusher, LSP, and dev-env engine',
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: `${base}jix.svg` }],
  ],
  themeConfig: {
    logo: '/jix.svg',
    nav: [
      { text: 'Home', link: '/' },
      { text: 'Getting Started', link: '/getting-started' },
      { text: 'Guides', link: '/direnv-and-shells' },
      { text: 'CI & Caches', link: '/flakes-and-ci' },
      { text: 'Reference', link: '/configuration' },
    ],
    sidebar: [
      {
        text: 'Introduction',
        items: [
          { text: 'Getting Started', link: '/getting-started' },
          { text: 'direnv & Dev Shells', link: '/direnv-and-shells' },
          { text: 'Evaluation, Daemon & Caches', link: '/eval-and-daemon' },
        ],
      },
      {
        text: 'Builds, Flakes & CI',
        items: [
          { text: 'Builds & Binary Cache Push', link: '/builds-and-caches' },
          { text: 'Flakes & CI Workflows', link: '/flakes-and-ci' },
        ],
      },
      {
        text: 'Daily Driver & Tooling',
        items: [
          { text: 'System, Store & GC TUI', link: '/system-and-store' },
          { text: 'Comma, Which & Search', link: '/comma-and-search' },
          { text: 'Debugging, Profiling & LSP', link: '/debugging-and-lsp' },
        ],
      },
      {
        text: 'Reference & Internals',
        items: [
          { text: 'Configuration & Modules', link: '/configuration' },
          { text: 'Architecture', link: '/ARCHITECTURE' },
          { text: 'Benchmarks', link: '/BENCHMARKS' },
          { text: 'Formal Verification (TLA+)', link: '/VERIFICATION' },
          { text: 'Full Feature Tour', link: '/FEATURES' },
        ],
      },
    ],
    socialLinks: [
      { icon: 'github', link: 'https://github.com/jpetrucciani/jix' },
    ],
    search: {
      provider: 'local',
    },
    editLink: {
      pattern: 'https://github.com/jpetrucciani/jix/edit/main/docs/:path',
      text: 'Edit this page on GitHub',
    },
  },
  markdown: {
    config: (md) => {
      // Rewrite relative `../<repo-file>` links (used in docs/*.md on GitHub) to GitHub blob URLs
      const defaultRender =
        md.renderer.rules.link_open ||
        ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options));
      md.renderer.rules.link_open = (tokens, idx, options, env, self) => {
        const hrefIdx = tokens[idx].attrIndex('href');
        if (hrefIdx >= 0) {
          const href = tokens[idx].attrs?.[hrefIdx]?.[1];
          if (href && href.startsWith('../')) {
            const rel = href.replace(/^\.\.\//, '');
            tokens[idx].attrs![hrefIdx][1] =
              `https://github.com/jpetrucciani/jix/blob/main/${rel}`;
          }
        }
        return defaultRender(tokens, idx, options, env, self);
      };
    },
  },
  cleanUrls: true,
  sitemap: {
    hostname: 'https://jix.gemologic.dev',
    lastmodDateOnly: false,
  },
});
