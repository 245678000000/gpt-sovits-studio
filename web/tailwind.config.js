/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        studio: {
          bg: "var(--studio-bg)",
          card: "var(--studio-card)",
          border: "var(--studio-border)",
          ink: "var(--studio-ink)",
          muted: "var(--studio-muted)",
          accent: "#D95D24",
          accentHover: "#BD4C18",
          accentSoft: "var(--studio-accent-soft)",
        },
      },
      fontFamily: {
        sans: [
          "-apple-system",
          "BlinkMacSystemFont",
          "PingFang SC",
          "Hiragino Sans GB",
          "Microsoft YaHei",
          "Inter",
          "sans-serif",
        ],
        mono: [
          "ui-monospace",
          "SFMono-Regular",
          "JetBrains Mono",
          "Menlo",
          "monospace",
        ],
      },
    },
  },
  plugins: [],
};
