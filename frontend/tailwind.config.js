export default {
  content: [
    "./index.html",
    "./src/main.tsx",
    "./src/App.tsx",
    "./src/cloudFallback.ts",
    "./src/components/CalibrationDisc.tsx",
    "./src/components/HazardMap.tsx",
  ],
  theme: {
    extend: {
      colors: {
        paper: "var(--paper)",
        ink: "var(--ink)",
        surface: "var(--surface)",
        muted: "var(--muted)",
        line: "var(--line)",
        labelOrange: "var(--label-orange)",
        labelYellow: "var(--label-yellow)",
        labelBlue: "var(--label-blue)",
        labelPink: "var(--label-pink)",
        onLabel: "var(--on-label)",
      },
      fontFamily: {
        display: ["Anton", "sans-serif"],
        sans: ["Archivo", "sans-serif"],
        mono: ["JetBrains Mono", "monospace"],
      },
      borderRadius: {
        none: "0px",
      },
    },
  },
  plugins: [],
};
