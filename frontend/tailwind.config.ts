import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        base: {
          950: "#08090C",
          900: "#0D0F14",
          850: "#12151C",
          800: "#171B24",
          700: "#232833",
          600: "#333A48",
          500: "#4A5264",
          400: "#6B7280",
          200: "#CBD5E1",
          100: "#E6E9EF",
        },
        signal: {
          DEFAULT: "#5EEAD4",
          dim: "#2DD4BF",
          soft: "#99F6E4",
        },
        amber: {
          DEFAULT: "#F5A524",
        },
        flare: {
          DEFAULT: "#8B7CF6",
        },
        rose: {
          DEFAULT: "#FB7185",
        },
      },
      fontFamily: {
        mono: ["var(--font-mono)", "ui-monospace", "SFMono-Regular", "monospace"],
        sans: ["var(--font-sans)", "ui-sans-serif", "system-ui", "sans-serif"],
      },
      boxShadow: {
        glow: "0 0 0 1px rgba(94,234,212,0.15), 0 0 24px rgba(94,234,212,0.08)",
      },
      keyframes: {
        pulseDot: {
          "0%, 100%": { opacity: "1" },
          "50%": { opacity: "0.35" },
        },
        slideIn: {
          "0%": { opacity: "0", transform: "translateY(6px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
      },
      animation: {
        pulseDot: "pulseDot 1.4s ease-in-out infinite",
        slideIn: "slideIn 0.25s ease-out",
      },
    },
  },
  plugins: [],
};
export default config;
