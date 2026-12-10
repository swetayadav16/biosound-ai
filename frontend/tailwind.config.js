/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        acoustic: {
          bg: "#090d16",
          panel: "#0f1623",
          surface: "#161f30",
          border: "#233047",
          accent: "#10b981",
          amber: "#f59e0b",
          cyan: "#06b6d4",
        },
      },
    },
  },
  plugins: [],
};
