/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        brand: {
          50: "#f0f7ff",
          100: "#d6e4ff",
          200: "#adc8ff",
          500: "#4370ff",
          700: "#2745b7",
        },
      },
    },
  },
  plugins: [],
};
