/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        surface: {
          900: "#0b0d12",
          800: "#12151d",
          700: "#1a1f2b",
          600: "#242b3b",
        },
      },
    },
  },
  plugins: [],
};
