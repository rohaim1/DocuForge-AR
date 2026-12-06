/** Tailwind build for the dashboard: npx tailwindcss@3 -c docuforge/web/tailwind/tailwind.config.js
 *  -i docuforge/web/tailwind/input.css -o docuforge/web/static/app.css --minify  (run from the repo root) */
module.exports = {
  content: ["./docuforge/web/static/index.html", "./docuforge/web/static/app.js"],
  theme: {
    extend: {
      colors: { ink: "#062C29", ink2: "#0A3A36", lime: "#C9E94D", sand: "#EAF2EE" },
      fontFamily: { ui: ["Cairo", "system-ui", "sans-serif"], title: ["Alexandria", "Cairo", "sans-serif"] },
    },
  },
  plugins: [],
};
