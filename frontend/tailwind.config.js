export default {
    content: [
        "./index.html",
        "./src/**/*.{js,ts,jsx,tsx}",
    ],
    theme: {
        extend: {
            colors: {
                pine: { DEFAULT: '#0f2e22', deep: '#0a2219' },
                fairway: { DEFAULT: '#2c6e45', light: '#3f8a57' },
                turf: '#5aa36a',
                cream: '#f6f1e3',
                paper: '#fffdf7',
                sand: { DEFAULT: '#e6dcc0', dark: '#c9b98f' },
                gold: { DEFAULT: '#c9a227', light: '#e4c766', dark: '#8c6d12' },
                flag: '#b8372e',
            },
            fontFamily: {
                display: ['Fraunces', 'Georgia', 'serif'],
                sans: ['Inter', 'system-ui', 'sans-serif'],
            },
        },
    },
    plugins: [],
}
