import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

export default defineConfig({
    build: {
        rollupOptions: {
            input: {
                local: fileURLToPath(new URL('./index.html', import.meta.url)),
                network: fileURLToPath(new URL('./network/index.html', import.meta.url)),
            },
        },
    },
});
