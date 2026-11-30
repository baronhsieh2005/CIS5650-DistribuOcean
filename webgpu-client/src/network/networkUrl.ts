export function defaultNetworkUrl(page: URL): string {
    if (page.protocol === 'https:') return `wss://${page.host}/ws`;
    if (page.protocol === 'http:' && ['localhost', '127.0.0.1', '[::1]'].includes(page.hostname)) {
        return 'ws://127.0.0.1:8765';
    }
    return '';
}
