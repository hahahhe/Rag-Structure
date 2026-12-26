import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1', // API와 같이 내 PC에서만 접속
    port: 5173,
    strictPort: true,
    // 브라우저는 같은 출처로 /api를 부르고 Vite가 API 서버로 넘긴다. 백엔드에 CORS 설정이 필요 없다.
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
})
