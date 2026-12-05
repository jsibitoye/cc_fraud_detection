import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  timeout: 90000,
  fullyParallel: false,
  workers: 1,
  retries: 0,
  use: {
    baseURL: process.env.REVIEWER_E2E_URL || 'http://127.0.0.1:8765',
    channel: 'chrome',
    headless: true,
    acceptDownloads: true,
    trace: 'off',
    screenshot: 'off',
  },
});
