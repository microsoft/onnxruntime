// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

const path = require('node:path');
const { defineConfig } = require('vite');

module.exports = defineConfig({
  // Vite's UMD relative-base (`./`) worker helper reads `document.currentScript` lazily inside async functions instead
  // of capturing it at script evaluation time, so point explicitly at Karma's served mount path.
  base: '/base/dist/vite_umd_js/',
  build: {
    outDir: path.resolve(__dirname, 'dist/vite_umd_js'),
    emptyOutDir: true,
    sourcemap: false,
    lib: {
      name: 'testPackageConsuming',
      entry: path.resolve(__dirname, 'src/esm-js/vite-main.js'),
      fileName: () => 'ort-test-e2e.bundle.js',
      formats: ['umd'],
    },
    minify: false,
    assetsDir: './',
    assetsInlineLimit: 0,
    commonjsOptions: {
      include: ['**/*.js'],
      exclude: [],
      transformMixedEsModules: true,
      ignoreDynamicRequires: true,
    },
  },
});
