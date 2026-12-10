import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { LanguageProvider } from './locales'
import { applyModuleTheme, getStoredModuleTheme } from './components/ThemeSwitcher'
import './index.css'
import App from './App.tsx'

applyModuleTheme(getStoredModuleTheme());

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <LanguageProvider>
      <App />
    </LanguageProvider>
  </StrictMode>,
)
